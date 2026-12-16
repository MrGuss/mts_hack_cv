"""Find image relationships before assigning grouped splits."""
from collections import defaultdict
from dataclasses import replace
from datetime import datetime
import re

import cv2
import numpy as np
import pandas as pd

from .dataset import save_json


def signature(path):
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    frequencies = cv2.dct(small)[:8, :8].ravel()[1:]
    bits = int.from_bytes(np.packbits(frequencies > np.median(frequencies)).tobytes())
    hist = cv2.resize(small, (16, 16)).ravel()
    hist -= hist.mean()
    hist /= max(np.linalg.norm(hist), 1e-8)
    return bits, hist


def timestamp(path):
    match = re.search(r"(?P<device>[^.]*?)[_-]?(?P<date>20\d{6})[_ -]?(?P<time>\d{6})", path.stem)
    if match:
        try:
            time = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S")
            return match["device"].rstrip("_-").casefold(), time
        except ValueError:
            pass
    return "", None


def group_samples(samples, cfg, out, original=None):
    original_boxes = {s.id: tuple(sorted(set(s.boxes))) for s in (original or samples)}
    signatures = [signature(sample.image) for sample in samples]
    times = [timestamp(sample.image) for sample in samples]
    embeddings = np.stack([embedding for _, embedding in signatures])
    similarity = embeddings @ embeddings.T
    parent = list(range(len(samples)))
    members = {i: {i} for i in parent}

    def root(index):
        while parent[index] != index:
            index = parent[index]
        return index

    edges, candidates = [], []
    for i, current in enumerate(samples):
        for j in range(i):
            other = samples[j]
            exact = current.digest == other.digest
            distance = (signatures[i][0] ^ signatures[j][0]).bit_count()
            sim = float(similarity[i, j])
            device, time = times[i]
            peer, peer_time = times[j]
            temporal = bool(device and device == peer and time and peer_time
                            and abs((time - peer_time).total_seconds()) <= cfg["temporal_seconds"])
            if exact or distance <= cfg["hash_distance"] or temporal or sim >= cfg["visual_similarity"]:
                match = exact or (distance <= cfg["hash_distance"] and sim >= cfg["visual_similarity"]) or (temporal and sim > 0.62)
                candidates.append((not exact, not match, distance, -sim, i, j, temporal))
    for not_exact, unconfirmed, distance, neg_sim, i, j, temporal in sorted(candidates):
        a, b = root(i), root(j)
        accepted = not unconfirmed and (a == b or not not_exact or
                    all(similarity[x, y] > 0.48 for x in members[a] for y in members[b]))
        if accepted and a != b:
            parent[b] = a
            members[a].update(members.pop(b))
        edges.append(dict(first=samples[i].id, second=samples[j].id, exact=not not_exact,
                          hash_distance=distance, similarity=-neg_sim, temporal=temporal, accepted=accepted))
    grouped = [replace(s, group=min(samples[j].id for j in members[root(i)])) for i, s in enumerate(samples)]
    duplicates = defaultdict(list)
    for s in grouped:
        duplicates[s.digest].append(s)
    usable, manifest = [], []
    for same in duplicates.values():
        trusted = [s for s in same if s.status in {"positive", "negative", "excluded_classes"}]
        conflict = len({original_boxes[s.id] for s in trusted}) > 1
        eligible = [s for s in trusted if s.status in {"positive", "negative"}]
        representative = eligible[0] if eligible and not conflict else None
        if representative:
            usable.append(representative)
        for s in same:
            manifest.append(dict(id=s.id, image=str(s.image), sha256=s.digest, group=s.group, status=s.status,
                                 duplicate_count=len(same), annotation_conflict=conflict, kept=s == representative))
    pd.DataFrame(manifest).to_csv(out / "groups.csv", index=False)
    pairs = pd.DataFrame(edges, columns=["first", "second", "exact", "hash_distance", "similarity", "temporal", "accepted"])
    pairs.to_csv(out / "pairs.csv", index=False)
    return sorted(usable, key=lambda s: s.id), pairs


def assign_groups(samples, fractions, classes, seed):
    groups = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    if len(groups) < len(fractions):
        raise ValueError("Insufficient independent groups for the requested split")
    keys = sorted(groups)
    counts = np.zeros((len(keys), 2 + classes * 2))
    for key, features in zip(keys, counts):
        for s in groups[key]:
            features[0] += 1
            features[1] += s.status == "negative"
            for c in {b[0] for b in s.boxes}:
                features[2+c] += 1
            for c, *_ in s.boxes:
                features[2+classes+c] += 1
    totals = counts.sum(axis=0)
    weights = np.array([4, 1] + [1/classes] * (2*classes))
    scale = np.maximum(1, totals)
    target = np.asarray(fractions)[:, None] * totals
    rng = np.random.default_rng(seed)
    priority = (counts / scale * weights).sum(axis=1)
    best = None
    for _ in range(24):
        state = np.zeros_like(target)
        assignment = np.full(len(keys), -1)
        order = np.argsort(-(priority * rng.uniform(.8, 1.2, len(keys))))
        for step, i in enumerate(order):
            error = (state - target) / scale
            delta = (((error + counts[i]/scale)**2 - error**2) * weights).sum(axis=1)
            vacant = np.where(state[:, 0] == 0)[0]
            bucket = vacant[np.argmin(delta[vacant])] if len(order)-step == len(vacant) else np.argmin(delta)
            assignment[i] = bucket
            state[bucket] += counts[i]
        score = ((((state-target)/scale)**2)*weights).sum()
        if best is None or score < best[0]:
            best = score, assignment.copy()
    return {key: int(bucket) for key, bucket in zip(keys, best[1])}


def split_samples(samples, config, classes, seed, output):
    fraction = config["test_fraction"]
    holdout = assign_groups(samples, [1-fraction, fraction], classes, seed)
    development = [s for s in samples if holdout[s.group] == 0]
    test = [s for s in samples if holdout[s.group] == 1]
    count = config["cv_folds"]
    folds = assign_groups(development, [1/count]*count, classes, seed)
    manifest = [dict(id=s.id, group=s.group, image=str(s.image), boxes=s.boxes,
                     split="development" if s.group in folds else "test", fold=folds.get(s.group)) for s in samples]
    import hashlib
    import json
    payload = json.dumps(manifest, sort_keys=True)
    key = hashlib.sha256(payload.encode()).hexdigest()[:20]
    path = output / f"split-{key}.json"
    if not path.exists():
        save_json(path, manifest)
    return development, test, folds, path
