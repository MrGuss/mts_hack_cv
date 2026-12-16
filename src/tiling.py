import cv2
import numpy as np

from .dataset import corners


def windows(width, height, size, overlap):
    if size < 1 or not 0 <= overlap < 1:
        raise ValueError("Invalid tile geometry")
    stride = max(1, round(size * (1 - overlap)))

    def starts(length):
        count = 1 + max(0, int(np.ceil((length-size) / stride)))
        return [i*stride for i in range(count)]

    return [(x, y, min(width, x+size), min(height, y+size))
            for y in starts(height) for x in starts(width)]


def crop_tile(image, window, size):
    x1, y1, x2, y2 = window
    crop = image[y1:y2, x1:x2]
    return cv2.copyMakeBorder(crop, 0, max(0, size-crop.shape[0]), 0, max(0, size-crop.shape[1]),
                              cv2.BORDER_CONSTANT, value=(114, 114, 114))


def tiles(image, boxes, size, overlap):
    h, w = image.shape[:2]
    shapes = corners(boxes) * np.array([1, w, h, w, h])
    for x1, y1, x2, y2 in windows(w, h, size, overlap):
        clipped = []
        for cls, a, b, c, d in shapes:
            left, top = max(x1, a), max(y1, b)
            right, bottom = min(x2, c), min(y2, d)
            if right > left and bottom > top:
                clipped.append((int(cls), ((left+right)/2-x1)/size, ((top+bottom)/2-y1)/size,
                                (right-left)/size, (bottom-top)/size))
        yield crop_tile(image, (x1, y1, x2, y2), size), clipped, {"window": [x1, y1, x2, y2]}
