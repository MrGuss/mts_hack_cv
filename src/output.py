"""Use project relative paths in visible training output."""
import logging
import re
import sys
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path


RESOURCE_COLUMN = re.compile(
    r"(^|[\r\n])((?:\x1b\[[0-9;]*[A-Za-z])*[ \t]*(?:Epoch|\d+/\d+))"
    r"[ \t]+(?:GPU_mem|\d+(?:\.\d+)?[KMGTP])(?=[ \t])"
)


def relative_output_paths(text):
    root = Path.cwd().as_posix().rstrip("/")
    if not root:
        return text
    text = text.replace(f"file://{root}/", "").replace(f"{root}/", "")
    return re.sub(rf"(?:file://)?{re.escape(root)}(?=$|[\s'\",;:)\]}}])", ".", text)


def training_output_text(text):
    text = RESOURCE_COLUMN.sub(r"\1\2", relative_output_paths(text))
    text = re.sub(r"(CUDA:\d+\s*\([^\r\n)]*?),\s*\d+\s*MiB\)", r"\1)", text)
    return re.sub(r"(\d+ epochs completed) in \d+(?:\.\d+)? hours\.", r"\1.", text)


class RelativeStream:
    def __init__(self, stream):
        self.stream = stream

    def write(self, text):
        self.stream.write(training_output_text(text))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class RelativeLogPaths(logging.Filter):
    def filter(self, record):
        record.msg = training_output_text(record.getMessage())
        record.args = ()
        return True


@contextmanager
def relative_training_output(logger):
    paths = RelativeLogPaths()
    logger.addFilter(paths)
    try:
        with redirect_stdout(RelativeStream(sys.stdout)), redirect_stderr(RelativeStream(sys.stderr)):
            yield
    finally:
        logger.removeFilter(paths)
