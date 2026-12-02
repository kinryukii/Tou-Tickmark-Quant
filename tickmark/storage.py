"""Content-addressed project artifacts; only completed directories become visible."""
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path


def encode(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":"), default=_json_other).encode("utf-8")


def _json_other(value):
    from decimal import Decimal
    if isinstance(value, (Path, Decimal)):
        return str(value)
    raise TypeError(type(value).__name__)


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    with Path(path).open("wb") as stream:
        stream.write(encode(value))
        stream.write(b"\n")


def write_lines(path, rows):
    with Path(path).open("wb") as stream:
        for row in rows:
            stream.write(encode(row))
            stream.write(b"\n")


def read_lines(path):
    with Path(path).open("rb") as stream:
        return [json.loads(line) for line in stream]


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    os.close(fd)
    try:
        write(tmp, value)
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def publish(path, build):
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_dir():
        return False
    temp = Path(tempfile.mkdtemp(dir=path.parent, prefix=".pending-")).resolve()
    try:
        build(temp)
        try:
            os.rename(temp, path)
            return True
        except OSError:
            if not path.is_dir():
                raise
            return False
    finally:
        if temp.is_dir() and temp.parent == path.parent and temp.name.startswith(".pending-"):
            shutil.rmtree(temp)


def tree_bytes(root):
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) if root.exists() else 0
