"""Run files and checked model downloads."""
from contextlib import contextmanager
from hashlib import file_digest
import json
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from filelock import FileLock


def sha256(path):
    with Path(path).open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


@contextmanager
def atomic_output(path, mode="w"):
    path = Path(path)
    options = {"encoding": "utf-8", "newline": ""} if "b" not in mode else {}
    with NamedTemporaryFile(mode, dir=path.parent, delete=False, **options) as handle:
        temporary = Path(handle.name)
        try:
            yield handle
            handle.flush()
            os.fsync(handle.fileno())
            handle.close()
            temporary.replace(path)
            if os.name == "posix":
                descriptor = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(descriptor)
                finally:
                    os.close(descriptor)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    with atomic_output(path) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def checked_asset(directory, name, url, digest):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with FileLock(str(path) + ".lock"):
        if not path.exists():
            try:
                with atomic_output(path, "wb") as handle:
                    with urlopen(url, timeout=90) as response:
                        shutil.copyfileobj(response, handle)
                    handle.flush()
                    if sha256(handle.name) != digest:
                        raise ValueError("downloaded bytes did not match the pinned SHA-256")
            except (OSError, ValueError) as exc:
                raise ValueError(f"Cannot fetch {name} from {url}: {exc}") from exc
        elif sha256(path) != digest:
            raise ValueError(f"Checksum mismatch for {path}. Remove the damaged file and retry.")
    return path
