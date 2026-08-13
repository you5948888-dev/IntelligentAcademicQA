from pathlib import Path

from indexing import UPLOAD_DIR


def build_upload_path(filename: str) -> Path:
    candidate = UPLOAD_DIR / Path(filename).name
    if not candidate.exists():
        return candidate

    stem = candidate.stem
    suffix = candidate.suffix
    index = 1
    while True:
        next_candidate = UPLOAD_DIR / f"{stem}_{index}{suffix}"
        if not next_candidate.exists():
            return next_candidate
        index += 1
