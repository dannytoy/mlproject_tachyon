"""Write-safety helpers: pipeline outputs never silently replace earlier results."""

from __future__ import annotations

import shutil
from datetime import datetime
from pathlib import Path

ARCHIVE_DIRNAME = "archive"


def archive_existing(path: Path) -> Path:
    """Prepare ``path`` for writing without losing what is already there.

    If ``path`` exists, it is moved to ``<parent>/archive/<stem>.<YYYYmmdd-HHMMSS><suffix>``
    (with a numeric suffix if that name is taken). The parent directory is created
    if needed. Returns ``path`` so calls can be inlined: ``df.to_csv(archive_existing(p))``.

    The archive lives in a subfolder so non-recursive globs such as
    ``models_dir.glob("*.joblib")`` never pick up archived artifacts.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        return path

    archive_dir = path.parent / ARCHIVE_DIRNAME
    archive_dir.mkdir(exist_ok=True)
    stamp = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d-%H%M%S")
    target = archive_dir / f"{path.stem}.{stamp}{path.suffix}"
    n = 1
    while target.exists():
        target = archive_dir / f"{path.stem}.{stamp}-{n}{path.suffix}"
        n += 1
    shutil.move(str(path), str(target))
    return path
