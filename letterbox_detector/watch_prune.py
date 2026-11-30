"""Retention for /share/letterbox/watches folders.

Watch windows are stored as directories named YYYYMMDD-HHMMSS. This
module keeps only the newest N of those folders and leaves every other
path (and every file inside a retained folder) alone.
"""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import Optional

WATCH_DIR_RE = re.compile(r"^\d{8}-\d{6}$")
log = logging.getLogger("letterbox")


def dir_bytes(path: Path) -> int:
    """Sum the size of regular files under path. Ignores unreadable files."""
    total = 0
    try:
        entries = path.rglob("*")
    except OSError:
        return 0
    for f in entries:
        if not f.is_file():
            continue
        try:
            total += f.stat().st_size
        except OSError:
            continue
    return total


def prune_watch_folders(
    watches_dir: Path,
    keep: int,
    protect: Optional[str] = None,
) -> tuple[int, int]:
    """Delete all but the newest ``keep`` watch folders in ``watches_dir``.

    Only directories whose names match ``YYYYMMDD-HHMMSS`` and sit
    directly under ``watches_dir`` are considered. They are ordered by
    folder name (which is a timestamp). ``protect``, if set, is never
    deleted, even when it is not among the newest ``keep`` names.
    Files inside retained folders are not touched.

    Returns ``(removed_count, bytes_freed)``.
    """
    keep = max(0, int(keep))
    if not watches_dir.exists():
        log.info(
            "share watch prune: %s does not exist, nothing to remove",
            watches_dir,
        )
        return 0, 0

    candidates = [
        d
        for d in watches_dir.iterdir()
        if d.is_dir() and WATCH_DIR_RE.fullmatch(d.name)
    ]
    candidates.sort(key=lambda p: p.name, reverse=True)
    keep_names = {d.name for d in candidates[:keep]}
    if protect and WATCH_DIR_RE.fullmatch(protect):
        keep_names.add(protect)

    to_remove = [d for d in candidates if d.name not in keep_names]
    log.info(
        "pruning %s: %s matching folder(s), keep=%s protect=%s, will remove %s",
        watches_dir,
        len(candidates),
        keep,
        protect or "-",
        len(to_remove),
    )
    removed = 0
    freed = 0
    for d in to_remove:
        try:
            size = dir_bytes(d)
            shutil.rmtree(d)
            removed += 1
            freed += size
        except OSError as exc:
            log.warning(
                "could not remove share watch %s: %s",
                d.name,
                type(exc).__name__,
            )
    if removed:
        log.info(
            "pruned %s old watch folder(s) from %s, freed %s bytes",
            removed,
            watches_dir,
            freed,
        )
    else:
        log.info(
            "share watch prune: nothing to remove under %s",
            watches_dir,
        )
    return removed, freed
