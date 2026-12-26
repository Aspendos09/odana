#!/usr/bin/env python3
"""Auto-prune stale entries from a Zig cache directory (.zig-cache).

Called automatically during `zig build` (with a cooldown so back-to-back builds
stay fast) or directly via `zig build prune-cache` (--force).

Only immediate children of `o`, `h`, and `tmp` that are older than
`--min-age-seconds` are eligible for deletion, so an active or parallel
`zig build` is never disturbed.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import time
from pathlib import Path

PRUNE_SUBDIRS = ("o", "h", "tmp")


def entry_size_and_mtime(path: Path) -> tuple[int, float]:
    """Return (total_bytes, latest_mtime) for a file or directory."""
    try:
        st = path.lstat()
    except OSError:
        return 0, 0.0

    if not path.is_dir() or path.is_symlink():
        return st.st_size, st.st_mtime

    total = 0
    latest_mtime = st.st_mtime
    stack = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for de in it:
                    try:
                        dst = de.stat(follow_symlinks=False)
                    except OSError:
                        continue
                    if dst.st_mtime > latest_mtime:
                        latest_mtime = dst.st_mtime
                    if de.is_dir(follow_symlinks=False):
                        stack.append(Path(de.path))
                    else:
                        total += dst.st_size
        except OSError:
            continue
    return total, latest_mtime


def remove_entry(path: Path) -> bool:
    """Remove a file, symlink, or directory tree safely. Return True if removed."""
    try:
        if path.is_symlink() or not path.is_dir():
            path.unlink()
        else:
            shutil.rmtree(path)
        return True
    except (FileNotFoundError, PermissionError, OSError):
        return False


def prune_cache(
    cache_dir: Path,
    max_gb: float,
    max_age_days: float,
    min_age_seconds: float,
    cooldown_seconds: float,
    force: bool,
) -> int:
    if not cache_dir.is_dir():
        return 0

    now = time.time()
    stamp_file = cache_dir / ".last_prune"

    if not force and cooldown_seconds > 0:
        try:
            stamp_age = now - stamp_file.stat().st_mtime
            if 0 <= stamp_age < cooldown_seconds:
                return 0
        except OSError:
            pass

    max_bytes = int(max_gb * (1024 ** 3))
    max_age_seconds = max_age_days * 86400.0

    remaining: list[tuple[float, int, Path]] = []
    total_bytes = 0
    removed_count = 0
    removed_bytes = 0
    removed_o = False
    o_dir = cache_dir / "o"

    for sub in PRUNE_SUBDIRS:
        sub_dir = cache_dir / sub
        if not sub_dir.is_dir():
            continue
        try:
            with os.scandir(sub_dir) as it:
                children = [Path(de.path) for de in it]
        except OSError:
            continue

        for child in children:
            size, mtime = entry_size_and_mtime(child)
            if mtime == 0.0:
                continue
            age = now - mtime

            # Never touch fresh entries (could belong to an active/parallel build).
            if age < min_age_seconds:
                total_bytes += size
                continue

            if max_age_seconds >= 0 and age > max_age_seconds:
                if remove_entry(child):
                    removed_count += 1
                    removed_bytes += size
                    if sub_dir == o_dir:
                        removed_o = True
                    continue

            remaining.append((mtime, size, child))
            total_bytes += size

    # Enforce size cap by evicting oldest eligible entries first.
    if total_bytes > max_bytes and remaining:
        remaining.sort(key=lambda item: item[0])
        for _mtime, size, child in remaining:
            if total_bytes <= max_bytes:
                break
            if remove_entry(child):
                removed_count += 1
                removed_bytes += size
                total_bytes -= size
                if child.parent == o_dir:
                    removed_o = True

    # Evicting from o/ leaves h/ manifests pointing to deleted generated headers
    # (e.g. vk_shaders.h); clear only h/ entries older than min_age_seconds
    # (keeping the dir itself, which zig expects to exist) so an active or
    # parallel `zig build` is never disturbed.
    h_dir = cache_dir / "h"
    if removed_o and h_dir.is_dir():
        try:
            with os.scandir(h_dir) as it:
                for de in it:
                    p = Path(de.path)
                    _size, mtime = entry_size_and_mtime(p)
                    if mtime != 0.0 and (now - mtime) < min_age_seconds:
                        continue
                    remove_entry(p)
        except OSError:
            pass

    try:
        stamp_file.touch()
    except OSError:
        pass

    if removed_count > 0 or force:
        removed_mb = removed_bytes / (1024 ** 2)
        remaining_mb = max(total_bytes, 0) / (1024 ** 2)
        print(
            f"[prune-zig-cache] {cache_dir}: removed {removed_count} entries "
            f"({removed_mb:.1f} MiB), remaining ~{remaining_mb:.1f} MiB",
            file=sys.stderr,
        )
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prune stale entries from .zig-cache")
    p.add_argument("--cache-dir", default=".zig-cache", help="Path to .zig-cache directory")
    p.add_argument("--max-gb", type=float, default=2.0, help="Target max size in GiB (default: 2.0)")
    p.add_argument("--max-age-days", type=float, default=3.0, help="Remove entries older than N days (default: 3.0)")
    p.add_argument("--min-age-seconds", type=float, default=600.0, help="Protect entries newer than N seconds (default: 600)")
    p.add_argument("--cooldown-seconds", type=float, default=600.0, help="Skip pruning if run within N seconds (default: 600)")
    p.add_argument("--force", action="store_true", help="Bypass cooldown timer")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    return prune_cache(
        cache_dir=Path(args.cache_dir),
        max_gb=args.max_gb,
        max_age_days=args.max_age_days,
        min_age_seconds=args.min_age_seconds,
        cooldown_seconds=args.cooldown_seconds,
        force=args.force,
    )


if __name__ == "__main__":
    raise SystemExit(main())
