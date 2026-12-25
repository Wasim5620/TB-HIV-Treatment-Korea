"""Reconstruct the archived study directories for isolated recalculation of extensions.

Usage from the archive root
    python -B Functions/stage_extensions.py ../TB-rerun

Select a new location outside the archive. This command copies inputs, code and
reference results into an isolated workspace. It never performs a fit.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]


def stage_extensions(destination):
    destination = Path(destination).resolve()
    if destination.exists() or ROOT in destination.parents:
        raise FileExistsError("Choose a new directory outside the archive.")
    sources = json.loads((ROOT / "Functions/stage_map.json").read_text(encoding="utf-8"))
    entries = []
    for relative, source in sources.items():
        src = (ROOT / source).resolve()
        dest = (destination / relative).resolve()
        if ROOT not in src.parents or destination not in dest.parents:
            raise ValueError("Invalid path in the staging map")
        if not src.is_file():
            raise FileNotFoundError(src)
        entries.append((src, dest))
    destination.mkdir(parents=True)
    for src, dest in entries:
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)
        if hashlib.sha256(src.read_bytes()).digest() != hashlib.sha256(dest.read_bytes()).digest():
            raise ValueError(f"Copy verification failed for {src}")
    release = destination / "BioRelease"
    files = [x for x in sorted(release.rglob("*")) if x.is_file()]
    (release / "SHA256.txt").write_text(
        "".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(release).as_posix()}\n" for f in files),
        encoding="utf-8",
    )
    print(f"Verified {len(entries)} copies in {destination}")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New workspace path")
    stage_extensions(parser.parse_args().destination)
