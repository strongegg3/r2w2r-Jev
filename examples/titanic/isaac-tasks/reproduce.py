"""Download the pinned task kit from a checkout and run its native Isaac entry point."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request
from zipfile import ZipFile


HERE = Path(__file__).resolve().parent


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_files(folder):
    for row in (folder / "SHA256SUMS").read_text(encoding="utf8").splitlines():
        expected, name = row.split("  ", 1)
        if sha256(folder / name) != expected:
            raise ValueError(f"Installed task file differs from its release: {name}")


def install(release, cache, local_zip):
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / release["sha256"]
    if target.is_dir():
        check_files(target)
        return target
    with TemporaryDirectory(dir=cache) as temp:
        work = Path(temp)
        archive = local_zip or (work / "download.zip")
        if local_zip is None:
            print(f"Downloading {release['bytes'] / 1e6:.1f} MB from the pinned release", flush=True)
            request = urllib.request.Request(release["url"], headers={"User-Agent": "Real2Worlds2Real-Isaac"})
            with urllib.request.urlopen(request, timeout=150) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
        if archive.stat().st_size != release["bytes"] or sha256(archive) != release["sha256"]:
            raise ValueError("Task ZIP differs from the checked-in release.json")
        folder = work / "kit"
        folder.mkdir()
        with ZipFile(archive) as kit:
            for entry in kit.infolist():
                name = PurePosixPath(entry.filename)
                dest = folder.joinpath(*name.parts)
                if (entry.is_dir() or name.is_absolute() or ".." in name.parts or
                        not dest.resolve().is_relative_to(folder.resolve())):
                    raise ValueError(f"Unexpected entry in task kit: {entry.filename}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with kit.open(entry) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
        check_files(folder)
        try:
            folder.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            check_files(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, help="Use an already downloaded official ZIP")
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache"/"real2worlds2real"/"titanic-isaac")
    parser.add_argument("--verify-only", action="store_true", help="Install and verify the kit without starting Isaac")
    parser.add_argument("--isaac-python", default=sys.executable)
    parser.add_argument("--task", choices=("all","cast","handoff","ocean"), default="all")
    parser.add_argument("--output", type=Path, default=Path("outputs/titanic-isaac"))
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    release = json.loads((HERE / "release.json").read_text(encoding="utf8"))
    root = install(release, args.cache.resolve(), args.kit)
    print(f"Verified task kit at {root}", flush=True)
    if not args.verify_only:
        command = [sys.executable, "-B", root/"run_task.py", "--isaac-python", args.isaac_python,
                   "--task", args.task, "--output", args.output]
        if args.render:
            command.append("--render")
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
