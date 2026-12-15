"""Verify the v31 supplement, assemble the silent film, or reproduce a revised shot."""
import argparse
import json
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import urllib.request
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
EXAMPLE = HERE.parent
sys.path.insert(0, str(EXAMPLE / "source/edit"))
from assemble import sha256_file


def verify(directory, release):
    index = directory / "SHA256SUMS"
    if sha256_file(index) != release["manifest_sha256"]:
        raise ValueError("Unrecognized supplement manifest")
    count = 0
    for line in index.read_text(encoding="utf8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (directory / relative).resolve()
        if not path.is_relative_to(directory) or sha256_file(path) != expected:
            raise ValueError(f"Asset checksum mismatch: {relative}")
        count += 1
    return count


def unpack(archive, directory, release):
    if archive.stat().st_size != release["bytes"] or sha256_file(archive) != release["sha256"]:
        raise ValueError("The asset ZIP does not match the pinned edition")
    with ZipFile(archive) as package:
        for entry in package.infolist():
            name = PurePosixPath(entry.filename)
            target = directory.joinpath(*name.parts).resolve()
            if name.is_absolute() or not target.is_relative_to(directory) or ".." in name.parts:
                raise ValueError(f"Invalid asset name: {name}")
            if not entry.is_dir():
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(entry) as source, target.open("xb") as dest:
                    shutil.copyfileobj(source, dest)


def execute(args, extra, directory, release):
    checked = verify(directory, release)
    if args.action == "verify":
        print(json.dumps(dict(files_verified=checked, picture_sha256=release["picture_sha256"])))
        return
    if args.action == "film":
        output = args.output or Path("outputs/Titanic_Continuous_Silent.mp4")
        cmd = [EXAMPLE / "source/edit/assemble.py", output, "--timeline", directory / "film/timeline.json"]
    else:
        output = args.output or Path("outputs") / f"titanic-{args.action}"
        cmd = [HERE / args.action / "reproduce.py", "--project", args.project.resolve(),
               "--assets", directory / "project", "--output", output]
    subprocess.run([sys.executable, *map(str,cmd), *extra], check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("action", choices=("verify","film","handoff","underwater"))
    assets = p.add_mutually_exclusive_group()
    assets.add_argument("--kit", type=Path, help="Pinned Titanic_Continuous_Assets.zip")
    assets.add_argument("--assets", type=Path, help="Root of the extracted supplement")
    p.add_argument("--output", type=Path)
    p.add_argument("--project", type=Path, default=EXAMPLE/"source/project",
                   help="Hydrated v27.1 project used by handoff and underwater")
    args, extra = p.parse_known_args()
    if args.action == "verify" and (extra or args.output):
        p.error("verify only needs --kit or --assets")
    release = json.loads((HERE / "release.json").read_text(encoding="utf8"))
    if args.assets:
        execute(args, extra, args.assets.resolve(), release)
    else:
        with TemporaryDirectory() as temp:
            directory = Path(temp).resolve()
            archive = args.kit
            if archive is None:
                archive = directory / release["archive"]
                print(f"Downloading {release['bytes'] / 1e6:.1f} MB of v31 assets", flush=True)
                request = urllib.request.Request(release["url"], headers={"User-Agent": "Real2Worlds2Real-Titanic"})
                with urllib.request.urlopen(request, timeout=120) as response, archive.open("xb") as output:
                    shutil.copyfileobj(response, output, 1024 * 1024)
            unpack(archive, directory, release)
            execute(args, extra, directory, release)


if __name__ == "__main__":
    main()
