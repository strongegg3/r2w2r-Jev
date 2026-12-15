"""Fetch the pinned Titanic assets and build the scenes, assemble the film, or verify the kit."""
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
SOURCE = HERE / "source"


def digest(path):
    with path.open("rb") as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def install(archive):
    release = json.loads((HERE / "release.json").read_text(encoding="utf8"))
    stamp = SOURCE / ".kit-sha256"
    checksum = release["sha256"]
    if archive is not None and digest(archive) != checksum:
        raise ValueError("Local kit SHA-256 differs from release.json")
    same_install = stamp.is_file() and stamp.read_text().strip() == checksum
    if same_install:
        index = SOURCE / "SHA256SUMS"
        if index.is_file():
            inventory = [line.split("  ", 1)[1] for line in index.read_text(encoding="utf8").splitlines()]
            if inventory and all((SOURCE / name).is_file() for name in inventory):
                return
    with TemporaryDirectory(dir=HERE) as temp:
        work = Path(temp)
        if archive is None:
            archive = work / "assets.zip"
            print(f"Downloading {release['bytes'] / 1e6:.1f} MB of scene assets and shots", flush=True)
            request = urllib.request.Request(release["url"], headers={"User-Agent": "Real2Worlds2Real-Titanic"})
            with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as output:
                shutil.copyfileobj(response, output, 1024 * 1024)
            if digest(archive) != checksum:
                raise ValueError("Kit SHA-256 differs from release.json. Download this version again.")
        with ZipFile(archive) as kit:
            manifest = dict((name, sha) for sha, name in
                            (row.split("  ", 1) for row in kit.read("SHA256SUMS").decode().splitlines()))
            for entry in kit.infolist():
                name = PurePosixPath(entry.filename)
                target = SOURCE.joinpath(*name.parts)
                if name.is_absolute() or not target.resolve().is_relative_to(SOURCE) or ".." in name.parts:
                    raise ValueError(f"Invalid kit path: {name}")
                # Git supplies the Python source and upstream license. Preserve local source edits.
                if name.suffix == ".py" or name.name == "UPSTREAM-LICENSE":
                    if not target.is_file():
                        raise FileNotFoundError(f"Missing source file in checkout: {name}")
                    continue
                if target.exists():
                    if same_install and name.name != "SHA256SUMS":
                        continue
                    expected = manifest.get(entry.filename)
                    if (expected and digest(target) == expected) or (
                            name.name == "SHA256SUMS" and target.read_bytes() == kit.read(entry)):
                        continue
                    raise ValueError(f"Existing asset differs: {target}. Move it aside before installing.")
                target.parent.mkdir(parents=True, exist_ok=True)
                pending = work / "asset"
                with kit.open(entry) as source, pending.open("wb") as output:
                    shutil.copyfileobj(source, output, 1024 * 1024)
                pending.replace(target)
        stamp.write_text(checksum + "\n", encoding="ascii")


def main():
    if sys.argv[1:2] == ["continuous"]:
        subprocess.run([sys.executable, str(HERE / "continuous/run.py"), *sys.argv[2:]], check=True)
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.epilog = "For the updated handoff and continuous-camera edition, run this script with 'continuous --help'."
    parser.add_argument("action", nargs="?", choices=("scenes", "film", "verify", "assets"), default="scenes")
    parser.add_argument("--kit", type=Path, help="Use the official ZIP already downloaded to disk")
    parser.add_argument("--output", type=Path, help="New output directory (scenes) or MP4 (film)")
    parser.add_argument("--blender", help="Blender 4.5 executable for scenes")
    parser.add_argument("--quality", choices=("quick", "production"), help="Gas grid for scenes")
    parser.add_argument("--audio", type=Path, help="Optional soundtrack for film")
    parser.add_argument("--ffmpeg", help="FFmpeg executable for film")
    parser.add_argument("--ffprobe", help="ffprobe executable for film")
    args = parser.parse_args()
    scene_options = ("blender", "quality")
    film_options = ("audio", "ffmpeg", "ffprobe")
    if args.action in ("assets", "verify") and args.output:
        parser.error("The assets and verify actions only take --kit")
    for action, options in (("film", film_options), ("scenes", scene_options)):
        if args.action != action and any(getattr(args, key) for key in options):
            parser.error(f"{', '.join('--' + key for key in options)} apply to {action} only")
    install(args.kit)
    if args.action == "assets":
        print(f"Open the scenes and production guides in {SOURCE}")
        return
    if args.action == "verify":
        cmd = [SOURCE / "tools/verify.py"]
    elif args.action == "film":
        cmd = [SOURCE / "edit/assemble.py", args.output or Path("outputs/Titanic-silent.mp4")]
    else:
        cmd = [SOURCE / "tools/showcase.py", "--output",
               args.output or Path("outputs/titanic-scenes")]
    for key in (*scene_options, *film_options):
        if getattr(args, key):
            cmd.extend(["--" + key, getattr(args, key)])
    subprocess.run([sys.executable, "-B", *cmd], check=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
