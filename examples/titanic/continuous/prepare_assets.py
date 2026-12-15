"""Build the offline continuous-edition supplement and pin it for the repo launcher."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "source/edit"))
from assemble import sha256_file as digest


def package(source, destination, example):
    timeline = json.loads((source / "film/timeline.json").read_text())
    files = {"film/timeline.json", "film/cover.jpg"}
    for section in timeline["shots"]:
        rel = "film/" + section["file"]
        if digest(source / rel) != section["file_sha256"]:
            raise ValueError(rel)
        files.add(rel)
    for module in ("handoff","underwater"):
        required = json.loads((example / "continuous" / module / "inputs.json").read_text())
        for name, checksum in required["assets"].items():
            if digest(source / "project" / name) != checksum:
                raise ValueError(name)
            files.add("project/" + name)
    files = sorted(files)
    inventory = "".join(f"{digest(source/n)}  {n}\n" for n in files).encode()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        target = Path(temp) / destination.name
        with ZipFile(target, "w", compression=ZIP_DEFLATED, compresslevel=5, allowZip64=True) as z:
            for path in ["SHA256SUMS", *files]:
                info = ZipInfo(path, date_time=(2026, 11, 29, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                with z.open(info, "w") as out:
                    if path == "SHA256SUMS":
                        out.write(inventory)
                    else:
                        with (source/path).open("rb") as original:
                            shutil.copyfileobj(original, out)
        with ZipFile(target) as z:
            if z.testzip() is not None:
                raise ValueError("Archive CRC mismatch")
        release = dict(edition="v31", archive=destination.name, bytes=target.stat().st_size,
                       url=f"https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v31/{destination.name}",
                       sha256=digest(target), manifest_sha256=hashlib.sha256(inventory).hexdigest(),
                       picture_sha256=timeline["decoded_sequence_sha256"], fps=24, frames=677)
        target.replace(destination)
    (source / "SHA256SUMS").write_bytes(inventory)
    (example / "continuous/release.json").write_text(json.dumps(release, indent=2)+"\n", encoding="utf8")
    print(json.dumps(release), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("assets", type=Path, help="Directory with film/ and project/")
    p.add_argument("destination", type=Path, help="Output Titanic_Continuous_Assets.zip")
    a = p.parse_args()
    package(a.assets, a.destination, HERE.parent)
