"""Solve three moving funnel exhausts and build an editable, portable Blender ship scene."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time


KIT = Path(__file__).resolve().parents[1]
QUALITY = {"quick": (128, 36), "production": (252, 144)}
SHIP = Path("scenes/Ship")
SCRIPTS = ("solve.py", "export_frames.py", "inspect_bake.py", "ship_scene.py")
LIBRARIES = ("Atlantic_Wake.blend", "textures/north_atlantic_dusk.hdr")


def run(args):
    kit = args.assets.resolve()
    output = args.output.resolve()
    blender = shutil.which(str(args.blender))
    if not blender:
        raise FileNotFoundError("Blender was not found. Put it on PATH or pass --blender /path/to/blender.")
    inputs = [kit/"smoke"/name for name in SCRIPTS]
    inputs += [kit/SHIP/name for name in (*LIBRARIES, "ship-motion.npz")]
    missing = [str(path.relative_to(kit)) for path in inputs if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Unpack the complete kit and pass its root to --assets. Missing: {', '.join(missing)}")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output directory.")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(dir=output.parent, prefix=output.name+".building-"))
    began = time.monotonic()
    resolution, warmup = QUALITY[args.quality]
    print(f"Computing {args.quality} exhaust, {resolution} cells along the long axis, "
          f"{warmup} warmup + 96 visible frames. Log: {work/'reproduce.log'}", flush=True)
    try:
        for name in LIBRARIES:
            dest = work/"assets/ship"/name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(kit/SHIP/name, dest)
        native, frames = work/"native", work/"frames"
        stages = [
            ("Mantaflow gas solve", "solve.py", ["--work", native, "--resolution", resolution,
                                                  "--warmup", warmup, "--frames", 96]),
            ("OpenVDB export", "export_frames.py", ["--work", native, "--out", frames]),
            ("Native density, temperature and velocity audit", "inspect_bake.py",
             ["--work", native, "--out", work/"fields.json"]),
            ("Build scene and render frame 49", "ship_scene.py",
             ["--build", work/"Ship_Exhaust.blend", "--ship", work/"assets/ship/Atlantic_Wake.blend",
              "--first-vdb", frames/"Exhaust_0001.vdb", "--camera", "inspection", "--frame", 49,
              "--samples", 12, "--percent", 50, "--render", work/"preview.png"]),
        ]
        timings = {}
        with (work/"reproduce.log").open("w", encoding="utf8") as log:
            for label, script, options in stages:
                print(label, flush=True)
                log.write(f"\n--- {label} ---\n")
                log.flush()
                start = time.monotonic()
                cmd = [blender, "-b", "--factory-startup", "-t", str(args.threads), "--python-exit-code", "1",
                       "-P", str(kit/"smoke"/script), "--", *map(str, options)]
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
                timings[script] = round(time.monotonic()-start, 2)
        audit = json.loads((work/"fields.json").read_text(encoding="utf8"))
        for n in range(1, 97):
            if not (frames/f"Exhaust_{n:04d}.vdb").is_file():
                raise ValueError(f"Missing exported VDB at frame {n}")
        if audit["native_data_files"] != 96+warmup or not (work/"preview.png").is_file():
            raise ValueError("Incomplete gas solve or render")
        report = dict(engine=audit["engine"], blender=audit["solver_setup"]["blender"], quality=args.quality,
                      grid=audit["sampled_native_fields"][0]["native_grid"],
                      native_frames=audit["native_data_files"], warmup_frames=warmup,
                      visible_frames=96, fps=24, new_fluid_solve=True, stages_seconds=timings,
                      seconds=round(time.monotonic()-began,2), scene="Ship_Exhaust.blend",
                      preview="preview.png", gas_fields="fields.json")
        (work/"run.json").write_text(json.dumps(report,indent=2)+"\n", encoding="utf8")
        work.rename(output)
    except (OSError, subprocess.CalledProcessError, ValueError):
        print(f"Work and diagnostics retained in {work}", file=sys.stderr)
        raise
    print(json.dumps({"output":str(output), **report}, indent=2))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path("output/titanic-smoke"), help="New output directory")
    cli.add_argument("--assets", type=Path, default=KIT, help="Root of the unpacked reproduction kit")
    cli.add_argument("--blender", default="blender", help="Blender 4.5 executable on PATH or its absolute path")
    cli.add_argument("--quality", choices=QUALITY, default="quick")
    cli.add_argument("--threads", type=int, default=min(os.cpu_count() or 1, 8))
    args = cli.parse_args()
    if args.threads < 1:
        cli.error("--threads must be positive")
    try:
        run(args)
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        cli.exit(1, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
