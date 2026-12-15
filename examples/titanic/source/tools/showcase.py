"""Build the editable Titanic scenes and run the ship exhaust on CPU, using Blender 4.5."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


KIT = Path(__file__).resolve().parents[1]
USD_SCRIPT = (
    "import runpy, sys; sys.argv = sys.argv[sys.argv.index('--')+1:]; "
    "runpy.run_path(sys.argv[0], run_name='__main__')"
)


def copy_files(names, output):
    for name in names:
        target = output / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(KIT / name, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("output/titanic-scenes"))
    parser.add_argument("--blender", default="blender")
    parser.add_argument("--quality", choices=("quick", "production"), default="quick",
                        help="Resolution and warm-up for the fresh gas solve")
    args = parser.parse_args()
    blender = shutil.which(args.blender)
    if not blender:
        parser.error("Install Blender 4.5 LTS or pass --blender with its executable path")
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Choose a new output directory: {out}")
    out.mkdir(parents=True)
    # Stage only what the public builders consume. Keeping USD sublayers beside the
    # generated stages makes the resulting directory portable, including across drives.
    copy_files([
        "project/build_scene.py", "project/author_necklace.py", "project/water_replay.py",
        "project/v11/water/take.json", "project/v11/water/take.npz",
        "project/v11/water/Near_Field_Water.usdc",
        "scenes/Bow/Bow_Original_With_Rails.blend",
        "scenes/rebuild_release.py", "scenes/Handoff/Handoff_Replay.usdc",
        "project/v9/air/camera.json", "project/v6/physics/palm-inward-hero/air-motion.npz",
        "project/v6/physics/palm-inward-hero/sharpa_robot_integrated.npz",
    ], out)
    runtime = [blender, "-b", "--factory-startup", "-t", "8", "--python-exit-code", "1"]
    bow = out / "scenes/Bow/Bow_Original_With_Rails.blend"
    with (out / "build.log").open("w", encoding="utf8") as log:
        def call(label, command):
            print(label, flush=True)
            log.write("\n" + label + "\n")
            log.flush()
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, cwd=out)

        call("Building the pendant, 84 settings and their rest poses", [
            *runtime, "-P", out / "project/build_scene.py"])
        call("Rendering the animated bow embrace at frame 49", [
            blender, "-b", bow, "-t", "8", "--python-exit-code", "1", "-P",
            KIT / "scenes/preview.py", "--", "--frame", "49", "--output", out / "bow.png"])
        call("Authoring and checking the robot release from recorded PhysX poses", [
            *runtime, "--python-expr", USD_SCRIPT, "--", out / "scenes/rebuild_release.py"])
        call("Building the underwater replay around the newly generated necklace", [
            *runtime, "--python-expr", USD_SCRIPT, "--", out / "project/water_replay.py"])
    # Let the gas solver print progress to the terminal during its longer native bake.
    subprocess.run([sys.executable, KIT / "tools/reproduce.py", "--assets", KIT,
                    "--quality", args.quality, "--blender", blender, "--output", out / "ship"],
                   check=True)
    outputs = {
        "ship_and_new_gas": "ship/Ship_Exhaust.blend",
        "animated_bow": "scenes/Bow/Bow_Original_With_Rails.blend",
        "new_necklace": "project/asset/Heart_of_the_Ocean.blend",
        "handoff_replay": "scenes/Handoff/Handoff_Replay.usdc",
        "rebuilt_robot_release": "scenes/Handoff/Release_Skeleton.usdc",
        "rebuilt_water_replay": "project/Water_Replay.usdc",
    }
    if any(not (out / p).is_file() for p in outputs.values()):
        raise RuntimeError("A scene builder returned without producing its output")
    (out / "scenes.json").write_text(json.dumps(outputs, indent=2) + "\n", encoding="utf8")
    print(f"Open the scenes listed in {out / 'scenes.json'}")


if __name__ == "__main__":
    main()
