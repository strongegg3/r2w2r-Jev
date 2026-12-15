"""Verify, simulate or photograph the necklace descent from the recorded water-entry state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile


HERE = Path(__file__).resolve().parent
REFERENCE = Path("v31/edit/recorded")


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def show(message):
    print(message, flush=True)


def copy_input(source, destination):
    if destination.is_file() and digest(destination) == digest(source):
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as tmp:
        scratch = Path(tmp.name)
    try:
        shutil.copyfile(source, scratch)
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)


def project_view(args):
    manifest = json.loads((HERE / "inputs.json").read_text(encoding="utf8"))
    entries = []
    for name, root in (("public",args.project), ("assets",args.assets or args.project)):
        for relative, checksum in manifest[name].items():
            src = root / relative
            if not src.is_file():
                raise FileNotFoundError(f"Missing {name} input: {src}")
            if digest(src) != checksum:
                raise ValueError(f"SHA-256 mismatch in {src}")
            entries.append((src, relative))
    show(f"Verified {len(entries)} pinned physics and photographic inputs")
    if args.action == "verify":
        return None
    work = args.output / "work/project"
    for src, relative in entries:
        copy_input(src, work / relative)
    for src in sorted((HERE / "source").rglob("*.py")):
        copy_input(src, work / src.relative_to(HERE / "source"))
    return work


def run(program, *args):
    subprocess.run([str(program), *map(str,args)], check=True)


def planning(work, output):
    import numpy as np

    macro = output / "camera/settling"
    bridge = output / "camera/bridge"
    run(sys.executable, "-B", work/"v30/edit/settling_camera.py", work/"v29/ending/selected-match", macro)
    run(sys.executable, "-B", work/"v31/edit/contact_bridge.py",
        work/"v29/ending/selected", work/"v29/ending/selected-match",
        macro/"studio.npz", macro/"retime.json", bridge)
    # Compare decoded floating-point values across BLAS/SciPy versions.
    # A quaternion and its negative represent the same orientation.
    report = {}
    for name, candidate, reference in (
        ("settling", macro/"studio.npz", work/"v30/edit/submerged/studio.npz"),
        ("bridge", bridge/"bridge.npz", work/REFERENCE/"bridge.npz"),
    ):
        with np.load(candidate, allow_pickle=False) as result, np.load(reference, allow_pickle=False) as ref:
            if set(result.files) != set(ref.files):
                raise ValueError(f"Unexpected {name} fields")
            maxima = {}
            for key in ref.files:
                a,b = result[key],ref[key]
                if a.shape != b.shape:
                    raise ValueError(f"{name}.{key} shape differs")
                if a.dtype.kind not in "fc" or b.dtype.kind not in "fc":
                    if not np.array_equal(a,b):
                        raise ValueError(f"{name}.{key} differs")
                    continue
                distance = np.abs(a-b)
                if "quat_xyzw" in key:
                    error = np.minimum(distance.max(-1), np.abs(a+b).max(-1))
                else:
                    error = distance
                maximum = float(np.max(error))
                if not np.allclose(error, 0, rtol=0, atol=2e-4):
                    raise ValueError(f"{name}.{key} exceeds reference tolerance ({maximum:g})")
                maxima[key] = maximum
            report[name] = maxima
    (output/"camera/checks.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    return macro,bridge


def solve(args, work):
    import numpy as np

    out = args.output/"solve"
    if (out/"motion.npz").exists():
        raise FileExistsError(f"Choose a fresh output to run another simulation: {out}")
    run(args.isaac_python, work/"v29/bed-physics/settle_trials.py", out,
        "--start",78,"--hz",960,"--wave",0,"--phase",0,"--current-y",.12,"--current-x",-.23,
        "--layer-x",.25,"--shear-height",.18,"--cushion",40,"--hinge",38,"--shear",24,
        "--rolling",.00035,"--open-seabed","--report-contacts","--audit-support")
    run(sys.executable,"-B",work/"v29/bed-physics/score_motion.py",
        "--geometry",work/"v2/physics/material_geometry.npz","--seed",work/"v9/water/continuation-gg/motion.npz",
        "--out",out/"score.json",out/"motion.npz")
    with np.load(work/"v29/bed-physics/bank-a/motion.npz") as ref, np.load(out/"motion.npz") as result:
        if not np.array_equal(result["names"],ref["names"]) or not np.array_equal(result["time_s"],ref["time_s"]):
            raise ValueError("Unexpected simulation clock or rigid-body order")
        if not all(np.array_equal(result[k][:79],ref[k][:79]) for k in ("xyz_m","quat_xyzw")):
            raise ValueError("Imported entry state differs")
        deviation = np.linalg.norm(result["xyz_m"]-ref["xyz_m"],axis=-1)
        report = dict(maximum_body_origin_deviation_m=float(deviation.max()),
                      final_pendant_deviation_m=float(deviation[-1,0]),recomputed_sha256=digest(out/"motion.npz"))
    (out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    show(json.dumps(report))


def render(args, work):
    macro, bridge = planning(work, args.output)
    marine_frames = list(range(max(args.first,536),min(args.last,556)+1))
    studio_frames = list(range(max(args.first,544),min(args.last,561)+1))
    if (args.first<=535 or marine_frames) and not args.robot_visual:
        raise ValueError("Marine photography needs --robot-visual pointing to the prepared Sharpa visual USD")
    if args.robot_visual:
        if not args.robot_visual.is_file():
            raise FileNotFoundError(args.robot_visual)
        os.environ["R2S2R_ROBOT_VISUAL"] = str(args.robot_visual.resolve())
    # The camera and frozen boundary are part of the take receipt in descent.py.
    # Avoid consuming an unrelated field cache from a previous local render.
    os.environ["R2S2R_WATER_SURFACES"] = str(work/"v9/water/field/surface480")
    plates = args.output/"plates"
    setup = {"first":args.first,"last":args.last,"cpu":args.cpu}
    recipe = plates/"render.json"
    if recipe.exists() and json.loads(recipe.read_text(encoding="utf8")) != setup:
        raise ValueError(f"Choose a new output directory for different render settings: {plates}")
    plates.mkdir(parents=True,exist_ok=True)
    recipe.write_text(json.dumps(setup,indent=2)+"\n",encoding="utf8")
    def expose(script, directory, options, samples):
        run(args.blender,"-b",work/"v29/optics/Heart_of_the_Ocean.blend","--python-exit-code",1,
            "-P",work/script,"--","--out",plates/directory,"--samples",samples,*options,
            *(["--cpu"] if args.cpu else []))
    if args.first<=535:
        expose("v29/ending/descent.py","wide",["--plan",work/"v29/ending/selected/descent-take.json",
               "--start",args.first,"--end",min(args.last,535)],48)
    if marine_frames:
        expose("v31/edit/marine.py","bridge-marine",["--bridge",bridge/"bridge.npz",
               "--frames",",".join(map(str,marine_frames))],48)
    if studio_frames:
        expose("v31/edit/bridge_studio.py","bridge-studio",["--plan",bridge/"bridge.npz",
               "--frames",",".join(map(str,studio_frames))],84)
    if args.last>=562:
        expose("v29/ending/shoot.py","macro",["--plan",macro,"--frames",f"{max(args.first,562)}:{args.last}"],84)
    if args.first<=536 and args.last>=561:
        run(sys.executable,"-B",work/"v31/edit/grade_bridge.py",plates/"bridge-marine",plates/"bridge-studio",
            work/REFERENCE/"floor-gain.npy",args.output/"underwater-transition.mkv",
            "--first",536,"--last",561,"--blend-start",543,"--blend-end",557)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",nargs="?",choices=("verify","plan","solve","render"),default="plan")
    p.add_argument("--project",type=Path,required=True,help="Pinned public examples/titanic/source/project")
    p.add_argument("--assets",type=Path,help="Extracted continuous assets project root; defaults to --project")
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--isaac-python",default=sys.executable,help="Isaac Sim 5.1 Python executable")
    p.add_argument("--blender",default="blender",help="Blender 4.5 executable")
    p.add_argument("--robot-visual",type=Path,help="Converted official Vega 1P / Sharpa presentation USD")
    p.add_argument("--cpu",action="store_true",help="Render with Cycles CPU; the production take used OptiX")
    p.add_argument("--first",type=int,default=536,help="First zero-based film frame (462–676)")
    p.add_argument("--last",type=int,default=561,help="Last zero-based film frame, inclusive")
    args = p.parse_args()
    if not 462<=args.first<=args.last<=676:
        p.error("Choose a frame range within 462–676")
    args.output=args.output.resolve()
    work=project_view(args)
    if args.action=="plan":
        planning(work,args.output)
    elif args.action=="solve":
        solve(args,work)
    elif args.action=="render":
        render(args,work)


if __name__=="__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
