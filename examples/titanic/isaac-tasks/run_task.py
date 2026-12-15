"""Re-run the Titanic bow performance, grip transfer and ship-wave coupling in Isaac Sim 5.1."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def run_script(python, relative, *args):
    subprocess.run([python, HERE / relative, *args], check=True)


def run_usd(python, relative, *args):
    # The Isaac pip environment exposes OpenUSD after Kit starts.
    entry = (
        "import runpy,sys,pathlib;from isaacsim import SimulationApp;"
        "app=SimulationApp({'headless':True});sys.argv=sys.argv[1:];"
        "sys.path.insert(0,str(pathlib.Path(sys.argv[0]).parent));"
        "runpy.run_path(sys.argv[0],run_name='__main__');app.close()"
    )
    subprocess.run([python, "-c", entry, HERE / relative, *args], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/titanic-isaac"),
                        help="A new output directory")
    parser.add_argument("--isaac-python", default=sys.executable, help="Python from Isaac Sim 5.1")
    parser.add_argument("--task", choices=("all","cast","handoff","ocean"), default="all")
    parser.add_argument("--render", action="store_true", help="Also render the cast sequence and/or ship controls in Isaac RTX")
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Choose a new output directory: {out}")
    reference = HERE / "inputs/reference.npz"
    assets = HERE / "assets"
    if not (HERE/"inputs").is_dir():
        parser.error("Extract the complete public Isaac task ZIP before running this entry point.")
    out.mkdir(parents=True)
    python=args.isaac_python
    if args.task in ("all","cast"):
        c=out/"cast"
        for name, extra in [("initial", ["--approach","across"]), ("production", []), ("control", ["--no-support"])]:
            print(f"Solving cast {name}", flush=True)
            run_script(python,"physics_actor.py","--reference",reference,"--out",c/name,*extra)
        run_script(python,"compare_runs.py","--initial",c/"initial","--nominal",c/"production",
                   "--control",c/"control","--out",c/"contact-checks.json")
        shutil.copytree(assets,c/"assets")
        stage=c/"Bow_Cast.usdc"
        run_usd(python,"build_cast_replay.py","--assets",c/"assets","--motion",c/"production/motion.npz","--out",stage)
        if args.render:
            run_script(python,"render_cast.py","--stage",stage,"--frames","all","--out",c/"rtx")
    if args.task in ("all","handoff"):
        h=out/"handoff"
        for name, extra in [("receive",[]),("miss",["--no-catch"])]:
            print(f"Solving handoff {name}",flush=True)
            run_script(python,"handoff/run_handoff.py","--input",HERE/"handoff/inputs","--out",h/name,*extra)
        run_script(python,"handoff/check_transfer.py","--receive",h/"receive","--miss",h/"miss","--out",h/"comparison.json")
    if args.task in ("all","ocean"):
        o=out/"ocean"
        source=HERE/"ocean/native"
        print("Solving the ship surge and free-surface wave reaction",flush=True)
        run_script(python,"ocean/isaac_wave_ship.py",o)
        run_usd(python,"ocean/wave_stage.py",o/"wave-field.npz",o/"Ship_Wave.usdc","--ship-geometry",source/"Ship_Wave.usdc")
        # The exhaust layer uses hull-local coordinates. Rebind its validated
        # gas sequence, lighting and camera to the newly computed ship stage.
        for name in ("gas","lighting"):
            shutil.copytree(source/name,o/name)
        shutil.copy2(source/"Liner.usda",o/"Liner.usda")
        if args.render:
            run_script(python,"ocean/wake_rtx.py",o/"wave-field.npz",o/"Liner.usda",o/"rtx","--frame","72")
    print(f"Completed {args.task}; outputs are in {out}.",flush=True)


if __name__ == "__main__":
    main()
