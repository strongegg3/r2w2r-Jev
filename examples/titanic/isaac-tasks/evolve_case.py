"""Run the native bow-contact experiment through the Real2Worlds2Real evolution ledger (Linux)."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


TASK = Path(__file__).resolve().parent
CONTEXT = {"experience_module": "articulated-palm-support", "backend": "Isaac Sim 5.1 / CPU PhysX",
           "mechanism": "two_person_palm_support"}


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", required=True, type=Path, help="The real2sim directory in the checkout")
    parser.add_argument("--root", required=True, type=Path, help="Directory for experiment records")
    parser.add_argument("--isaac-python", default=sys.executable)
    parser.add_argument("--name", default="bow-physical-support")
    parser.add_argument("action", choices=("recall", "propose", "run", "review", "status"))
    parser.add_argument("--review", type=Path, help="Reviewer-authored JSON required for scoped adoption")
    args = parser.parse_args()
    sys.path.insert(0, str(args.framework.resolve()/"src"))
    from calibrated_scene_reconstruction.agent import evolution as ledger
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    run = root / args.name
    if args.action == "recall":
        print(json.dumps(ledger.recall(root, CONTEXT), indent=2))
        return
    if args.action == "status":
        print(json.dumps(ledger.status(run), indent=2))
        return
    if args.action == "review":
        if not args.review:
            parser.error("Provide --review after inspecting the native traces, failures and visual evidence")
        review = json.loads(args.review.read_text(encoding="utf8"))
        review["entrypoints"] = [str(TASK/p) for p in ("physics_actor.py", "compare_runs.py", "EXPERIENCE.md")]
        print(json.dumps(ledger.promote(run, review), indent=2))
        return

    results = root / (args.name + "-outputs")
    results.mkdir(exist_ok=True)
    reference = TASK / "inputs/reference.npz"
    solver = TASK / "physics_actor.py"
    compare = TASK / "compare_runs.py"
    procedure = TASK / "EXPERIENCE.md"
    checks = []
    for name, kind, opts in [("initial", "regression", ["--approach", "across"]),
                             ("production", "native", []), ("control", "native", ["--no-support"])]:
        out = results / name
        checks.append(dict(id=name, kind=kind, argv=[args.isaac_python, str(solver), "--reference",
            str(reference), "--out", str(out), *opts], cwd=str(TASK), inputs=[str(reference)],
            artifacts=[str(out/"motion.npz"), str(out/"physics.json")], timeout_seconds=600))
    case_files = [str(results/n/f) for n in ("production","control","initial") for f in ("motion.npz","physics.json")]
    checks.append(dict(id="contact-intervention", kind="integration", argv=[args.isaac_python, str(compare),
        "--nominal", str(results/"production"), "--control", str(results/"control"),
        "--initial", str(results/"initial"), "--out", str(results/"contact-checks.json")],
        cwd=str(TASK), inputs=case_files, artifacts=[str(results/"contact-checks.json")], timeout_seconds=120))
    if args.action == "propose":
        spec = dict(id=args.name, module="physics", change_kind="procedure", context=CONTEXT,
            gap="Keyed bow characters do not expose dynamics or load transfer at the two wrists.",
            hypothesis="An outside arm approach clears the torso, while compliant tracking permits upward palm impulses.",
            acceptance=["A repeat of the across-body approach must expose unintended torso loads.",
              "The new approach must avoid the unintended torso contact and both palms must supply upward load.",
              "Removing only the two palm-to-sleeve pairs must suppress their load and change the resulting wrist heights.",
              "All samples must be finite and the joint pivots must remain closed."],
            baseline=[str(reference)], implementation=list(map(str,(solver, compare, procedure, Path(__file__).resolve()))),
            native_required=True, checks=checks)
        print(json.dumps(ledger.propose(root, spec), indent=2))
        return
    summaries = []
    for check in checks:
        row = ledger.check(run, check["id"])
        summary = {key: row.get(key) for key in ("check","kind","passed","returncode","elapsed_seconds","error")}
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
        if not row["passed"]:
            raise RuntimeError(f"Failed native ledger check: {check['id']}. Inspect its saved log.")
    # Public receipt contains portable names. The ledger retains full hashes and native logs locally.
    evidence = {path.relative_to(results).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in sorted(results.glob("*/*")) if path.name in ("motion.npz","physics.json")}
    dump(results/"execution-receipt.json", {"context": CONTEXT, "checks": summaries, "artifacts_sha256": evidence})


if __name__ == "__main__":
    main()
