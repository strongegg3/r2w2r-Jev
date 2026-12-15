"""Photograph the solved descent with the optics of the outgoing marine shot."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args):
    sys.path.insert(0, str(ROOT / "v9/water"))
    import shoot_take

    plan = json.loads(args.plan.read_text())
    old = json.loads((ROOT / "v9/water/take.json").read_text())
    rows = plan["records"]
    first = json.loads((args.plan.parent / "camera.json").read_text())["first_candidate_frame"]
    start = args.start if args.start is not None else first
    if args.end < start:
        raise ValueError("The end frame precedes the first changed exposure")
    chosen = [r for r in rows if start <= r["frame"] <= args.end]
    if len(chosen) != args.end - start + 1:
        raise ValueError("Incomplete exposure clock")
    args.out.mkdir(parents=True, exist_ok=True)

    # The outgoing marine negative rendered f454–488 in one process. From
    # f462 on, it held the last available near-surface mesh (field tick 312).
    # Preserve its refracting boundary and distant swell independently of
    # which exposure starts this render worker, including if a job is resumed.
    anchor_row = next(r for r in old["records"] if r["frame"] >= 454 and round(r["tick480"]) >= 312)
    anchor = (1108.0 + anchor_row["tick480"]) / 480.0
    surface = shoot_take.expanded_surface
    shoot_take.expanded_surface = lambda mesh, level, clock, wet: surface(mesh, level, anchor if wet == 312 else clock, wet)
    make_ocean = shoot_take.exterior.stage.water
    def make_matching_ocean(level):
        update = make_ocean(level)
        return lambda clock: update(min(clock, anchor))
    shoot_take.exterior.stage.water = make_matching_ocean

    # The original underwater light rig is anchored to the original bed. A
    # new take can have a different resting position, while the lights in this
    # continuous tracking shot stay at their recorded world-space positions.
    with np.load(ROOT / old["motion_cache"], allow_pickle=False) as old_cache:
        light_target = old_cache["xyz_m"][-1, 0].copy()
    make_stage = shoot_take.underwater_stage
    shoot_take.underwater_stage = lambda scene, level, floor, target: make_stage(scene, level, floor, light_target)
    args.frames = f"{start}:{args.end}"
    args.optics_test = "final"
    identity = dict(motion_sha256=digest(ROOT / plan["motion_cache"]), pose_sha256=digest(args.plan.with_suffix(".npz")),
                    plan_sha256=digest(args.plan), first_frame=first, last_frame=546,
                    floor_lighting_world_m=light_target.tolist(), surface_anchor_frame=anchor_row["frame"],
                    samples=args.samples, width=args.width, height=args.height)
    receipt = args.out / "source.json"
    if receipt.exists() and json.loads(receipt.read_text()) != identity:
        raise ValueError("The negative directory contains another input take")
    receipt.write_text(json.dumps(identity, indent=2) + "\n")
    shoot_take.main(args)
    for r in chosen:
        path = args.out / f"frame_{r['frame']:04d}.png"
        if not path.is_file() or path.stat().st_size < 1000:
            raise RuntimeError(f"Missing complete exposure {path}")
    print(f"Completed marine photography, frames {start}–{args.end}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--plan", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--start", type=int)
    p.add_argument("--end", type=int, default=546)
    p.add_argument("--samples", type=int, default=48)
    p.add_argument("--width", type=int, default=1080)
    p.add_argument("--height", type=int, default=1350)
    p.add_argument("--cpu", action="store_true")
    run(p.parse_args(sys.argv[sys.argv.index("--") + 1:]))
