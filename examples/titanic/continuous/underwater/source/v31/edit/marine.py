"""Photograph the continuous near-bed camera move in the original marine set."""
import argparse
import json
import re
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v9/water"))
import shoot_take


def render(a):
    bridge = np.load(a.bridge)
    frames = bridge["frames"].tolist()
    source = json.loads((ROOT / "v29/ending/selected/descent-take.json").read_text())
    original = json.loads((ROOT / "v9/water/take.json").read_text())
    anchor_row = next(r for r in original["records"] if r["frame"] >= 454 and round(r["tick480"]) >= 312)
    anchor = (1108.0 + anchor_row["tick480"]) / 480.0
    expand = shoot_take.expanded_surface
    shoot_take.expanded_surface = lambda mesh, level, clock, tick: expand(mesh, level, anchor if tick == 312 else clock, tick)
    create_water = shoot_take.exterior.stage.water

    def build_water(level):
        update = create_water(level)
        return lambda clock: update(min(clock, anchor))

    shoot_take.exterior.stage.water = build_water
    stage = shoot_take.underwater_stage
    with np.load(ROOT / original["motion_cache"]) as old:
        light_target = old["xyz_m"][-1, 0].copy()
    shoot_take.underwater_stage = lambda scene, level, floor, target: stage(scene, level, floor, light_target)

    source["records"] = [
        dict(frame=int(fr), tick480=float(bridge["native_seconds"][k] * 480),
             camera_matrix_world=bridge["marine_camera"][k].tolist(), lens_mm=float(bridge["lens_mm"][k]))
        for k, fr in enumerate(frames)
    ]
    a.out.mkdir(parents=True, exist_ok=True)
    # Each worker gets its own manifest; inputs are shared read-only.
    a.plan = a.out / ("camera-" + re.sub(r"[^0-9]+", "-", a.frames) + ".json")
    a.plan.write_text(json.dumps(source))
    np.savez_compressed(a.plan.with_suffix(".npz"), xyz_m=bridge["xyz_m"], quat_xyzw=bridge["quat_xyzw"])

    def set_projection(scene, *args):
        filename = Path(scene.render.filepath).name
        frame = int(re.match(r"frame_(\d+)", filename).group(1))
        k = frames.index(frame)
        cam = scene.camera.data
        cam.type = "PERSP" if bridge["perspective"][k] else "ORTHO"
        cam.ortho_scale = float(bridge["ortho_width_m"][k])
        cam.lens = float(bridge["lens_mm"][k])
        cam.shift_x = float(bridge["shift_x"][k])
        cam.shift_y = float(bridge["shift_y"][k])
        if "clip_start_m" in bridge:
            cam.clip_start = float(bridge["clip_start_m"][k])
        bpy.context.view_layer.update()

    bpy.app.handlers.render_pre.append(set_projection)
    a.optics_test = "final"
    try:
        shoot_take.main(a)
    finally:
        bpy.app.handlers.render_pre.remove(set_projection)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--bridge", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--frames", required=True)
    cli.add_argument("--width", default=1080, type=int)
    cli.add_argument("--height", default=1350, type=int)
    cli.add_argument("--samples", default=48, type=int)
    cli.add_argument("--cpu", action="store_true")
    render(cli.parse_args(sys.argv[sys.argv.index("--")+1:]))
