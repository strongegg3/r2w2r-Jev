"""Expose the macro look through the registered cameras shared with the marine stage."""
import argparse
from pathlib import Path
import sys

import bpy
from mathutils import Matrix
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "v3/photo"))
import film


def optical_bench(scene, args):
    reference = np.load(ROOT / "v3/physics/sealed-center-wet/motion.npz")
    materials, _ = film.optical_stage(scene, reference, False, args.samples, args.cpu,
                                       args.width, args.height)
    backlight = bpy.data.objects["Fixed diffused backlight"]
    backlight.visible_camera = False
    backlight.visible_shadow = False
    scene.cycles.use_animated_seed = False
    scene.cycles.seed = 417
    scene.cycles.adaptive_min_samples = min(18, args.samples)
    scene.cycles.adaptive_threshold = .015
    mesh = np.load(ROOT / "v3/air/sealed-center-final-output/surface/frame_0602.npz")
    vertices, triangles = mesh["xyz_m"], mesh["tri"]
    interfaces = film.matched_corner_interfaces(vertices, triangles, mesh["material_group"], reference)
    vertices, interfaces = film.base.optical_boundaries(vertices, triangles, interfaces)
    tank = film.base.water_object("Resting outer water boundary for macro optics")
    film.base.replace_mesh(tank, vertices, triangles, materials, interfaces)
    return [bpy.data.objects[str(n)] for n in reference["names"]]


def run(args):
    plan = np.load(args.plan)
    scene = bpy.context.scene
    objects = optical_bench(scene, args)
    camera = scene.camera
    camera.data.sensor_fit = "HORIZONTAL"
    camera.data.sensor_width = 36.
    camera.data.dof.use_dof = False
    args.out.mkdir(parents=True, exist_ok=True)
    requested = set()
    for token in args.frames.split(","):
        start, separator, end = token.partition(":")
        requested.update(range(int(start), int(end if separator else start)+1))
    indices = {int(n): i for i,n in enumerate(plan["frames"])}
    for frame in sorted(requested):
        i = indices[frame]
        destination = args.out / f"frame_{frame:04d}.png"
        if destination.exists():
            continue
        pose = plan["studio_camera"][i]
        camera.matrix_world = Matrix(pose.tolist())
        camera.data.type = "PERSP" if plan["perspective"][i] else "ORTHO"
        camera.data.lens = float(plan["lens_mm"][i])
        camera.data.ortho_scale = float(plan["ortho_width_m"][i])
        camera.data.shift_x = float(plan["shift_x"][i])
        camera.data.shift_y = float(plan["shift_y"][i])
        xyz = plan["studio_xyz_m"][i]
        depth = (pose[:3,3] - xyz) @ pose[:3,2]
        if depth.min() <= .003:
            raise ValueError(f"Surface behind camera at {frame}")
        camera.data.clip_start = float(plan["clip_start_m"][i])
        camera.data.clip_end = max(4., camera.data.clip_start + 4., float(depth.max()) + 3.)
        film.base.position_jewellery(objects, xyz, plan["studio_quat_xyzw"][i])
        bpy.context.view_layer.update()
        temp = destination.with_suffix(".partial.png")
        scene.render.filepath = str(temp.resolve())
        bpy.ops.render.render(write_still=True)
        temp.replace(destination)
        print("BRIDGE STUDIO", frame, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", required=True)
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1350)
    parser.add_argument("--samples", type=int, default=84)
    parser.add_argument("--cpu", action="store_true")
    run(parser.parse_args(sys.argv[sys.argv.index("--")+1:]))
