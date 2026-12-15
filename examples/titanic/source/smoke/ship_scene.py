"""Build the ship shot with a simulated exhaust field, or render a CPU proof."""
import argparse
import os
from pathlib import Path
import sys

import bpy
from mathutils import Vector


HERE = Path(__file__).resolve().parent
SHIP = HERE.parent / "scenes/Ship/Atlantic_Wake.blend"
SEQUENCE = HERE / "frames/Exhaust_0001.vdb"
SOURCE_OBJECTS = {"Coal_exhaust_1", "Coal_exhaust_2", "Coal_exhaust_3"}
CAMERA = "Exhaust | port tracking study"
VOLUME = "Boiler exhaust | simulated density"
SUNSET = "Atlantic exhaust | sunset"
INSPECTION = "Atlantic exhaust | inspection"


def relative(path, directory):
    return "//" + Path(os.path.relpath(path, directory)).as_posix()


def material(multiplier):
    mat = bpy.data.materials.new("Funnel exhaust | optical density")
    mat.use_nodes = True
    tree = mat.node_tree
    tree.nodes.clear()
    shader = tree.nodes.new("ShaderNodeVolumePrincipled")
    shader.inputs["Density Attribute"].default_value = "density"
    shader.inputs["Density"].default_value = multiplier
    shader.inputs["Color"].default_value = (0.21, 0.19, 0.18, 1.0)
    shader.inputs["Anisotropy"].default_value = 0.24
    out = tree.nodes.new("ShaderNodeOutputMaterial")
    tree.links.new(shader.outputs["Volume"], out.inputs["Volume"])
    return mat


def build(output, ship_file, first_vdb, multiplier, frame):
    ship_file = ship_file.resolve()
    files = [first_vdb.with_name(f"Exhaust_{n:04d}.vdb") for n in range(1, 97)]
    missing = [p for p in [ship_file, *files] if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} assets, first is {missing[0]}")
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.name = SUNSET
    with bpy.data.libraries.load(str(ship_file), link=True) as (source, target):
        if not SOURCE_OBJECTS.issubset(source.objects) or len(source.worlds) != 1:
            raise ValueError("Expected the published Atlantic ship scene")
        target.objects = [name for name in source.objects if name not in SOURCE_OBJECTS]
        target.worlds = source.worlds[:]
    for obj in target.objects:
        scene.collection.objects.link(obj)
    scene.world = target.worlds[0]
    ship = scene.objects["RMS_Titanic"]

    data = bpy.data.volumes.new("Hull coordinates | shared boiler flow")
    data.filepath = relative(first_vdb.resolve(), output.parent)
    data.is_sequence = True
    data.frame_start, data.frame_duration = 1, 96
    data.sequence_mode = "CLIP"
    data.materials.append(material(multiplier))
    data.display.density = 0.65
    smoke = bpy.data.objects.new(VOLUME, data)
    scene.collection.objects.link(smoke)
    smoke.parent = ship

    camera_data = bpy.data.cameras.new("Port-side funnel lens")
    camera_data.lens, camera_data.clip_end = 54, 13000
    camera_data.sensor_fit, camera_data.sensor_width = "HORIZONTAL", 36
    camera = bpy.data.objects.new(CAMERA, camera_data)
    scene.collection.objects.link(camera)
    camera.parent = ship
    camera.location = Vector((-150, -107, 22))
    target_point = Vector((12, 0, 39))
    camera.rotation_euler = (target_point-camera.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = camera
    scene.frame_start, scene.frame_end = 1, 96
    scene.render.fps = 24
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 48
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 6
    scene.cycles.volume_bounces = 1
    scene.cycles.volume_step_rate = 0.85
    scene.render.resolution_x, scene.render.resolution_y = 1280, 720
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.exposure = 0.25
    scene.unit_settings.system = "METRIC"
    inspection = scene.copy()
    inspection.name = INSPECTION
    inspection.use_fake_user = True
    inspection.world = bpy.data.worlds.new("Inspection | overcast daylight")
    inspection.world.use_nodes = True
    backdrop = inspection.world.node_tree.nodes.get("Background")
    backdrop.inputs["Color"].default_value = (0.77, 0.81, 0.85, 1)
    backdrop.inputs["Strength"].default_value = 0.8
    side = camera.copy()
    side.name = "Exhaust | four-funnel inspection"
    side.data = camera.data.copy()
    side.data.lens = 42
    side.location = (-13,-165,25)
    side.rotation_euler = (Vector((6,0,42))-side.location).to_track_quat("-Z","Y").to_euler()
    inspection.collection.objects.link(side)
    inspection.camera = side
    inspection.frame_set(frame)
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
            area.spaces.active.clip_end = 15000
            area.spaces.active.overlay.show_overlays = False
    for lib in bpy.data.libraries:
        lib.filepath = relative(ship_file, output.parent)
    scene.frame_set(frame)
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=str(output), compress=True, relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=str(output))


def check(scene, frames):
    if any(obj.name in SOURCE_OBJECTS for obj in scene.objects):
        raise ValueError("Original exhaust material is still present")
    smoke = scene.objects[VOLUME]
    if smoke.parent != scene.objects["RMS_Titanic"] or not smoke.data.is_sequence or smoke.data.frame_duration != 96:
        raise ValueError("The cache must use the moving hull coordinate system for all 96 frames")
    for f in frames:
        scene.frame_set(f)
        ds = smoke.evaluated_get(bpy.context.evaluated_depsgraph_get()).data
        ds.grids.load()
        if ds.grids.error_message or not ds.grids.get("density"):
            raise ValueError(f"Frame {f}: {ds.grids.error_message or 'missing density'}")
        if not ds.grids.frame_filepath.endswith(f"Exhaust_{f:04d}.vdb"):
            raise ValueError(f"Frame {f}: unexpected cache file {ds.grids.frame_filepath}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, help="Create a linked Blender stage at this path")
    parser.add_argument("--ship", type=Path, default=SHIP)
    parser.add_argument("--first-vdb", type=Path, default=SEQUENCE)
    parser.add_argument("--density", type=float, default=0.55, help="Optical density multiplier")
    parser.add_argument("--frame", type=int, default=49, choices=range(1,97), metavar="1..96")
    parser.add_argument("--camera", choices=["funnels","film","wide","inspection"], default="funnels")
    parser.add_argument("--render", type=Path)
    parser.add_argument("--sequence", type=Path, help="Render frames 1–96 as PNGs to this directory")
    parser.add_argument("--percent", type=int, default=100)
    parser.add_argument("--samples", type=int, default=32)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if args.build:
        build(args.build, args.ship, args.first_vdb, args.density, args.frame)
    scene = bpy.data.scenes[INSPECTION if args.camera == "inspection" else SUNSET]
    bpy.context.window.scene = scene
    check(scene, sorted({1, args.frame, 96}))
    scene.frame_set(args.frame)
    cameras = {"funnels": CAMERA, "film": "Atlantic approach | 4x5", "wide": "Atlantic crossing | 16x9",
               "inspection": "Exhaust | four-funnel inspection"}
    scene.camera = scene.objects[cameras[args.camera]]
    if args.render or args.sequence:
        if not 0 < args.percent <= 100 or args.samples < 1:
            parser.error("Choose a render scale in 1–100 and at least one sample.")
        if args.camera == "film":
            scene.render.resolution_x, scene.render.resolution_y = 1080, 1350
        scene.render.resolution_percentage = args.percent
        scene.cycles.samples = args.samples
        if args.render:
            args.render.parent.mkdir(parents=True, exist_ok=True)
            scene.render.filepath = str(args.render.resolve())
            bpy.ops.render.render(write_still=True)
        if args.sequence:
            args.sequence.mkdir(parents=True, exist_ok=True)
            scene.render.use_persistent_data = True
            scene.render.filepath = str((args.sequence/"Exhaust_").resolve())
            bpy.ops.render.render(animation=True)


if __name__ == "__main__":
    main()
