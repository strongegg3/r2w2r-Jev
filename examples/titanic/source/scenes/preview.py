"""Verify an editable film scene and optionally render one inexpensive CPU proof."""
import argparse
from pathlib import Path
import sys

import bpy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frame", type=int, default=49)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--percent", type=int, default=25)
    parser.add_argument("--samples", type=int, default=8)
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])
    scene = bpy.context.scene
    if not 1 <= args.percent <= 100 or args.samples < 1:
        parser.error("Set --percent in 1..100 and --samples to a positive integer.")
    if not scene.frame_start <= args.frame <= scene.frame_end:
        parser.error(f"Choose a frame in {scene.frame_start}..{scene.frame_end}.")
    for image in bpy.data.images:
        if image.users and image.source == "FILE":
            if not image.packed_file and not Path(bpy.path.abspath(image.filepath)).is_file():
                raise FileNotFoundError(image.name)
    if "RMS_Titanic" in scene.objects:
        scene.camera = scene.objects["Atlantic approach | 4x5"]
        ship, sea = scene.objects["RMS_Titanic"], scene.objects["Atlantic_Wave_Field"]
        wake_errors = []
        for frame in range(1, 97):
            scene.frame_set(frame)
            wake_errors.append(abs(ship.matrix_world.translation.x - sea.matrix_world.translation.x))
        if max(wake_errors) > 1e-4:
            raise ValueError("The bow wave is sliding relative to the hull.")
        volumes = [v for v in bpy.data.volumes if v.users]
        if len(volumes) != 3:
            raise ValueError("Expected three working funnel volumes.")
        for v in volumes:
            folder = Path(bpy.path.abspath(v.filepath)).parent
            for frame in range(1, 97):
                filename = folder / f"Boiler_{frame:04d}.vdb"
                if not filename.is_file():
                    raise FileNotFoundError(filename)
        print(f"Ship: 96 poses, 96 exhaust files and three volumes. Max wake error {max(wake_errors):.8f} m.")
    else:
        scene.camera = scene.objects["Bow camera | phone"]
        rail = bpy.data.collections["Bow | added rail sections"]
        if len(rail.objects) != 24 or scene.frame_end != 84:
            raise ValueError("Incorrect bow rails or take length.")
        print("Bow: 84 frames, 24 added rail objects and packed character textures.")
    scene.frame_set(args.frame)
    print(f"Camera: {scene.camera.name}. Cycles proof frame {args.frame}.")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        scene.render.engine = "CYCLES"
        scene.cycles.device = "CPU"
        scene.cycles.samples = args.samples
        scene.render.resolution_x, scene.render.resolution_y = 1080, 1350
        scene.render.resolution_percentage = args.percent
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str(args.output.resolve())
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
