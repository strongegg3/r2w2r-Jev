"""Render local frames of the restored 96-frame handoff through its production camera."""
import argparse
from pathlib import Path
import sys

import bpy


p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--out', required=True, type=Path)
p.add_argument('--frames', required=True)
p.add_argument('--samples', required=True, type=int)
p.add_argument('--size', nargs=2, type=int, required=True)
p.add_argument('--device', choices=('cpu', 'optix'), required=True)
a = p.parse_args(sys.argv[sys.argv.index('--') + 1:])
frames = [int(x) for x in a.frames.split(',')]
scene = bpy.context.scene
if any(f < 0 or f >= 96 for f in frames) or (scene.frame_start, scene.frame_end) != (1, 96):
    raise ValueError('Unexpected handoff time range')
if a.device == 'optix':
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.refresh_devices()
    if not any(d.type == 'OPTIX' for d in prefs.devices):
        raise ValueError('OptiX device unavailable. Select --device cpu to render on CPU.')
    for device in prefs.devices:
        device.use = device.type == 'OPTIX'
scene.cycles.device = 'GPU' if a.device == 'optix' else 'CPU'
scene.cycles.samples = a.samples
scene.cycles.use_denoising = True
scene.render.use_persistent_data = True
scene.render.resolution_x, scene.render.resolution_y = a.size
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.render.image_settings.color_mode = 'RGB'
scene.render.fps = 24
scene.camera.data.sensor_fit = 'HORIZONTAL'
a.out.mkdir(parents=True, exist_ok=True)
for f in frames:
    scene.frame_set(f + 1)
    bpy.context.view_layer.update()
    scene.render.filepath = str((a.out / f'frame_{f:04d}.png').resolve())
    bpy.ops.render.render(write_still=True)
