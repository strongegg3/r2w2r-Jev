"""Measure the screen-space drift of the bow-wave origin relative to the moving hull."""
from pathlib import Path
import json
import sys
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

folder=Path(__file__).resolve().parent
tag=sys.argv[sys.argv.index('--')+1]
scene=bpy.context.scene
sea=scene.objects['Atlantic_Wave_Field']
ship=scene.objects['RMS_Titanic']
reports={}
for camera_name, canvas in [('Atlantic approach | 4x5',(1080,1350)),('Atlantic crossing | 16x9',(1152,648))]:
    scene.render.resolution_x,scene.render.resolution_y=canvas
    cam=scene.objects[camera_name]
    # The crest is measured at its design station in plan view. The heaving
    # hull's local deck orientation is not imposed on this patch of water.
    station=Vector((-132.8,-1.35,.25))
    frames=[]
    for frame in range(1,97):
        scene.frame_set(frame)
        wake=sea.matrix_world@station
        intended=station.copy();intended.x+=ship.matrix_world.translation.x
        a=world_to_camera_view(scene,cam,wake);b=world_to_camera_view(scene,cam,intended)
        frames.append([float((a[0]-b[0])*canvas[0]),float((a[1]-b[1])*canvas[1])])
    reports[camera_name]=dict(peak_screen_error_px=np.linalg.norm(frames,axis=1).max().item(),error_xy_px=frames)
(folder/(tag+'-projection.json')).write_text(json.dumps(reports))
print({k:round(v['peak_screen_error_px'],2) for k,v in reports.items()})
