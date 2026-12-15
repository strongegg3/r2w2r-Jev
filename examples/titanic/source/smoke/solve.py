"""Bake heated gas from moving funnel outlets in an inertial frame (Blender 4.5)."""
import argparse
import json
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Quaternion, Vector


ROOT = Path(__file__).resolve().parents[1]
FPS = 24
METRES_PER_BU = 10.
ORIGIN = Vector((0., 0., 40.))
LO = Vector((-106., -46., 8.))
HI = Vector((108., 46., 115.))
OUTLETS = [(-45.15, 0., 40.2), (-12.15, 0., 40.2), (20.85, 0., 39.7)]


def point_m_to_bu(p):
    return (Vector(p) - ORIGIN) / METRES_PER_BU


def ship_transform(index, motion):
    xyz, quat = motion['xyz_m'], motion['quat_xyzw']
    if index < 0:
        # Extend the measured initial velocity into the warm-up with initial attitude.
        pos = xyz[0] + index * (xyz[1]-xyz[0])
        q = quat[0]
    else:
        pos = xyz[index]
        q = quat[index]
    return Vector(pos), Quaternion((q[3], q[0], q[1], q[2])).normalized()


def make_domain(args):
    bpy.ops.mesh.primitive_cube_add(size=1,location=point_m_to_bu((LO+HI)/2))
    obj = bpy.context.object
    obj.name = 'Open atmosphere'
    obj.dimensions = (HI-LO) / METRES_PER_BU
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    mod = obj.modifiers.new('Incompressible gas','FLUID')
    mod.fluid_type = 'DOMAIN'
    d = mod.domain_settings
    d.domain_type = 'GAS'
    d.resolution_max = args.resolution
    d.use_adaptive_domain = False
    d.cache_directory = '//cache'
    d.cache_type = 'MODULAR'
    d.cache_data_format = 'OPENVDB'
    d.cache_resumable = True
    d.cache_frame_start = 1
    d.cache_frame_end = args.warmup + args.frames
    d.openvdb_data_depth = '16'
    d.use_adaptive_timesteps = True
    d.timesteps_min = 1
    d.timesteps_max = 5
    d.cfl_condition = 2.
    d.alpha = 0.
    d.beta = .88
    d.vorticity = 0.0
    return obj


def make_emitter(i, center, args, motion):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12)
    obj = bpy.context.object
    obj.name = 'Working funnel %d' % (i+1)
    # The outlet mesh is lifted just above the rim; its object origin stays on the moving rim.
    obj.scale = Vector((3.35,2.35, .79)) / METRES_PER_BU
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    for vertex in obj.data.vertices:
        vertex.co.z += .96 / METRES_PER_BU
    obj.rotation_mode = 'QUATERNION'
    mod = obj.modifiers.new('Heated smoke inflow','FLUID')
    mod.fluid_type = 'FLOW'
    s = mod.flow_settings
    s.flow_type,s.flow_behavior = 'SMOKE','INFLOW'
    s.density = [.80,.76,.72][i]
    s.temperature = [.72,.69,.65][i]
    s.surface_distance = .18
    s.volume_density = 1.
    s.use_initial_velocity = True
    s.velocity_factor = 1.
    s.velocity_coord = (0., .025*(i-1), [1.80,1.69,1.74][i])
    s.subframes = 1
    animate_on_ship(obj,center,args,motion)


def animate_on_ship(obj,center,args,motion):
    for f in range(1,args.frames+args.warmup+1):
        ship, q = ship_transform(f-1-args.warmup,motion)
        obj.location = point_m_to_bu(ship + q @ Vector(center))
        obj.rotation_quaternion = q
        obj.keyframe_insert(data_path='location',frame=f)
        obj.keyframe_insert(data_path='rotation_quaternion',frame=f)
    for curve in obj.animation_data.action.fcurves:
        for point in curve.keyframe_points:
            point.interpolation = 'LINEAR'


def make_stack_obstacle(i, center, args, motion):
    # A moving, closed funnel body excludes gas from the casing.
    # Its top is below the inflow; the ellipsoid emits into the open atmosphere.
    bpy.ops.mesh.primitive_cylinder_add(vertices=36, radius=1., depth=2.)
    obj = bpy.context.object
    obj.name = 'Stack casing %d' % (i+1)
    obj.scale = Vector((3.92, 2.83, 10.)) / METRES_PER_BU
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    for v in obj.data.vertices:
        z_m = v.co.z * METRES_PER_BU - 10.75
        v.co.z = z_m / METRES_PER_BU
        v.co.x += .13 * z_m / METRES_PER_BU
    obj.rotation_mode = 'QUATERNION'
    mod = obj.modifiers.new('Impermeable casing','FLUID')
    mod.fluid_type = 'EFFECTOR'
    mod.effector_settings.effector_type = 'COLLISION'
    mod.effector_settings.surface_distance = 0.
    mod.effector_settings.subframes = 1
    animate_on_ship(obj,center,args,motion)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--resolution',type=int,default=252)
    p.add_argument('--warmup',type=int,default=144)
    p.add_argument('--frames',type=int,default=96)
    p.add_argument('--no-middle',action='store_true')
    p.add_argument('--scene-only',action='store_true',help='Write the editable scene without running the bake')
    args = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    if not (64 <= args.resolution <= 1024 and 1 <= args.frames <= 96 and 0 <= args.warmup <= 180):
        p.error('Check resolution, frames and warmup')
    args.work = args.work.resolve()
    args.work.mkdir(exist_ok=True,parents=True)
    if (args.work/'cache').exists():
        p.error('Use a new work directory to avoid mixing caches')
    with np.load(ROOT/'scenes/Ship/ship-motion.npz') as source:
        motion = {name:source[name] for name in ('xyz_m','quat_xyzw')}
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.frame_start,scene.frame_end = 1,args.warmup+args.frames
    scene.render.fps = FPS
    scene.gravity = (0,0,-9.81/METRES_PER_BU)
    bpy.context.preferences.filepaths.save_version = 0
    domain = make_domain(args)
    for i,center in enumerate(OUTLETS):
        if args.no_middle and i == 1:
            continue
        make_emitter(i,center,args,motion)
    for i, center in enumerate([*OUTLETS,(53.85,0.,39.7)]):
        make_stack_obstacle(i,center,args,motion)
    scene.frame_set(1)
    bpy.ops.object.select_all(action='DESELECT')
    domain.select_set(True)
    bpy.context.view_layer.objects.active = domain
    bpy.ops.wm.save_as_mainfile(filepath=str(args.work/'solver.blend'),relative_remap=False)
    settings = dict(blender=bpy.app.version_string, frames=args.frames, warmup=args.warmup,
                    resolution=args.resolution, no_middle=args.no_middle, fps=FPS,
                    metres_per_bu=METRES_PER_BU, domain_min_m=list(LO), domain_max_m=list(HI),
                    origin_m=list(ORIGIN), outlets_ship_m=OUTLETS)
    (args.work/'settings.json').write_text(json.dumps(settings,indent=2))
    if args.scene_only:
        return
    result = bpy.ops.fluid.bake_data()
    if result != {'FINISHED'}:
        raise RuntimeError(f'Mantaflow bake did not finish: {result}')
    data = list((args.work/'cache/data').glob('fluid_data_*.vdb'))
    if len(data) != args.warmup+args.frames:
        raise RuntimeError(f'Incomplete data bake: {len(data)} frames')
    print('COMPLETE',len(data),settings,flush=True)


if __name__=='__main__':
    main()
