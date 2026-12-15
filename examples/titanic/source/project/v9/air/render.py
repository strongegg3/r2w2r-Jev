"""Photograph the recorded Sharpa and jewellery with the continuous air camera."""
import argparse
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(ROOT/'v6/photo'))
import bridge_robot as robot_take


def main(a):
    scene=bpy.context.scene
    camera=json.loads((HERE/'camera.json').read_text())['records']
    robot=np.load(ROOT/'v6/physics/palm-inward-hero/sharpa_robot_integrated.npz')
    air=np.load(ROOT/'v6/physics/palm-inward-hero/air-motion.npz')
    if not np.array_equal(air['tick'],robot['tick480'][:len(air['tick'])]):
        raise ValueError('Air and robot clocks differ')
    gems=[bpy.data.objects[str(n)] for n in air['names']]
    keep=set(gems)
    for ob in gems:keep.update(ob.children_recursive)
    for ob in list(scene.objects):
        if ob.animation_data:ob.animation_data_clear()
        ob.hide_render=ob not in keep
    rig=robot_take.robot_assets()
    joints=[rig[str(n)] for n in robot['link_names']]
    robot_take.film.configure(scene,a)
    scene.cycles.max_bounces=10
    scene.cycles.transmission_bounces=8
    scene.cycles.glossy_bounces=5
    scene.cycles.adaptive_threshold=.035
    update_water=robot_take.stage.water(-.018232202157)
    robot_take.stage.daylight(scene)
    transform=air['registered_from_native_world']
    root=robot['link_world_m'][0,list(robot['link_names']).index('vega_1p_base'),:3,3]
    base=(root-transform[:3,3])@transform[:3,:3]
    prev=set(scene.objects)
    robot_take.stage.deck(min(base[0]+.35,-.095),base[1]+.04,.08102661371231079)
    for ob in set(scene.objects)-prev:ob.matrix_world=Matrix(transform.tolist())@ob.matrix_world
    data=bpy.data.cameras.new('Following the pendant')
    cam=bpy.data.objects.new(data.name,data)
    scene.collection.objects.link(cam)
    scene.camera=cam
    data.sensor_fit='HORIZONTAL'
    data.sensor_width=36.
    data.clip_start=.003
    data.clip_end=1800.
    data.dof.use_dof=False
    a.out.mkdir(exist_ok=True,parents=True)
    frames=sorted(set(map(int,a.frames.split(',')))) if a.frames else range(len(camera))
    rendered=[]
    for f in frames:
        r=camera[f];tick=r['source_tick480']
        for ob,m in zip(joints,robot['link_world_m'][tick]):ob.matrix_world=Matrix(m.tolist())
        robot_take.film.position_jewellery(gems,air['xyz_m'][tick],air['quat_xyzw'][tick])
        cam.matrix_world=Matrix(r['camera_matrix_world'])
        data.lens=r['lens_mm']
        update_water(tick/480)
        bpy.context.view_layer.update()
        # An eye-to-gem intersection test on the native render geometry catches an
        # orbit that briefly enters a finger shell, the plinth or an ocean wave.
        eye=cam.matrix_world.translation
        ray=Vector(air['xyz_m'][tick,0])-eye
        graph=bpy.context.evaluated_depsgraph_get()
        direction=ray.normalized()
        start=eye.copy()
        nearest=None
        for _ in range(64):
            remaining=ray.length-(start-eye).length
            if remaining<=0:break
            result=scene.ray_cast(graph,start,direction,distance=remaining)
            if not result[0]:break
            if not result[4].hide_render:
                nearest=result[4].name
                break
            start=result[1]+direction*.00002
        rendered.append(dict(frame=f,first_visible_object=nearest))
        dest=a.out/f'frame_{f:04d}.png'
        if dest.exists():continue
        tmp=dest.with_suffix('.partial.png');scene.render.filepath=str(tmp.resolve())
        bpy.ops.render.render(write_still=True);tmp.replace(dest)
    (a.out/f'visibility-{frames[0]:03d}-{frames[-1]:03d}.json').write_text(json.dumps(rendered))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--samples',type=int,default=40)
    p.add_argument('--width',type=int,default=1080)
    p.add_argument('--height',type=int,default=1350)
    p.add_argument('--cpu',action='store_true')
    p.add_argument('--frames')
    main(p.parse_args(sys.argv[sys.argv.index('--')+1:]))
