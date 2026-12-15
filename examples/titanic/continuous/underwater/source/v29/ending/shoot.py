"""Photograph the newly simulated necklace using the reference cut's optical bench."""
import argparse
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Matrix

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v3/photo'))
import film


def run(a):
    poses=np.load(a.plan/'studio.npz')
    ref=np.load(ROOT/'v3/physics/sealed-center-wet/motion.npz')
    scene=bpy.context.scene
    mats,_=film.optical_stage(scene,ref,False,a.samples,a.cpu,a.width,a.height)
    bpy.data.objects['Fixed diffused backlight'].visible_camera=False
    bpy.data.objects['Fixed diffused backlight'].visible_shadow=False
    scene.cycles.use_animated_seed=False
    scene.cycles.seed=417
    scene.cycles.adaptive_min_samples=min(18,a.samples)
    scene.cycles.adaptive_threshold=.015
    # The original tank optics are the distant, resting boundary of the
    # camera rig. The close-up subjects use only the candidate rigid trajectory.
    mesh=np.load(ROOT/'v3/air/sealed-center-final-output/surface/frame_0602.npz')
    v,t=mesh['xyz_m'],mesh['tri']
    g=film.matched_corner_interfaces(v,t,mesh['material_group'],ref)
    v,g=film.base.optical_boundaries(v,t,g)
    vessel=film.base.water_object('Resting outer water boundary for macro optics')
    film.base.replace_mesh(vessel,v,t,mats,g)
    objects=[bpy.data.objects[str(n)] for n in poses['names']]
    a.out.mkdir(parents=True,exist_ok=True)
    for token in a.frames.split(','):
        first,sep,last=token.partition(':')
        for frame in range(int(first),int(last if sep else first)+1):
            j=int(np.searchsorted(poses['frames'],frame))
            if poses['frames'][j]!=frame:raise ValueError(frame)
            dest=a.out/f'frame_{frame:04d}.png'
            if dest.exists():continue
            film.base.position_jewellery(objects,poses['xyz_m'][j],poses['quat_xyzw'][j])
            target=poses['aim'][j]
            az,el,roll=np.deg2rad(poses['angles'][j])
            back=np.array([np.sin(az)*np.cos(el),-np.cos(az)*np.cos(el),np.sin(el)])
            cam=scene.camera;cam.data.type='ORTHO';cam.data.sensor_fit='HORIZONTAL'
            cam.data.ortho_scale=poses['width'][j];cam.data.clip_start=.001;cam.data.clip_end=4
            right=np.array([np.cos(az),np.sin(az),0.]);up=np.cross(back,right)
            rot=np.stack([right*np.cos(roll)+up*np.sin(roll),
                          up*np.cos(roll)-right*np.sin(roll),back],axis=1)
            transform=np.eye(4);transform[:3,:3]=rot;transform[:3,3]=target+back*(.58/np.cos(el))
            cam.matrix_world=Matrix(transform.tolist())
            bpy.context.view_layer.update()
            path=dest.with_suffix('.partial.png');scene.render.filepath=str(path.resolve())
            bpy.ops.render.render(write_still=True);path.replace(dest)
            print('NEGATIVE',frame,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--frames',required=True);p.add_argument('--width',type=int,default=1080)
    p.add_argument('--height',type=int,default=1350);p.add_argument('--samples',type=int,default=76)
    p.add_argument("--cpu",action="store_true")
    run(p.parse_args(sys.argv[sys.argv.index('--')+1:]))
