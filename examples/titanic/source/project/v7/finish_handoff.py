"""Extend the locked camera take using only native 960 Hz necklace transforms."""
import argparse
import sys
from pathlib import Path

import bpy
from mathutils import Quaternion
import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--cache',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--count',type=int,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    scene=bpy.context.scene;old=scene.frame_end
    assert scene.frame_start==1 and old==84
    cache=np.load(a.cache);items=[bpy.data.objects[str(n)] for n in cache['names']]
    if a.count>len(cache['xyz_m']):raise ValueError('Missing physical states')
    scene.frame_end=a.count
    for f in range(old,a.count):
        scene.frame_set(f+1)
        for ob,center,q in zip(items,cache['xyz_m'][f],cache['quat_xyzw'][f]):
            ob.location=center;ob.rotation_mode='QUATERNION'
            ob.rotation_quaternion=Quaternion((q[3],q[0],q[1],q[2]))
            ob.keyframe_insert('location',frame=f+1);ob.keyframe_insert('rotation_quaternion',frame=f+1)
    scene['physical_frames']=a.count
    scene['first_approved_frames']=old
    scene['physical_cache']='handoff.npz'
    scene.frame_set(1)
    bpy.context.preferences.filepaths.save_version=0
    a.out.parent.mkdir(parents=True,exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(a.out.resolve()),compress=True)


if __name__=='__main__':
    main()
