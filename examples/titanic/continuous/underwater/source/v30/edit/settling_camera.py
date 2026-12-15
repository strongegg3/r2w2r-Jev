"""Rephotograph the same 85-body solve with an open frame on the settling loop."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v29/ending'))
from plan import lens_basis


def plan(original, output):
    motion_file=ROOT/'v29/bed-physics/bank-a/motion.npz'
    motion=np.load(motion_file)
    ref=np.load(ROOT/'v3/physics/sealed-center-wet/motion.npz')
    stage=dict(np.load(original/'studio.npz'))
    frames=stage['frames']
    old=np.load(ROOT/'v11/water/take.npz')['tick480']/480.
    first,last=547,650
    sel=(frames>=first)&(frames<=last)
    sf=frames[sel]
    original_time=lambda n: old[n-frames[0]]
    knots=[first,554,562,575,589,601,611,619,627,634,last]
    seconds=[original_time(first),1.468,1.511,1.591,1.679,1.761,1.843,1.920,2.003,2.084,original_time(last)]
    slopes=PchipInterpolator(knots,seconds).derivative()(knots)
    slopes[0]=original_time(first)-original_time(first-1)
    slopes[-1]=original_time(last+1)-original_time(last)
    times=CubicHermiteSpline(knots,seconds,slopes)(sf)
    assert np.all(np.diff(times)>0) and np.max(np.diff(times)[times[:-1]<1.84]*24)<.24
    index=np.searchsorted(motion['time_s'],times,side='right')-1
    fraction=((times-motion['time_s'][index])/(motion['time_s'][index+1]-motion['time_s'][index]))[:,None,None]
    p=motion['xyz_m'];q=motion['quat_xyzw'];p=(1-fraction)*p[index]+fraction*p[index+1]
    qa,qb=q[index],q[index+1]
    q=(1-fraction)*qa+fraction*qb*np.sign((qa*qb).sum(-1,keepdims=True));q/=np.linalg.norm(q,axis=-1,keepdims=True)
    camera=json.loads((original/'camera.json').read_text())
    orient=Rotation.from_euler('z',-camera['azimuth_deg'],degrees=True)
    offset=ref['xyz_m'][-1,0]-orient.apply(motion['xyz_m'][-1,0])
    offset[2]=float(ref['floor_z_m'])-float(motion['floor_z_m'])
    pos=orient.apply(p.reshape(-1,3)).reshape(len(sf),85,3)+offset
    quat=(orient*Rotation.from_quat(q.reshape(-1,4))).as_quat().reshape(len(sf),85,4)
    basis=np.stack([lens_basis(*angles) for angles in stage['angles'][sel]])
    # The existing eye trace is measured from the physical gem origin. Keep it
    # across the wide-to-macro cut and throughout the move towards the end card.
    axes=basis[:,:,:2]
    relative=np.einsum('ij,ijk->ik',stage['xyz_m'][sel,0]-stage['aim'][sel],axes)
    uv=relative*np.array([1080,-1080])/stage['width'][sel,None]+[540,675]
    geometry=np.load(ROOT/'v2/physics/material_geometry.npz')
    templates=geometry['template_per_body'];corners=[]
    for k in np.unique(templates):
        tri=geometry[f'tri_{k}'].reshape(-1,3)
        c=np.array(np.meshgrid(*zip(tri.min(0),tri.max(0)))).reshape(3,-1).T
        corners.append(c)
    corners=np.array(corners)[templates]
    rotation=Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape(len(sf),85,3,3)
    verts=np.einsum('fbji,bvi->fbvj',rotation,corners)+pos[:,:,None,:]
    local=np.einsum('fvj,fjk->fvk',(verts-pos[:,0,None,None,:]).reshape(len(sf),-1,3),axes)*[1080,-1080]
    margin=55
    required=np.maximum((-local.min(1)/(uv-margin)).max(1),
                        (local.max(1)/(np.array([1080,1350])-margin-uv)).max(1))
    # Allow the falling loop to enter the tighter shot progressively, without
    # cropping off its crest or letting a small link bounce pump the lens.
    envelope=np.maximum.accumulate(required[::-1])[::-1]
    padded=gaussian_filter1d(maximum_filter1d(envelope,11,mode='nearest'),2,mode='nearest')
    width=np.maximum(stage['width'][sel],np.maximum(padded,required))
    aim=pos[:,0]-np.einsum('fi,fji->fj',(uv-[540,675])*[1,-1]*width[:,None]/1080,axes)
    box=local/width[:,None,None]+uv[:,None,:]
    margin_measured=np.minimum(box.min(1),[1080,1350]-box.max(1)).min(1)
    assert margin_measured.min()>=margin-.01
    assert np.max(abs(stage['aim'][sel][-1]-aim[-1]))<1e-6 and abs(stage['width'][sel][-1]-width[-1])<1e-6
    stage['xyz_m'][sel]=pos;stage['quat_xyzw'][sel]=quat
    stage['width'][sel]=width;stage['aim'][sel]=aim
    output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(output/'studio.npz',**stage)
    report=dict(physics_sha256=hashlib.sha256(motion_file.read_bytes()).hexdigest(),fps=24,
                rephotographed_frames=[first,last-1], min_CAD_margin_px=float(margin_measured.min()),
                initial_width_m=float(width[0]), original_initial_width_m=float(np.load(original/'studio.npz')['width'][np.flatnonzero(sel)[0]]),
                old_and_new_time_s=np.stack([sf,old[sel],times],axis=1).tolist())
    (output/'retime.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print(first,last,report['min_CAD_margin_px'],width[0],width[-1],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('original',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();plan(args.original,args.output)
