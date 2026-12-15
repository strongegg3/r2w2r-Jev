"""Register the sediment contact solve with the locked continuous camera take."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'v9/water'))
from plan_take import project, s


def sample(source, times):
    i=np.minimum(times.astype(int),len(source['time_s'])-2)
    t=(times-i)[:,None,None]
    X=source['xyz_m']
    p=X[i]*(1-t)+X[i+1]*t
    Q=source['quat_xyzw'];q0,q1=Q[i],Q[i+1]
    q=q0*(1-t)+q1*t*np.sign((q0*q1).sum(-1,keepdims=True))
    return p,q/np.linalg.norm(q,axis=-1,keepdims=True)


def build(a):
    directory=Path(__file__).resolve().parent
    plan=json.loads((ROOT/'v9/water/take.json').read_text());rows=plan['records']
    old=np.load(ROOT/'v9/water/take.npz')
    source=np.load(a.motion)
    seed=json.loads((a.motion.parent/'model.json').read_text())['seed_frame_120']
    times=old['tick480']/4;replace=times>seed
    p,q=sample(source,times)
    p[~replace]=old['xyz_m'][~replace];q[~replace]=old['quat_xyzw'][~replace]
    geom=np.load(ROOT/'v2/physics/material_geometry.npz');templates=geom['template_per_body']
    corners=[]
    for k in np.unique(templates):
        coords=geom[f'tri_{k}'].reshape(-1,3);lo,hi=coords.min(0),coords.max(0)
        corners.append([np.where([i,j,k],hi,lo) for i in (0,1) for j in (0,1) for k in (0,1)])
    bound_points=np.array(corners)[templates]
    old_tail=np.median([np.array(r['camera_matrix_world'])[:3,3] for r in rows[-16:]],axis=0)
    final_basis=np.array(rows[-1]['camera_matrix_world'])[:3,:3]
    last=np.array(rows[-1]['camera_matrix_world'])
    old_xy=project(old['xyz_m'][-1],last,80.)
    now_xy=project(p[-1],last,80.)
    drift=(now_xy.min(0)+now_xy.max(0)-old_xy.min(0)-old_xy.max(0))/2
    old_tail+=final_basis[:,0]*(drift[0]*rows[-1]['extent_m']/1080)
    old_tail-=final_basis[:,1]*(drift[1]*rows[-1]['extent_m']/1080)
    for j,r in enumerate(rows):
        if not replace[j]:continue
        frame=r['frame'];m=np.array(r['camera_matrix_world']);lens=r['lens_mm']
        tripod=s((frame-586)/31)
        m[:3,3]=(1-tripod)*m[:3,3]+tripod*old_tail
        lens=(1-tripod)*lens+tripod*80.
        xy=project(p[j],m,lens)
        rot=Rotation.from_quat(q[j]).as_matrix()
        points=(rot@bound_points.transpose(0,2,1)).transpose(0,2,1)+p[j,:,None,:]
        bb=project(points.reshape(-1,3),m,lens)
        r.update(camera_matrix_world=m.tolist(),lens_mm=float(lens),gem_px=xy[0].tolist(),
                 bodies_xy_px=xy.tolist(),cad_bounds_px=[*bb.min(0),*bb.max(0)],eye_height=float(m[2,3]))
    a.out.parent.mkdir(exist_ok=True,parents=True)
    plan.update(motion_cache=str(a.motion.resolve().relative_to(ROOT)),contact_resume_at_120hz=seed,
                static_tripod_from_frame=617)
    a.out.write_text(json.dumps(plan,separators=(',',':')))
    np.savez_compressed(a.out.with_suffix('.npz'),xyz_m=p.astype('f4'),quat_xyzw=q.astype('f4'),tick480=old['tick480'])
    print('new',rows[int(np.argmax(replace))]['frame'],'old seam',np.max(abs(p[~replace]-old['xyz_m'][~replace])),'final margin',rows[-1]['cad_bounds_px'])


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('motion',type=Path);parser.add_argument('out',type=Path)
    build(parser.parse_args())
