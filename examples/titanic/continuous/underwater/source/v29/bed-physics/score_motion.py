"""Measure the released motion with its actual CAD support and guide-frame scale."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation


def measure(path, cad, seed):
    with np.load(path) as recorded:
        xyz=recorded['xyz_m']
        quat=recorded['quat_xyzw']
        times=recorded['time_s']
        floor=float(recorded['floor_z_m'])
        gap=recorded['joint_max_gap_m']
    rotation=Rotation.from_quat(quat.reshape(-1,4)).as_matrix().reshape((*xyz.shape[:2],3,3))
    cad_clear=np.empty(xyz.shape[:2])
    for k in np.unique(cad['template_per_body']):
        ids=np.flatnonzero(cad['template_per_body']==k)
        points=np.unique(cad[f'tri_{k}'].reshape(-1,3),axis=0)
        hull=points[ConvexHull(points).vertices]
        cad_clear[:,ids]=xyz[:,ids,2]+np.min(rotation[:,ids,2,:]@hull.T,axis=-1)-floor
    p=xyz[-1]
    links=p[1:]
    gem=cad['tri_0'][cad['slot_0']==2].reshape(-1,3)@rotation[-1,0].T+p[0]
    # Top-down aperture of the stone alone, excluding its halo and bail.
    planes=ConvexHull(gem[:,:2]).equations
    tests=links[:,:2]@planes[:,:2].T+planes[:,2]
    inside=np.all(tests<=0,axis=1)
    above=links[:,2]>=np.min(gem[:,2])
    model=path.parent/'model.json'
    result={
        'frames':len(times),'bodies':len(p),'end_time_s':float(times[-1]),
        'seed_xyz_bit_exact':bool(np.array_equal(xyz[:79],seed['xyz_m'][:79])),
        'seed_quat_bit_exact':bool(np.array_equal(quat[:79],seed['quat_xyzw'][:79])),
        'pendant_cad_1mm_time_s':float(times[np.flatnonzero(cad_clear[:,0]<=.001)[0]]),
        'first_link_cad_1mm_time_s':float(times[np.flatnonzero(np.min(cad_clear[:,1:],axis=1)<=.001)[0]]),
        'min_cad_floor_mm':float(cad_clear.min()*1e3),
        'links_floor_1mm_final':int(np.sum(cad_clear[-1,1:]<=.001)),
        'chain_center_diameter_mm':float(pdist(links[:,:2]).max()*1e3),
        'chain_center_to_pendant_mm':float(np.linalg.norm(links[:,:2].mean(0)-p[0,:2])*1e3),
        'chain_centers_over_gem_footprint':int(np.sum(inside & above)),
        'branch_max_joint_residual_mm':float(gap[79:].max()*1e3),
        'prefix_max_joint_residual_mm':float(gap[:79].max()*1e3),
        'max_final_quarter_sec_origin_excursion_mm':float(np.linalg.norm(xyz[-31:]-p,axis=-1).max()*1e3),
        'final_quarter_sec_peak_origin_speed_mm_s':float(np.linalg.norm(np.diff(xyz[-31:],axis=0),axis=-1).max()*120e3),
        'pendant_front_local_y_world_up':float(rotation[-1,0,2,1]),
    }
    if model.exists():
        m=json.loads(model.read_text())
        hits=m.get('first_loaded_bed_contact_per_body',[])
        result.update(first_native_pendant=next((h for h in hits if h['body']=='Pendant'),None),
                      first_native_chain=next((h for h in hits if h['body']!='Pendant'),None),
                      peak_y_boundary_current_m_s=max(max(abs(s) for s in row[1:]) for row in m['max_current_samples']))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--geometry',type=Path,required=True)
    p.add_argument('--seed',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('files',type=Path,nargs='+')
    args=p.parse_args()
    with np.load(args.geometry) as cad, np.load(args.seed) as seed:
        report={str(f.parent.name):measure(f,cad,seed) for f in args.files}
    args.out.write_text(json.dumps(report,indent=2))
    for name,row in report.items():
        print(name, *(round(row[k],3) for k in ('chain_center_diameter_mm','chain_center_to_pendant_mm','chain_centers_over_gem_footprint','min_cad_floor_mm','pendant_front_local_y_world_up')))
