"""Test the causal effect of closing the middle stack with paired Mantaflow bakes."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from export_frames import ROOT, index_to_ship, read_density


def sample(work, settings, f, xyz, q):
    g, first, density = read_density(work,settings['warmup']+f)
    m = index_to_ship(settings,g,xyz,q)
    # Sample the same physical cylindrical near-outlet volume in both runs.
    ijk = np.moveaxis(np.indices(density.shape),0,-1) + first
    pts = ijk @ m[:3,:3] + m[3,:3]
    cell_volume = abs(np.linalg.det(m[:3,:3]))
    result=[]
    for source in [*settings['outlets_ship_m'],[53.85,0,39.7]]:
        dx,dy,dz=np.moveaxis(pts-source,-1,0)
        near=(dx/3.4)**2+(dy/2.6)**2<1
        near &= (dz>0.) & (dz<4.)
        result.append(float(density[near].sum()*cell_volume))
    return result


def main(a):
    left,right=(json.loads((w/'settings.json').read_text()) for w in [a.baseline,a.control])
    if left['no_middle'] or not right['no_middle']:
        raise ValueError('Expected a three-source baseline and a middle-closed control')
    if any(left[k]!=right[k] for k in left if k!='no_middle'):
        raise ValueError('Control and baseline simulation settings differ')
    data=[[],[]]
    with np.load(ROOT/'scenes/Ship/ship-motion.npz') as motion:
        for f in range(1,left['frames']+1):
            for results, work in zip(data,(a.baseline,a.control)):
                results.append(sample(work,left,f,motion['xyz_m'][f-1],motion['quat_xyzw'][f-1]))
    average=np.asarray(data).mean(axis=1)
    change=1.-average[1,:3]/average[0,:3]
    if not (change[1]>.90 and abs(change[0])<.10 and abs(change[2])<.10):
        raise ValueError('Unexpected control response: '+str(change))
    r=dict(description='For each funnel integrate dimensionless smoke density over the elliptical column from the lip to 4 m above, then average the final sampled frames. Fourth stack is a reference without inflow.',
           frames_averaged=left['frames'],warmup=left['warmup'],resolution_max=left['resolution'],
           all_open_density_integral_m3=average[0].tolist(),middle_closed_density_integral_m3=average[1].tolist(),
           fractional_reduction_at_working_outlets=change.tolist())
    print(json.dumps(r,indent=2))
    if a.report:
        a.report.parent.mkdir(parents=True,exist_ok=True)
        a.report.write_text(json.dumps(r,indent=2)+'\n',encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--control',type=Path,required=True)
    p.add_argument('--report',type=Path)
    main(p.parse_args(sys.argv[sys.argv.index('--')+1:]))
