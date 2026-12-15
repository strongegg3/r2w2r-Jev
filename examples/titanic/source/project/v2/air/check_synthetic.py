"""Regression controls with a known air neck that refills and a motionless water tank."""
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import ConvexHull
from reconstruct import reconstruct


def run(root,quiet):
    d=.002;x=np.arange(-.038,.039,d);y=x;z=np.arange(-.076,.028,d)
    Z,Y,X=np.meshgrid(z,y,x,indexing='ij')
    time=np.arange(10)/120
    den=dict(x_m=x,y_m=y,z_m=z,time_s=time)
    flow=dict(x_m=x,y_m=y,z_m=z,time_s=time)
    centers=[]
    for i in range(len(time)):
        liquid=Z<0
        if not quiet and 1<=i<=6:
            radius=[0,.008,.012,.013,.009,.005,.003][i]
            cavity=(X*X+Y*Y<radius**2)&(Z>-.026)
            liquid&=~cavity
        if not quiet and i in (6,7):
            pocket=((X-.002)**2+(Y-.002)**2+(Z+.022)**2)<.005**2
            liquid&=~pocket
        den[f'density_counts_{i:04d}']=liquid.astype('B')*4
        v=np.zeros(liquid.shape+(3,),dtype=np.int16)
        v[:,:,:,2]= -450 if not quiet else 0
        flow[f'velocity_mm_s_{i:04d}']=v
        centers.append([[.014,0.,-.017 if not quiet else .020]])
    raw=root/('empty' if quiet else 'wet');raw.mkdir()
    np.savez_compressed(raw/'counts.npz',**den);np.savez_compressed(raw/'flow.npz',**flow)
    corners=np.array(np.meshgrid(*[[-.002,.002]]*3)).reshape(3,-1).T
    hull=ConvexHull(corners)
    np.savez(raw/'geometry.npz',template_per_body=[0],tri_0=corners[hull.simplices])
    np.savez(raw/'motion.npz',time_s=time,xyz_m=centers,quat_xyzw=np.tile([0,0,0,1],(len(time),1,1)),floor_z_m=-.09,water_z_m=0.)
    args=SimpleNamespace(density=raw/'counts.npz',geometry=raw/'geometry.npz',motion=raw/'motion.npz',
                         flow=raw/'flow.npz',out=raw/'output',control=quiet,no_mesh=False,sigma_m=.0018,
                         capture_fraction=.045,solid_margin_m=.002,min_voxels=10,cavity_depth_m=.0045)
    report=reconstruct(args)
    v=report['secondary']
    assert v['births']==0 if quiet else v['births']>0
    assert v['secondary_gas_born_ml']<=v['eligible_gas_budget_ml']+1e-10
    assert abs(v['secondary_gas_born_ml']-v['secondary_gas_vented_or_rejoined_ml']-v['secondary_gas_lost_to_bounds_ml']-v['final_active_ml'])<1e-9
    f=np.load(raw/'output/surface/frame_0005.npz');tri=f['tri']
    edges=np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]]));edges.sort(axis=1)
    _,counts=np.unique(edges,axis=0,return_counts=True)
    assert np.all(counts==2),'Mesh has broken edges'
    assert set(f['material_group'])=={0,1}
    return dict(births=v['births'], peak_cavity_ml=max(r['open_cavity_ml'] for r in report['series']),
                closed_air_components=max(r['closed_air_components'] for r in report['series']))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as td:
        print(json.dumps({'wet':run(Path(td),False),'quiet':run(Path(td),True)},indent=2))
