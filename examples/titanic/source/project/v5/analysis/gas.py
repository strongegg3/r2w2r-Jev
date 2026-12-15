"""Replay the V4 secondary gas closure against a new native case, with its own camera clock."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'v4/air'))
from plume import Plume
import reconstruct


class EntryPlume(Plume):
    stop_tick=144
    def __init__(self,*args):
        super().__init__(*args)
        self.native_dense={}
        self.empty=self.snapshot()

    def seed_due(self,t,h,frac,frame,flow,obstacle,liquid):
        super().seed_due(t,h,frac,frame,flow,obstacle,liquid)
        tick=round(t*480)
        if 0<=tick<=self.stop_tick and abs(t*480-tick)<1e-7:
            self.native_dense[tick]=self.snapshot()

    def save(self,path,t):
        if path.name!='bubbles.npz':
            return super().save(path,t)
        # The old optical estimator only retains later true substeps. Capture the earlier
        # release here using the same end-of-integrator callback, including quiescent times.
        old=self.sub,self.sub_t
        ticks=np.arange(min(self.stop_tick,round(float(t[-1])*480))+1)
        self.sub=[self.native_dense.get(int(k),self.empty) for k in ticks];self.sub_t=ticks/480.
        for k in range(0,len(ticks),4):
            for actual,high in zip(self.frames[k//4],self.sub[k]):
                if not np.array_equal(actual,high):raise ValueError(f'Optical integration mismatch at {k}')
        try:return super().save(path,t)
        finally:self.sub,self.sub_t=old


def main():
    p=argparse.ArgumentParser();p.add_argument('case',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--quiet-reference',type=Path,help='Matching wet native trajectory defining the search area for a no-object tank.')
    p.add_argument('--stop-tick',type=int,default=144);p.add_argument('--last-frame',type=int)
    a=p.parse_args();src=a.case.resolve();out=a.out.resolve();control=bool(a.quiet_reference)
    EntryPlume.stop_tick=a.stop_tick;reconstruct.Tracker=EntryPlume
    data=reconstruct.reconstruct(SimpleNamespace(density=str(src/'density_grid.npz'),motion=str(src/'motion.npz'),
        flow=None if control else str(src/'flow_grid.npz'),coarse_density=str(src/'coarse_density_grid.npz'),
        geometry=str(ROOT/'v2/physics/material_geometry.npz'),probe_motion=str(a.quiet_reference.resolve()/'motion.npz') if control else None,
        control=control,out=str(out),no_mesh=True,mesh_frames=None,last_frame=a.last_frame,sigma_m=.0018,solid_margin_m=.002,
        capture_fraction=.045,surface_tension=.072,min_resolved_radius_m=.00018,min_voxels=10,cavity_depth_m=.0045))
    data.update(native_case=src.name,entry_substep_range_ticks=[0,min(a.stop_tick,data['frames']*4-4)],
        secondary_model='V4 continuous refill patches, local capillary fragmentation and native measured flow, recomputed on this release.')
    (out/'air_report.json').write_text(json.dumps(data,indent=2))


if __name__=='__main__':main()
