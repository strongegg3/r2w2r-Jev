"""Publish the Mantaflow density field in ship-local metres, without resampling it."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import openvdb as vdb

from mathutils import Quaternion


ROOT = Path(__file__).resolve().parents[1]
MIN_DENSITY = .002


def read_density(work, native_frame):
    path = work/'cache/data'/f'fluid_data_{native_frame:04d}.vdb'
    g = vdb.read(str(path),'density')
    first,last = g.evalActiveVoxelBoundingBox()
    a = np.zeros(tuple(np.subtract(last,first)+1),'f')
    g.copyToArray(a,ijk=first)
    if not np.isfinite(a).all() or a.max() <= 0 or a.min() < 0:
        raise ValueError(f'Invalid density in {path.name}')
    return g,np.array(first),a


def index_to_ship(settings, grid, ship_xyz, quat):
    # Mantaflow stores voxel (0,0,0) at the centre of the first domain cell.
    lo = np.array(settings['domain_min_m'])
    hi = np.array(settings['domain_max_m'])
    size = (hi-lo)/np.array(grid.metadata['file_base_resolution'])
    orientation = np.array(Quaternion((quat[3],*quat[:3])).normalized().to_matrix())
    m = np.eye(4)
    m[:3,:3] = np.diag(size) @ orientation
    m[3,:3] = (lo + size/2 - ship_xyz) @ orientation
    return m


def export(work, output, begin, end):
    settings=json.loads((work/'settings.json').read_text())
    last = settings['frames'] if end is None else end
    if not (1<=begin<=last<=settings['frames']):
        raise ValueError('Frame range outside the bake')
    output.mkdir(parents=True,exist_ok=True)
    with np.load(ROOT/'scenes/Ship/ship-motion.npz') as motion:
        for f in range(begin,last+1):
            g,first,field = read_density(work,f+settings['warmup'])
            matrix = index_to_ship(settings,g,motion['xyz_m'][f-1],motion['quat_xyzw'][f-1])
            field[field<MIN_DENSITY] = 0.
            d = vdb.FloatGrid()
            d.name,d.gridClass = 'density',vdb.GridClass.FOG_VOLUME
            d.transform = vdb.createLinearTransform(matrix.tolist())
            d.copyFromArray(field,ijk=tuple(map(int,first)))
            d.saveFloatAsHalf=True
            d['native_frame'] = f+settings['warmup']
            d['source'] = 'Blender 4.5 Mantaflow gas density'
            d['coordinate_frame'] = 'RMS_Titanic local metres'
            dst = output/f'Exhaust_{f:04d}.vdb'
            temp = dst.with_suffix('.part.vdb')
            vdb.write(str(temp),grids=[d])
            temp.replace(dst)
    print(f'Exported native density, frames {begin} through {last}',flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--first',type=int,default=1)
    p.add_argument('--last',type=int)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:])
    export(a.work,a.out,a.first,a.last)
