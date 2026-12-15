"""Sample ship-local smoke on isotropic, axis-aligned cells for RTX IndeX."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
import openvdb as vdb

HERE = Path(__file__).resolve().parent


def centroid(a):
    mass = a.sum(dtype=np.float64)
    if mass <= 0:
        raise ValueError("Empty smoke field")
    return np.array([np.arange(n) @ a.sum(axis=tuple(j for j in range(3) if j != i),
                                         dtype=np.float64) / mass for i, n in enumerate(a.shape)])


def convert(source, target):
    g = vdb.read(str(source), "density")
    lo, hi = np.asarray(g.evalActiveVoxelBoundingBox(), dtype=int)
    origin = np.array(g.transform.indexToWorld((0, 0, 0)))
    axes = np.array([g.transform.indexToWorld(tuple(i)) for i in np.eye(3)]) - origin
    center = (hi + lo) * .5
    spacing = abs(np.linalg.det(axes)) ** (1./3.)
    offset = (center @ axes + origin) - spacing * center
    corners = np.array(list(product(*zip(lo-1, hi+1))))
    output_corners = ((corners @ axes + origin) - offset) / spacing
    first = np.floor(output_corners.min(axis=0)).astype(int)
    last = np.ceil(output_corners.max(axis=0)).astype(int)
    a = np.zeros(hi-lo+1, 'f')
    g.copyToArray(a, ijk=tuple(map(int,lo)))
    padded = np.pad(a,1)
    shape = tuple(last-first+1)
    pts = np.moveaxis(np.indices(shape), 0,-1).reshape(-1,3) + first
    indices = (pts * spacing + offset - origin) @ np.linalg.inv(axes) - lo + 1
    lower = np.floor(indices).astype(int)
    fraction = indices-lower
    data = np.zeros(len(indices),'f')
    for corner in product([0,1], repeat=3):
        weight = np.where(corner, fraction, 1.-fraction).prod(axis=1)
        neighbors = np.clip(lower + corner, 0, np.array(padded.shape)-1)
        data += weight*padded[tuple(neighbors.T)]
    b = data.reshape(shape)
    xf = np.eye(4)
    xf[:3,:3] *= spacing
    xf[3,:3] = offset
    result = vdb.FloatGrid()
    result.name, result.gridClass = "density", vdb.GridClass.FOG_VOLUME
    result.transform = vdb.createLinearTransform(xf.tolist())
    result.copyFromArray(b,ijk=tuple(map(int,first)))
    result.saveFloatAsHalf = False
    result['native_input_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    temp = target.with_suffix('.part.vdb')
    vdb.write(str(temp),grids=[result])
    temp.replace(target)
    delta = ((centroid(b)+first)*spacing + offset) - ((centroid(a)+lo) @ axes + origin)
    mass_error = abs(b.sum(dtype=np.float64)*spacing**3/(a.sum(dtype=np.float64)*abs(np.linalg.det(axes))) - 1.)
    return float(mass_error), float(np.linalg.norm(delta))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--first',type=int,default=1)
    p.add_argument('--last',type=int,default=96)
    p.add_argument('--out',type=Path,default=HERE/'rtx-density')
    args=p.parse_args(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    if not 1 <= args.first <= args.last <= 96:
        p.error('Use frames in 1..96')
    args.out.mkdir(exist_ok=True,parents=True)
    errors=[]
    for frame in range(args.first,args.last+1):
        name=f'Exhaust_{frame:04d}.vdb'
        errors.append(convert(HERE/'frames'/name,args.out/name))
    mass_error,shift=np.max(errors,axis=0)
    if mass_error > .001 or shift > .01:
        raise ValueError(f'Excessive display conversion error: {mass_error}, {shift} m')
    report=dict(frames=[args.first,args.last],sampling='Trilinear interpolation, ship-local metres, equal-volume isotropic cells',
                max_relative_integrated_density_difference=float(mass_error),max_centroid_displacement_m=float(shift))
    (args.out/'sampling.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report),flush=True)
