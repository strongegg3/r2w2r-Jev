"""Summarize original density, temperature and velocity from an executed Mantaflow bake."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import openvdb as vdb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export_frames import MIN_DENSITY, read_density


def main(work, out):
    config = json.loads((work/'settings.json').read_text())
    count = config['frames'] + config['warmup']
    files = [work/'cache/data'/f'fluid_data_{n:04d}.vdb' for n in range(1,count+1)]
    if not all(p.is_file() for p in files):
        raise ValueError('Incomplete native bake')
    rows = []
    probes = sorted({1, (config['frames']+1)//2, config['frames']})
    for frame in probes:
        native_frame = frame + config['warmup']
        path = files[native_frame-1]
        den, first, a = read_density(work,native_frame)
        res = tuple(den.metadata['file_base_resolution'])
        mask = a >= MIN_DENSITY
        vel = np.empty((*a.shape,3), dtype='f')
        vdb.read(str(path),'velocity').copyToArray(vel,ijk=tuple(map(int,first)))
        temp = np.empty(a.shape,dtype='f')
        vdb.read(str(path),'temperature').copyToArray(temp,ijk=tuple(map(int,first)))
        if not (mask.any() and np.isfinite(temp).all() and np.isfinite(vel).all()):
            raise ValueError('Non-finite or empty gas solve')
        magnitude = np.linalg.norm(vel[mask],axis=1)
        rows.append(dict(frame=frame, native_frame=native_frame, native_grid=list(res),
                         kept_density_voxels=int(mask.sum()), max_density=float(a.max()),
                         mean_temperature_in_smoke_solver_units=float(temp[mask].mean()),
                         velocity_magnitude_p95_in_smoke_solver_units=float(np.quantile(magnitude,.95)),
                         native_grid_names=sorted(x.name for x in vdb.readAllGridMetadata(str(path)))))
    result = dict(engine='Blender Mantaflow GAS', solver_setup=config,
                  units='Velocity and temperature below use the Mantaflow cache values. Published density is dimensionless.',
                  native_data_files=len(files),native_data_bytes=sum(p.stat().st_size for p in files),
                  output_coverage='Production frame 1 reads the state after the warmup; every delivered frame has its own native solve state.',
                  density_export_threshold=MIN_DENSITY, sampled_native_fields=rows)
    out.write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    print(out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    a = p.parse_args(sys.argv[sys.argv.index('--')+1:])
    main(a.work,a.out)
