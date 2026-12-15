"""Recover the measured film-exposure surface patches used by the Cycles scene."""
import argparse
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom


def unpack(source, plan_path, destination):
    stage = Usd.Stage.Open(str(source.resolve()))
    water = UsdGeom.Mesh.Get(stage, '/Review/NativeOptics/Water')
    if not water:
        raise ValueError(f'No near-field water mesh in {source}')
    positions = water.GetPointsAttr()
    indices = water.GetFaceVertexIndicesAttr()
    frame_to_tick = {r['frame']: min(312, round(r['tick480']))
                     for r in json.loads(plan_path.read_text())['records']}
    destination.mkdir(parents=True, exist_ok=True)
    ticks = set()
    for time in positions.GetTimeSamples():
        tick = frame_to_tick.get(int(time))
        if tick is None or tick in ticks:
            continue
        xyz = np.asarray(positions.Get(time), dtype=np.float32)
        tri = np.asarray(indices.Get(time), dtype=np.int32).reshape(-1, 3)
        if not np.all(np.asarray(water.GetFaceVertexCountsAttr().Get(time)) == 3):
            raise ValueError(f'Non-triangular water mesh at frame {time}')
        np.savez_compressed(destination/f'frame_{tick:04d}.npz', xyz_m=xyz, tri=tri,
                            material_group=np.zeros(len(tri), dtype=np.uint8))
        ticks.add(tick)
    missing = set(frame_to_tick.values()) - ticks
    if missing:
        raise ValueError(f'The supplied stage omitted the following exposure ticks: {sorted(missing)}')
    print(f'Recovered {len(ticks)} native near-field exposure ticks in {destination}')


if __name__ == '__main__':
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, default=here.parents[1]/'v11/water/Near_Field_Water.usdc')
    p.add_argument('--plan', type=Path, default=here/'take.json')
    p.add_argument('--out', type=Path, default=here/'field/surface480')
    opts = p.parse_args()
    unpack(opts.source, opts.plan, opts.out)
