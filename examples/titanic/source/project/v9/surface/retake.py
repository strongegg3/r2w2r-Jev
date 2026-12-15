"""Blend the sampling window into the ocean outside the recorded impact and droplet."""
from pathlib import Path
import argparse
import json
import sys

import numpy as np

WATER = Path(__file__).resolve().parents[1] / 'water'
sys.path.insert(0, str(WATER))
import shoot_take

original_surface = shoot_take.expanded_surface
tracking = json.loads((WATER / 'flight/trajectories.json').read_text())
center = np.asarray(tracking['search_center_xy_m'])
drop_samples = {s['tick']: s for s in tracking['tracks'][0]['samples'] if s.get('equivalent_radius_m')}


def smootherstep(value):
    value = np.clip(value, 0, 1)
    return value**3 * (value * (value * 6 - 15) + 10)


def optical_surface(mesh, level, clock, wet_tick):
    # Retain the central signed-field surface, including overturns and multiple
    # z values at the same xy. Register just the calm exterior to the far swell.
    source = mesh['xyz_m']
    xy = source[:, :2]
    radius = np.linalg.norm((xy - center) / [.090, .097], axis=1)
    weight = smootherstep((radius - .61) / .37)
    # Once the camera clears the waterline, converge to the measured underwater
    # surface before continuing the existing shot at production frame 425.
    weight *= 1 - smootherstep((wet_tick - 149) / 25)
    sample = drop_samples.get(wet_tick)
    if sample is not None:
        distance = np.linalg.norm(source - sample['xyz_m'], axis=1)
        weight *= smootherstep((distance / sample['equivalent_radius_m'] - 2.0) / 1.2)
    ocean = shoot_take.ocean_height(xy[:, 0], xy[:, 1], clock, level)
    new_xyz = source.copy()
    new_xyz[:, 2] += weight * (ocean - source[:, 2])
    return original_surface({**mesh, 'xyz_m': new_xyz}, level, clock, wet_tick)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--frames', required=True)
    parser.add_argument('--width', type=int, default=1080)
    parser.add_argument('--height', type=int, default=1350)
    parser.add_argument('--samples', type=int, default=48)
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--optics-test', default='final')
    shoot_take.expanded_surface = optical_surface
    shoot_take.main(parser.parse_args(sys.argv[sys.argv.index('--') + 1:]))
