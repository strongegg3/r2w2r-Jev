"""Render the public release solver cache with the delivered camera-time finger corrections."""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np


def correct(source, corrections, camera, target):
    pose = np.load(corrections, allow_pickle=False)
    with np.load(source, allow_pickle=False) as native:
        arrays = {k: native[k] for k in native.files}
    frames = json.loads(camera.read_text())['records']
    ticks = np.array([f['source_tick480'] for f in frames])
    if list(pose['source_ticks']) != list(ticks) or len(ticks) != 73:
        raise ValueError('Finger correction belongs to another take')
    names = list(arrays['link_names'])
    ids = np.array([names.index(n) for n in pose['link_names']])
    if len(ids) != 32 or pose['link_world_m'].shape != (73, len(ids), 4, 4):
        raise ValueError('Incomplete hand correction')
    samples = np.searchsorted(arrays['tick480'], ticks)
    if not np.array_equal(arrays['tick480'][samples], ticks):
        raise ValueError('Physical and camera clocks do not agree')
    arrays['link_world_m'][samples[:, None], ids[None, :]] = pose['link_world_m']
    np.savez_compressed(target, **arrays)


def render(args):
    # The v27.1 entry point deliberately reads its caches relative to its own
    # path. Stage its small input set so the installed 480 Hz recording stays intact.
    sources = (
        'v9/air/render.py', 'v9/air/camera.json', 'v6/photo/bridge_robot.py',
        'v6/photo/marine_stage.py', 'v2/photo/film.py',
        'v6/asset/kloofendal_48d_partly_cloudy_puresky_2k.hdr',
        'v6/physics/palm-inward-hero/air-motion.npz',
    )
    args.out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.out.parent) as temp:
        project = Path(temp)
        for path in sources:
            copy = project / path
            copy.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(args.project / path, copy)
        robot = Path('v6/physics/palm-inward-hero/sharpa_robot_integrated.npz')
        correct(args.project/robot, args.correction, project/'v9/air/camera.json', project/robot)
        os.environ['R2S2R_ROBOT_VISUAL'] = str(args.visual.resolve())
        entry = project/'v9/air/render.py'
        sys.argv = [str(entry), '--', '--out', str(args.out.resolve()), '--frames', args.frames,
                    '--samples', str(args.samples), '--width', str(args.size[0]), '--height', str(args.size[1])]
        if args.device == 'cpu':
            sys.argv.append('--cpu')
        runpy.run_path(str(entry), run_name='__main__')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'visual', 'correction', 'out'):
        p.add_argument('--' + name, required=True, type=Path)
    p.add_argument('--frames', required=True)
    p.add_argument('--samples', required=True, type=int)
    p.add_argument('--size', required=True, nargs=2, type=int)
    p.add_argument('--device', required=True, choices=('cpu', 'optix'))
    render(p.parse_args(sys.argv[sys.argv.index('--') + 1:]))
