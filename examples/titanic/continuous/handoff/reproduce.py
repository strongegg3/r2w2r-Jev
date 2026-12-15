"""Rebuild the corrected handoff and photograph its continuation into the release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory


HERE = Path(__file__).resolve().parent
REVISION = '576cbd561ad1853ee90b9a4c331d3029ee499687'
ASSEMBLY = 'real2sim/assets/robots/assemblies/vega_1p_sharpa'
RUN_PYTHON = ("import runpy, sys; sys.argv = sys.argv[sys.argv.index('--') + 1:]; "
              "runpy.run_path(sys.argv[0], run_name='__main__')")


def pinned_assembly(directory):
    """Read the pinned USD assembly and attribution from the project's Git object database."""
    entries = subprocess.check_output(
        ['git', '-C', str(HERE), 'ls-tree', '-rz', '--full-tree', '--name-only', REVISION, ASSEMBLY]
    ).decode('utf8').split('\0')
    for name in filter(None, entries):
        dest = directory / Path(name).relative_to(ASSEMBLY)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('wb') as target:
            subprocess.run(['git', '-C', str(HERE), 'show', f'{REVISION}:{name}'],
                           stdout=target, check=True)
    entry = directory / 'vega_1p_sharpa.usd'
    if not entry.is_file():
        raise ValueError(f'Provide the {REVISION} assembly with --assembly')
    return entry


def frames(option, length, full):
    if option is None:
        values = range(length) if full else [52]
    else:
        values = list(map(int, option.split(',')))
        if not values or len(values) != len(set(values)) or any(n < 0 or n >= length for n in values):
            raise ValueError(f'Choose unique local frame numbers between 0 and {length - 1}')
    return ','.join(map(str, values))


def run(a):
    blender = shutil.which(a.blender)
    if blender is None:
        raise ValueError('Install Blender 4.5 LTS or supply its executable with --blender')
    project, assets, output = a.project.resolve(), a.assets.resolve()/'v30/handoff', a.output.resolve()
    actors = assets / 'Handoff_Actors.blend'
    patch = assets / 'air_grasp.npz'
    negative = project / 'asset/Heart_of_the_Ocean.blend'
    for file in (actors, patch, negative, project/'v9/air/camera.json'):
        if not file.is_file():
            raise FileNotFoundError(file)
    checksums = json.loads((HERE/'inputs.json').read_text())['assets']
    for relative, expected in checksums.items():
        entry = a.assets/relative
        digest = hashlib.sha256()
        with entry.open('rb') as data:
            for block in iter(lambda: data.read(1 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise ValueError(f'{entry.name} differs from inputs.json')
    output.mkdir(parents=True, exist_ok=True)
    for name in ('Handoff.blend', 'handoff', 'air'):
        if (output/name).exists():
            raise ValueError(f'{output/name} already exists; use another output directory')
    full = a.quality == 'production'
    size = ('1080', '1350') if full else ('216', '270')
    device = a.device or ('optix' if full else 'cpu')
    hand_frames = frames(a.handoff_frames, 96, full)
    air_frames = frames(a.air_frames, 73, full)
    runtime = [blender, '-b', '-t', str(a.threads), '--python-exit-code', '1']
    with TemporaryDirectory(dir=output) as temp:
        scratch = Path(temp)
        visual = a.visual.resolve() if a.visual else scratch/'sharpa_visual.usdc'
        if not a.visual:
            assembly = a.assembly.resolve() if a.assembly else pinned_assembly(scratch/'assembly')
            subprocess.run([*runtime, '--python-expr', RUN_PYTHON, '--',
                            project/'v6/asset/prepare_visual.py', '--asset', assembly, '--out', visual], check=True)
        if not visual.is_file():
            raise FileNotFoundError(visual)
        handoff = output/'Handoff.blend'
        subprocess.run([*runtime, actors, '-P', HERE/'stage.py', '--', 'restore', handoff,
                        '--visual', visual], check=True)
        subprocess.run([*runtime, handoff, '-P', HERE/'render_handoff.py', '--', '--out', output/'handoff',
                        '--frames', hand_frames, '--samples', '40' if full else '2',
                        '--size', *size, '--device', device], check=True)
        subprocess.run([*runtime, negative, '-P', HERE/'render_air.py', '--', '--project', project,
                        '--correction', patch, '--visual', visual, '--out', output/'air',
                        '--frames', air_frames, '--samples', '42' if full else '2',
                        '--size', *size, '--device', device], check=True)
    for take, selected in (('handoff', hand_frames), ('air', air_frames)):
        for n in selected.split(','):
            frame_path = output / take / f'frame_{int(n):04d}.png'
            if not frame_path.is_file() or not frame_path.stat().st_size:
                raise RuntimeError(f'Missing rendered frame: {frame_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('project', 'assets', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--assembly', type=Path, help='Local pinned vega_1p_sharpa.usd')
    source.add_argument('--visual', type=Path, help='Local sharpa_visual.usdc from the public converter')
    parser.add_argument('--blender', default='blender')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--quality', choices=('preview', 'production'), default='preview')
    parser.add_argument('--device', choices=('cpu', 'optix'))
    parser.add_argument('--handoff-frames', help='Comma-separated local indices, 0–95')
    parser.add_argument('--air-frames', help='Comma-separated local indices, 0–72')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    run(args)
