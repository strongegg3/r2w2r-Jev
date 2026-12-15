"""Launch one V5 native necklace release, preserving the verified V3 deep-water model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
NATIVE=HERE.parents[1]/'v3/physics'
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('preset')
parser.add_argument('--name')
parser.add_argument('--seconds',type=float,default=.65)
parser.add_argument('--hold',type=float,default=0.)
parser.add_argument('--capture-seconds',type=float,default=.65)
parser.add_argument('--quiet-track',type=Path)
args=parser.parse_args()
config=json.loads((HERE/'trials.json').read_text())[args.preset]
velocity=np.array(config['release_velocity_world_m_s'],dtype='f4') if not args.quiet_track else np.zeros(3,'f4')
dst=HERE/(args.name or args.preset)
dst.mkdir(exist_ok=True)
raw=dst/'particles';raw.mkdir(exist_ok=True)
src=NATIVE/'sealed-center-wet/centered_native.py'
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

if sha(src)!='ada5f4fc33af7a767e3cf35ca549cd771d224d002017318212f1249c7f77d998':
    raise ValueError('Native source changed')
code=src.read_text()
def replace(before,after,expected=1):
    global code
    if code.count(before)!=expected:raise ValueError(('Unexpected source match',before))
    code=code.replace(before,after)

replace('actor.CreateVelocityAttr(Gf.Vec3f(0))','actor.CreateVelocityAttr(Gf.Vec3f(*map(float, prescribed_velocity)))',2)
replace('live_rack_zero_speed_release=args.live_rack_release','live_rack_zero_speed_release=bool(args.live_rack_release and not np.any(prescribed_velocity))')
replace('solver_release_velocity_m_s=[0.,0.,0.]','solver_release_velocity_m_s=prescribed_velocity.tolist()')
replace('    sample(0.)','    initialize_release(coupling,names)\n    sample(0.)\n    capture_native(0,dt,particle_xyz,fluid,coupling,names)')
replace('        world.step(render=False)\n        if step%stride==0:',
        '        world.step(render=False)\n        capture_native(step,dt,particle_xyz,fluid,coupling,names)\n        if step%stride==0:')
replace('    for file in (density_export','    finish_capture(names)\n    for file in (density_export')
# The full-depth grid uses an 85 mm air margin in the previous conservation checks.
# Preserve counts of energetic ejecta in the archive through the actual top of the tank.
replace('near_lo=(-hx,max(-hy,-.245),-.180);near_hi=(hx,min(hy,.092),.065)',
        'near_lo=(-hx,-hy,-.180);near_hi=(hx,hy,.125)')
replace('deep_lo=(-hx,-hy,floor);deep_hi=(hx,hy,.065)','deep_lo=(-hx,-hy,floor);deep_hi=(hx,hy,.245)')
replace('if args.grid and step in (240,480,720,960,1440,1920,2880,3840,4800,5760):',
        'if args.grid and step in (48,96,144,192,240,312,480,720,960,1440,1920,2880,3840,4800,5760):')

os.chdir(NATIVE);sys.path.insert(0,str(NATIVE))
os.environ.update(WATER_HX='.145',WATER_HY='.260',WATER_CX='0',WATER_CY='0',WATER_TANK='planes',WATER_BED_MODE='lift')
config_path=dst/'release.json';config_path.write_text(json.dumps(config,indent=2))
sys.argv=[str(src),'--release-config',str(config_path),'--rest','../../sim/rest.json','--asset','../../asset/necklace.usdc',
    '--spacing','.0036','--solid-envelope','--support-clearance','.00043','--separate-fork','--local-support','--live-rack-release',
    '--bed-material','--grid','--pitch-deg',str(config['pitch_deg']),'--preload-water','sealed-condition/hydrostatic-state.npz',
    '--calibration','sealed-calibration.json','--settle','.8','--seconds',str(args.seconds),'--hold-duration',str(args.hold),'--out',str(dst)]
if args.quiet_track:sys.argv+=['--empty-control','--quiet-track',str(args.quiet_track.resolve())]
(dst/'v5_native_source.py').write_text(code)
inputs=[src,HERE/'trial.py',HERE/'trials.json',NATIVE/'sealed_coupling.py',NATIVE/'sealed_boundary.py',NATIVE/'sealed-calibration.json',
        NATIVE/'sealed-condition/hydrostatic-state.npz',NATIVE.parent/'review/hydro_reference.py',NATIVE.parent/'review/local_water.py',dst/'v5_native_source.py']
(dst/'source.sha256').write_text(''.join(sha(p)+'  '+os.path.relpath(p,dst)+'\n' for p in inputs))
poses=[];ticks=[]
seconds=args.capture_seconds

def initialize_release(coupling,names):
    configured=coupling.body.get_velocities().copy()
    if not args.quiet_track:
        configured[:,:3]=velocity;configured[:,3:]=0.
        coupling.body.set_velocities(configured,coupling.indices)
    measured=coupling.body.get_velocities()[coupling.inverse[0]]
    if not args.quiet_track and np.max(np.abs(measured[:,:3]-velocity))>2e-5:raise RuntimeError('Release velocity was not applied to every dynamic body')
    record=dict(config=config,initial_velocity_range_xyz_m_s=[measured[:,:3].min(0).tolist(),measured[:,:3].max(0).tolist()],
                max_angular_speed_rad_s=float(np.linalg.norm(measured[:,3:],axis=1).max()),bodies=len(names),paths='stable native USD particle indices',
                clock_hz=480,full_air_capture='all tank XY, all heights above -0.033 m',local_wet_roi_half_xy_m=[.114,.125],local_wet_roi_bottom_m=-.148,
                static_control=bool(args.quiet_track),command=sys.argv)
    (dst/'release-verified.json').write_text(json.dumps(record,indent=2))
    print('V5 VERIFIED RELEASE',record['initial_velocity_range_xyz_m_s'],flush=True)

def capture_native(step,dt,get_positions,fluid,coupling,names):
    if step*dt>seconds+1e-8:return
    p=get_positions()
    origin=config['release_origin_world_m']
    inside=((p[:,2]>=-.033)|((p[:,2]>=-.148)&(abs(p[:,0]-origin[0])<.114)&(abs(p[:,1]-origin[1])<.125)))
    velocity_native=np.asarray(fluid.particles.GetVelocitiesAttr().Get(),dtype='f4').reshape(-1,3)
    temp=raw/f'.tick_{step:04d}.npz';target=raw/f'tick_{step:04d}.npz'
    np.savez(temp,time_s=step*dt,id=np.flatnonzero(inside).astype('i4'),xyz_m=p[inside],velocity_m_s=velocity_native[inside]);temp.replace(target)
    pose=coupling.body.get_transforms()[coupling.inverse[0]].astype('f4')
    poses.append(pose);ticks.append(step)
    if step%24==0:finish_capture(names)

def finish_capture(names):
    if not poses:return
    pose=np.array(poses);file=dst/'submotion-tmp.npz'
    np.savez_compressed(file,names=np.asarray(names),tick=np.asarray(ticks),time_s=np.asarray(ticks)/480.,xyz_m=pose[:,:,:3],quat_xyzw=pose[:,:,3:])
    file.replace(dst/'submotion.npz')

exec(compile(code,str(src),'exec'),dict(__name__='__main__',__file__=str(NATIVE/'centered_native.py'),prescribed_velocity=velocity,
     initialize_release=initialize_release,capture_native=capture_native,finish_capture=finish_capture))
