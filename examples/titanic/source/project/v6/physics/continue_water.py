"""Continue a recorded airborne necklace state in the production PhysX water tank."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np
from scipy.spatial.transform import Rotation


ROOT = Path(__file__).resolve().parents[2]
B_DRIVER = ROOT/'v5/physics/trial.py'
NATIVE_DIR = ROOT/'v3/physics'
NATIVE_HASH = 'ada5f4fc33af7a767e3cf35ca549cd771d224d002017318212f1249c7f77d998'
NAMES = ['Pendant'] + [f'Link_{i:03}' for i in range(84)]


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.partial.json')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def make_native_source():
    source_path = next((p for p in [NATIVE_DIR/'sealed-center-wet/centered_native.py', NATIVE_DIR/'centered_native.py'] if p.is_file()), None)
    if source_path is None or digest(source_path) != NATIVE_HASH:
        raise ValueError('Missing or changed original B-native source')
    code = source_path.read_text(encoding='utf-8-sig')
    driver = ast.parse(B_DRIVER.read_text(encoding='utf-8-sig'))
    # Apply the existing B driver's source hooks verbatim, with no app or file side effects.
    patches = [s for s in driver.body if isinstance(s,ast.FunctionDef) and s.name=='replace' or isinstance(s,ast.Expr) and isinstance(s.value,ast.Call) and isinstance(s.value.func,ast.Name) and s.value.func.id=='replace']
    if len(patches) < 6:
        raise RuntimeError('The B capture driver no longer exposes its source hooks')
    namespace = {'code':code}
    exec(compile(ast.Module(patches,type_ignores=[]),str(B_DRIVER),'exec'),namespace)
    edit = namespace['replace']
    edit('desired_q = tilt * r0','desired_q = Rotation.from_quat(entry_pose[:,3:7])')
    edit('offsets = tilt.apply(p0-p0[0])','offsets = entry_pose[:,:3].astype(float)-entry_pose[0,:3]')
    # Author velocities in the exported USD as well as in the running PhysX tensors.
    edit('actor.CreateVelocityAttr(Gf.Vec3f(*map(float, prescribed_velocity)))','actor.CreateVelocityAttr(vec3(entry_velocity[names.index(node.GetName()),:3]))',2)
    edit('actor.CreateAngularVelocityAttr(Gf.Vec3f(0))','actor.CreateAngularVelocityAttr(vec3(np.rad2deg(entry_velocity[names.index(node.GetName()),3:])))',2)
    edit('solver_release_velocity_m_s=prescribed_velocity.tolist()',"solver_release_velocity_m_s=None, per_body_launch_state='handoff-state.npz'")
    edit('global_tilt_xyz_deg=[args.pitch_deg,-11.,5.]','global_tilt_xyz_deg=None')
    edit('    run()\nexcept Exception:', '    run()\n    completed()\nexcept Exception:')
    raw = namespace['code']
    compile(raw,str(source_path),'exec')
    captures=[s for s in driver.body if isinstance(s,ast.FunctionDef) and s.name in {'capture_native','finish_capture'}]
    if len(captures)!=2:raise RuntimeError('Missing 480 Hz B capture helpers')
    return source_path,raw,compile(ast.Module(captures,type_ignores=[]),str(B_DRIVER),'exec')


def select_state(path,tick):
    with np.load(path,allow_pickle=False) as f:
        names=f['names'].tolist()
        if names!=NAMES or tick<int(f['release_tick480']) or tick>=int(f['first_surface_tick480']):
            raise ValueError('Select a real released, still airborne tick with all 85 expected bodies')
        indices=np.flatnonzero(f['tick']==tick)
        if len(indices)!=1:raise ValueError('Source tick is missing or ambiguous')
        i=int(indices[0]);next_ticks=f['tick'][i:].copy();positions=f['xyz_m'][i:].copy();rotations=f['quat_xyzw'][i:].copy()
        vel=np.concatenate((f['velocity_com_m_s'][i],f['angular_velocity_rad_s'][i]),axis=1)
    pose=np.concatenate((positions[0],rotations[0]),axis=1)
    if pose.shape!=(85,7) or vel.shape!=(85,6) or not np.isfinite(pose).all() or not np.isfinite(vel).all():raise ValueError('Invalid source state')
    if not np.allclose(np.linalg.norm(pose[:,3:],axis=1),1.,atol=1.e-5):raise ValueError('Non-unit source orientations')
    with np.load(ROOT/'v2/physics/material_geometry.npz') as geom:
        indices=geom['template_per_body'];mesh={int(k):np.unique(geom[f'tri_{k}'].reshape(-1,3),axis=0) for k in set(indices)}
    bounds=np.array([[xyz.min(axis=0),xyz.max(axis=0)] for j,(point,q) in enumerate(zip(positions[0],rotations[0])) for xyz in [Rotation.from_quat(q).apply(mesh[int(indices[j])])+point]])
    lo=bounds[:,0].min(axis=0);hi=bounds[:,1].max(axis=0)
    if lo[2]<=-.018232202 or np.any(lo[:2]<[-.145,-.260]) or np.any(hi[:2]>[.145,.260]):raise ValueError('Input collides with the original wet domain or its side walls')
    return pose.astype('f4'),vel.astype('f4'),next_ticks,positions,rotations,[lo.tolist(),hi.tolist()]


def discrepancies(measured,expected):
    angles=(Rotation.from_quat(measured[:,3:])*Rotation.from_quat(expected[:,3:]).inv()).magnitude()
    return float(np.linalg.norm(measured[:,:3]-expected[:,:3],axis=1).max()),float(np.rad2deg(angles.max()))


def run(options):
    started=time.perf_counter();original,source,capture_code=make_native_source()
    archive=options.air.resolve();out=options.out.resolve();tick=options.tick
    pose,velocity,air_ticks,air_xyz,air_quat,bounds=select_state(archive,tick)
    report=dict(air_source=str(archive),source_tick480=tick,source_time_s=tick/480.,source_sha256=digest(archive),source_cad_bounds_m=bounds,native_source_sha256=digest(original),b_driver_sha256=digest(B_DRIVER),new_driver_sha256=digest(Path(__file__)),capture_hz=480,water_particle_spacing_m=.0036,gravity_m_s2=9.81,conditioning_s=.8,requested_water_duration_s=options.seconds,solver_handoff='CPU TGS air to GPU TGS and PBD water, all 85 poses and world COM/angular velocities inherited. Contact warm starts are not portable.')
    if options.check_only:
        print(json.dumps(report,indent=2));return
    if options.seconds<.08 or options.seconds>18:raise ValueError('Duration must include the entry and fit the B capture driver')
    out.mkdir(parents=True,exist_ok=False)
    try:
        raw=out/'particles';raw.mkdir();write_json(out/'handoff-request.json',report)
        np.savez(out/'handoff-state.npz',names=np.array(NAMES),xyz_m=pose[:,:3],quat_xyzw=pose[:,3:],velocity_com_m_s=velocity[:,:3],angular_velocity_rad_s=velocity[:,3:])
        seed=NATIVE_DIR/'sealed-condition/hydrostatic-state.npz';report['hydrostatic_seed_sha256']=digest(seed)
        config=dict(release_origin_world_m=pose[0,:3].tolist(),source_tick480=tick,source_archive=str(archive),body_count=85)
        write_json(out/'release.json',config)
        (out/'continuation_native_source.py').write_text(source,encoding='utf-8')
        captures=dict(np=np,seconds=options.seconds,raw=raw,dst=out,config=config,poses=[],ticks=[])
        exec(capture_code,captures)

        def initialize(coupling,names):
            if list(names)!=NAMES:raise RuntimeError('Native body membership changed')
            actual_names=[str(p).rsplit('/',1)[-1] for p in coupling.body.prim_paths]
            if [actual_names[i] for i in coupling.inverse[0]]!=NAMES:raise RuntimeError('Actor tensor mapping disagrees with prim paths')
            # The poses are re-applied after warmup so the saved velocities correspond to exactly the same poses.
            bodies=pose[coupling.order[0]].copy();skins=pose[coupling.order[1]].copy()
            coupling.body.set_transforms(bodies,coupling.indices);coupling.body.set_velocities(velocity[coupling.order[0]].copy(),coupling.indices)
            coupling.skin.set_transforms(skins,coupling.indices);coupling.skin.set_kinematic_targets(skins,coupling.indices)
            measured=coupling.body.get_transforms()[coupling.inverse[0]];v=coupling.body.get_velocities()[coupling.inverse[0]];skin=coupling.skin.get_transforms()[coupling.inverse[1]]
            delta_p,delta_q=discrepancies(measured,pose);skin_p,skin_q=discrepancies(skin,pose)
            dv=float(np.linalg.norm(v[:,:3]-velocity[:,:3],axis=1).max());dw=float(np.linalg.norm(v[:,3:]-velocity[:,3:],axis=1).max())
            gate=dict(max_position_error_m=delta_p,max_rotation_error_deg=delta_q,max_COM_velocity_error_m_s=dv,max_angular_velocity_error_rad_s=dw,max_skin_position_error_m=skin_p,max_skin_rotation_error_deg=skin_q,elapsed_to_handoff_s=time.perf_counter()-started)
            report['measured_at_native_tick_zero']=gate
            write_json(out/'handoff-readback.json',gate)
            if max(delta_p,skin_p)>2.e-5 or max(delta_q,skin_q)>.005 or max(dv,dw)>2.e-4:raise RuntimeError(f'Failed native handoff round-trip: {gate}')
            write_json(out/'release-verified.json',dict(config=config,initial_velocity_range_xyz_m_s=[v[:,:3].min(axis=0).tolist(),v[:,:3].max(axis=0).tolist()],max_angular_speed_rad_s=float(np.linalg.norm(v[:,3:],axis=1).max()),bodies=85,clock_hz=480,static_control=False,**gate))
            print('NATIVE AIR TO WATER HANDOFF',json.dumps(gate),flush=True)

        def completed():
            with np.load(out/'submotion.npz',allow_pickle=False) as water:
                wt=water['tick'];wp=water['xyz_m'];wq=water['quat_xyzw']
            count=min(len(wt),len(air_ticks));rs=[]
            for k in range(count):
                if int(wt[k])!=int(air_ticks[k])-tick:raise RuntimeError('Broken overlap clock')
                err=np.linalg.norm(wp[k]-air_xyz[k],axis=1);rot=(Rotation.from_quat(wq[k])*Rotation.from_quat(air_quat[k]).inv()).magnitude()
                rs.append(dict(wet_tick=int(wt[k]),source_tick=int(air_ticks[k]),pendant_origin_difference_m=float(err[0]),pendant_rotation_difference_deg=float(np.rad2deg(rot[0])),all_body_rms_origin_difference_m=float(np.sqrt(np.mean(err**2)))))
            report['overlap_with_free_air_until_source_surface_crossing']=rs
            result=json.loads((out/'physics-report.json').read_text());report.update(elapsed_s=time.perf_counter()-started,actual_water_duration_s=float(wt[-1]/480.),captured_native_steps=len(wt),gpu_water_particles=result['gpu_water_particle_count'],finite=result['finite'],status='completed')
            write_json(out/'handoff-report.json',report);print('CONTINUATION COMPLETE',report['elapsed_s'],flush=True)

        os.chdir(NATIVE_DIR);sys.path.insert(0,str(NATIVE_DIR));os.environ.update(WATER_HX='.145',WATER_HY='.260',WATER_CX='0',WATER_CY='0',WATER_TANK='planes',WATER_BED_MODE='lift')
        sys.argv=[str(original),'--release-config',str(out/'release.json'),'--rest',str(ROOT/'sim/rest.json'),'--asset',str(ROOT/'asset/necklace.usdc'),'--spacing','.0036','--solid-envelope','--support-clearance','.00043','--separate-fork','--local-support','--live-rack-release','--bed-material','--grid','--pitch-deg','0','--preload-water',str(seed),'--calibration',str(NATIVE_DIR/'sealed-calibration.json'),'--settle','.8','--seconds',str(options.seconds),'--hold-duration','0','--out',str(out)]
        env=dict(__name__='__main__',__file__=str(NATIVE_DIR/'centered_native.py'),entry_pose=pose,entry_velocity=velocity,prescribed_velocity=velocity[0,:3],initialize_release=initialize,capture_native=captures['capture_native'],finish_capture=captures['finish_capture'],completed=completed)
        exec(compile(source,str(original),'exec'),env)
    except BaseException:
        report.update(status='failed',elapsed_s=time.perf_counter()-started,exception=traceback.format_exc());write_json(out/'handoff-report.json',report);raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--air',type=Path,default=ROOT/'v6/physics/palm-inward-hero/air-motion.npz');parser.add_argument('--tick',type=int,default=1108);parser.add_argument('--seconds',type=float,default=.30);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--check-only',action='store_true');run(parser.parse_args())
