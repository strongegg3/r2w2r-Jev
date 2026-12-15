"""Place a complete air shot beside B in one ocean coordinate system, preserving its dynamics."""
import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def load_npz(path):
    with np.load(path,allow_pickle=False) as file:
        return {key:file[key] for key in file.files}


def register(directory,base_file,out):
    air=load_npz(directory/'air-motion.npz');rig=load_npz(directory/'sharpa_robot_integrated.npz');base=load_npz(base_file)
    report=json.loads((directory/'air-report.json').read_text())
    cut=int(air['b_zero_tick480']);dt=1/480.
    if len(air['time_s'])!=len(rig['time_s']) or not np.allclose(air['time_s'],rig['time_s'],rtol=0,atol=2.e-7):
        raise ValueError('Robot and necklace must share the same clock')
    goal=Rotation.from_quat(base['quat_xyzw'][0,0]);now=Rotation.from_quat(air['quat_xyzw'][cut,0]);dq=(goal*now.inv()).as_quat()
    yaw=2*np.arctan2(dq[2],dq[3]);yaw=np.arctan2(np.sin(yaw),np.cos(yaw));rot=Rotation.from_euler('z',yaw);matrix=rot.as_matrix()
    shift=base['xyz_m'][0,0]-rot.apply(air['xyz_m'][cut,0]);shift[2]=0.
    def vector(v):
        return np.asarray(v)@matrix.T
    def point(v):
        return vector(v)+shift
    def orient(q):
        return (rot*Rotation.from_quat(q.reshape(-1,4))).as_quat().reshape(q.shape)
    def assign(data,keys,fn):
        for key in keys:
            data[key]=fn(data[key]).astype(data[key].dtype)
    assign(air,('xyz_m','pinch_xyz_m','native_grasp_anchor_m'),point)
    assign(air,('velocity_com_m_s','angular_velocity_rad_s'),vector)
    assign(air,('quat_xyzw',),orient)
    assign(rig,('root_world_m','pad_points_xyz_m','pinch_xyz_m'),point)
    assign(rig,('pad_normals_world',),vector);assign(rig,('pinch_quat_xyzw',),orient)
    mats=rig['link_world_m']; mats[:,:,:3,3]=point(mats[:,:,:3,3]); mats[:,:,:3,:3]=matrix@mats[:,:,:3,:3]
    transform=np.eye(4);transform[:3,:3]=matrix;transform[:3,3]=shift
    for asset in (rig,air):asset['registered_from_native_world']=transform
    out.mkdir(exist_ok=True,parents=True)
    np.savez_compressed(out/'air-motion.npz',**air);np.savez_compressed(out/'sharpa_robot_integrated.npz',**rig)
    raw_pose_keys=['release_pendant_m','handoff_pendant_m','first_surface_vertex_m'];raw_vel_keys=['release_pendant_com_velocity_m_s','handoff_pendant_com_velocity_m_s','first_surface_pendant_velocity_m_s']
    for k in raw_pose_keys:report[k]=point(report[k]).tolist()
    for k in raw_vel_keys:report[k]=vector(report[k]).tolist()
    report['handoff_B_zero_pendant_angular_difference_deg']=float(np.rad2deg((goal.inv()*Rotation.from_quat(air['quat_xyzw'][cut,0])).magnitude()))
    delta=air['xyz_m'][cut]-base['xyz_m'][0];report['handoff_B_zero_rel_shape_rms_m']=float(np.sqrt(np.mean(np.sum((delta-delta[0])**2,axis=-1))))
    p=air['xyz_m'][:,0];z=base['xyz_m'][0,0,2];release=int(air['release_tick480']);above=np.flatnonzero((p[:-1,2]>=z)&(p[1:,2]<z)&(np.arange(len(p)-1)>=release))[0]
    phase=(p[above,2]-z)/(p[above,2]-p[above+1,2]);subframe=float(above+phase)
    b_t=base['tick'];b_ids=np.flatnonzero((b_t<=24)&(b_t%4==0)&(above+b_t+1<len(p))); b_ticks=b_t[b_ids];native_ids=above+b_ticks
    interp=(1-phase)*p[native_ids]+phase*p[native_ids+1];b_points=base['xyz_m'][b_ids,0]
    report['suggested_additional_xy_shift_m']=(-delta[0,:2]).tolist()
    report['horizontal_registration']={'source_run':directory.name,'yaw_deg':float(np.rad2deg(yaw)),'translation_m':shift.tolist(),'horizontal_axes_plus_gravity_preserving':True,'native_to_shot_4x4':transform.tolist(),'pendant_position_error_xyz_m_at_480hz_cut':delta[0].tolist(),'fractional_native_tick_at_B_zero_height':subframe,'seconds_at_B_zero_height':subframe*dt,'pendant_position_error_over_shared_B_interval_m':np.linalg.norm(interp-b_points,axis=1).tolist(),'shared_B_ticks':list(map(int,b_ticks[:len(interp)]))}
    (out/'air-report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report['horizontal_registration'],indent=2));print('rotation residual deg',report['handoff_B_zero_pendant_angular_difference_deg'])
    # A referenced transform preserves all original physics prim paths and engine properties.
    native_stage=directory/'grasp-physics.usdc'
    if native_stage.exists():
        rel=os.path.relpath(native_stage,out).replace('\\','/');rows=', '.join('('+', '.join(f'{x:.12g}' for x in row)+')' for row in transform.T)
        (out/'grasp-physics.usda').write_text(f'''#usda 1.0
(
    defaultPrim = "World"
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World" (prepend references = @{rel}@</World>) {{
    matrix4d xformOp:transform:shot = ({rows})
    uniform token[] xformOpOrder = ["xformOp:transform:shot"]
}}
def PhysicsScene "physicsScene" (prepend references = @{rel}@</physicsScene>) {{}}
''')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('directory',type=Path);ap.add_argument('base',type=Path);ap.add_argument('out',type=Path)
    options=ap.parse_args();register(options.directory,options.base,options.out)
