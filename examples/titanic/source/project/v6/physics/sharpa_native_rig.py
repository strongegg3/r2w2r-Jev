"""Factory Vega/Sharpa articulation used in the same PhysX scene as the necklace."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation
from pxr import UsdPhysics


class NativeRig:
    def __init__(self,stage,root,path,shift):
        repo=Path(os.environ.get('REAL2SIM_ROOT',root/'external'/'real2worlds2real'/'real2sim')).resolve()
        if not (repo/'configs/robots/vega_1p_sharpa.json').is_file():
            raise FileNotFoundError(f'Clone the pinned Real2Worlds2Real checkout under project/external or set REAL2SIM_ROOT to its real2sim directory: {repo}')
        sys.path.insert(0,str(repo/'src'))
        from calibrated_scene_reconstruction.sim.robot_articulation import Robot,add_robot
        self.robot_type=Robot
        with np.load(path,allow_pickle=False) as f:
            self.program={k:f[k] for k in f.files}
        self.names=list(map(str,self.program['link_names']))
        self.axes=list(map(str,self.program['joint_names']))
        self.spec=json.loads((repo/'configs/robots/vega_1p_sharpa.json').read_text())
        assembly=repo/'assets/robots/assemblies/vega_1p_sharpa/vega_1p_sharpa.usd'
        asset=Path(os.environ.get('R2S2R_VEGA_USD',assembly)).resolve()
        if not asset.is_file():
            raise FileNotFoundError(asset)
        self.spec['usd']=str(asset)
        self.spec['home'].update(dict(zip(self.axes,self.program['joint_position_rad'][0].tolist())))
        base=self.program['link_world_m'][0,self.names.index('vega_1p_base')].copy()
        base[:3,3]+=shift
        self.shift=np.asarray(shift)
        self.spec['base']['height']=float(base[2,3]);yaw=float(np.arctan2(base[1,0],base[0,0]))
        add_robot(stage,self.spec,base[:2,3],yaw)
        pad_name=str(self.program['pad_names'][0]);idx=self.names.index(pad_name)
        pad_prim=next(p for p in stage.Traverse() if p.GetName()==pad_name and p.HasAPI(UsdPhysics.RigidBodyAPI))
        self.anchor_body=pad_prim.GetPath()
        pad_frame=self.program['link_world_m'][0,idx];mid=self.program['pinch_xyz_m'][0]
        self.anchor_local=pad_frame[:3,:3].T @ (mid-pad_frame[:3,3])
        self.poses=[];self.angles=[]

    def start(self,world):
        self.rig=self.robot_type(world,self.spec)
        self.order=[self.rig.body_names.index(n) for n in self.names]
        axes=[self.axes.index(n) for n in self.rig.names]
        self.axis_order=[self.rig.names.index(n) for n in self.axes]
        self.q=self.program['joint_position_rad'][:,axes].astype('f8')
        self.dq=np.gradient(self.q,1/480.,axis=0)
        self.rig.teleport(self.q[0]);self.rig.sync()

    def command(self,tick):
        self.rig.command(self.q[tick],self.dq[tick])

    def sample(self):
        self.poses.append(self.rig.link_transforms()[self.order].copy())
        self.angles.append(self.rig.q()[self.axis_order].copy())

    def save(self,path,end):
        tr=np.asarray(self.poses)[:end];n=len(tr)
        mats=np.broadcast_to(np.eye(4,dtype='f4'),(n,len(self.names),4,4)).copy()
        mats[:,:,:3,:3]=Rotation.from_quat(tr[:,:,3:7].reshape(-1,4)).as_matrix().reshape(n,len(self.names),3,3)
        mats[:,:,:3,3]=tr[:,:,:3]
        p=self.program;ids=[self.names.index(str(k)) for k in p['pad_names']]
        pad_R=mats[:,ids,:3,:3];pad_local=p['pad_contact_local_m']
        pads=np.einsum('tpij,pj->tpi',pad_R,pad_local)+mats[:,ids][:,:,:3,3]
        n_local=np.einsum('pji,pj->pi',p['link_world_m'][0,ids,:3,:3],p['pad_normals_world'][0]);normals=np.einsum('tpij,pj->tpi',pad_R,n_local)
        subset={k:(v[:end].copy() if v.ndim and v.shape[0]==len(p['time_s']) else v.copy()) for k,v in p.items()}
        subset.update(source_model='Integrated native PhysX Vega 1P / Sharpa and 85-body necklace',link_world_m=mats,pad_points_xyz_m=pads,pad_normals_world=normals,pinch_xyz_m=pads.mean(axis=1),pad_gap_m=np.linalg.norm(pads[:,1]-pads[:,0],axis=1),pinch_quat_xyzw=tr[:,self.names.index('right_hand_C_MC'),3:7],joint_position_rad=np.asarray(self.angles)[:end],scenario_shift_m=self.shift)
        subset['root_world_m']=subset['root_world_m']+self.shift
        np.savez_compressed(path,**subset)
        anchor=(mats[:,ids[0],:3,:3] @ self.anchor_local)+mats[:,ids[0],:3,3]
        return pads,anchor
