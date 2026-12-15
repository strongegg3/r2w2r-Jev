"""Restart the original closed necklace below the interface; integrate wet rigid-body loads in Isaac Sim."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

p=argparse.ArgumentParser()
p.add_argument('--out',type=Path,required=True)
p.add_argument('--start',type=int,default=36)
p.add_argument('--seed-case',type=Path,default=Path('v6/physics/palm-water-1108'))
p.add_argument('--current',type=float,default=.19)
p.add_argument('--eddy',type=float,default=.19)
p.add_argument('--duration',type=float,default=5.02)
p.add_argument('--cd',type=float,default=1.38)
p.add_argument('--hz',type=int,default=960)
p.add_argument('--joint-scale',type=float,default=1.)
p.add_argument('--eddy-z',type=float,default=0.0)
p.add_argument('--wake',type=float,default=0.)
p.add_argument('--shedding',type=float,default=0.)
p.add_argument('--spread',type=float,default=0.)
p.add_argument('--counterflow',type=float,default=0.)
p.add_argument('--tank-walls',action='store_true')
p.add_argument('--volume-centre',action='store_true')
p.add_argument('--strain-yaw',type=float,default=0.)
p.add_argument('--solenoidal',action='store_true')
a=p.parse_args()
root=Path(__file__).resolve().parents[2]
out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
seed=(root/a.seed_case).resolve();old=np.load(seed/'motion.npz')
mesh=np.load(root/'v2/physics/material_geometry.npz')
rec=json.loads((root/'v2/physics/materials.json').read_text())['records']
names=list(map(str,old['names']));sample=a.start
mass=np.array([row['mass_kg'] for row in rec])
vol=np.array([row['volume_m3'] for row in rec])
com=np.array([row['com_m'] for row in rec])
floor=float(old['floor_z_m']);level=float(old['water_z_m'])
# Discretize the CAD silhouette hull by outward normal direction. Keep its exact area
# and pressure centroid in each angular bin. The true volume from multi-material CAD
# is used for buoyancy, independently of the envelope used for drag.
points=[];directions=[];areas=[];owners=[];sample_geometry={};cob=[]
for b,row in enumerate(rec):
    template=row['template']
    if template not in sample_geometry:
        facets=mesh[f'tri_{template}'].astype('f8')
        volume=np.einsum('ij,ij->i',facets[:,0],np.cross(facets[:,1],facets[:,2]))/6.
        buoyancy_centre=np.average(facets.sum(axis=1)/4,weights=volume,axis=0)
        if abs(volume.sum()-row['volume_m3'])>row['volume_m3']*1e-4:raise ValueError(template)
        verts=np.unique(facets.reshape(-1,3),axis=0)
        hull=ConvexHull(verts);tri=verts[hull.simplices]
        normals=hull.equations[:,:3]
        pa=np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)/2
        ids=(np.floor((np.arctan2(normals[:,1],normals[:,0])+np.pi)/(2*np.pi)*12)%12+12*np.minimum(5,np.floor((normals[:,2]+1)*3))).astype(int)
        panels=[]
        for id in np.unique(ids):
            sel=ids==id; area=np.sum(pa[sel]);cent=np.average(tri[sel].mean(axis=1),axis=0,weights=pa[sel])
            nv=np.average(normals[sel],axis=0,weights=pa[sel]);area*=np.linalg.norm(nv);nv/=np.linalg.norm(nv)
            panels.append((cent,nv,area))
        sample_geometry[template]=(buoyancy_centre,panels)
    cob.append(sample_geometry[template][0]-com[b])
    for cent,nv,area in sample_geometry[template][1]:
        points.append(cent-com[b]);directions.append(nv);areas.append(area);owners.append(b)
points=np.array(points);directions=np.array(directions);areas=np.array(areas);owners=np.array(owners)
cob=np.asarray(cob)
offsets=np.r_[0,np.flatnonzero(np.diff(owners))+1]
rho=1025.
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,width=128,height=128))
from isaacsim.core.api import World
import omni.physics.tensors as tensors
from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf
import carb

def run():
    dt=1/a.hz;stride=a.hz//120
    assert a.hz%120==0
    world=World(physics_dt=dt,rendering_dt=dt,stage_units_in_meters=1,backend='numpy',device='cpu')
    stage=world.stage; source=seed/'necklace-physics.usdc'
    stage.GetRootLayer().subLayerPaths.append(str(source))
    for path in ['/World/ReleaseRack','/World/ResolvedWaterBoundary','/World/Water','/Render']:
        pr=stage.GetPrimAtPath(path)
        if pr:pr.SetActive(False)
    if not a.tank_walls:
        for wall in stage.GetPrimAtPath('/World/Tank').GetChildren():
            if wall.GetName()!='Floor':wall.SetActive(False)
    scene=UsdPhysics.Scene.Define(stage,'/physicsScene')
    api=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim());api.CreateEnableGPUDynamicsAttr(False);api.CreateBroadphaseTypeAttr('MBP');api.CreateSolverTypeAttr('TGS')
    api.CreateMinPositionIterationCountAttr(96);api.CreateMinVelocityIterationCountAttr(10)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    pos=old['xyz_m'];quat=old['quat_xyzw']
    xyz=pos[sample].astype(float);q=quat[sample].astype(float)
    if sample==len(pos)-1:
        sub=np.load(seed/'submotion.npz')
        ids=[int(np.flatnonzero(sub['tick']==4*sample-i).item()) for i in (0,1,2)]
        qs=sub['quat_xyzw'][ids]
        ps=sub['xyz_m'][ids]
        coms=[step+Rotation.from_quat(qstep).apply(com) for step,qstep in zip(ps,qs)]
        lin=(3*coms[0]-4*coms[1]+coms[2])*240
        rel0=(Rotation.from_quat(qs[0])*Rotation.from_quat(qs[1]).inv()).as_rotvec()
        rel1=(Rotation.from_quat(qs[1])*Rotation.from_quat(qs[2]).inv()).as_rotvec()
        ang=480*(1.5*rel0-.5*rel1)
    else:
        co_prev=pos[sample-1]+Rotation.from_quat(quat[sample-1]).apply(com)
        co_next=pos[sample+1]+Rotation.from_quat(quat[sample+1]).apply(com)
        lin=(co_next-co_prev)*60
        ang=(Rotation.from_quat(quat[sample+1])*Rotation.from_quat(quat[sample-1]).inv()).as_rotvec()*60
    pathlist=list(map(str,old['stage_body_paths']))
    for i,path in enumerate(pathlist):
        prim=stage.GetPrimAtPath(path);rb=UsdPhysics.RigidBodyAPI(prim);rb.CreateKinematicEnabledAttr(False);rb.CreateVelocityAttr(Gf.Vec3f(*lin[i]));rb.CreateAngularVelocityAttr(Gf.Vec3f(*np.rad2deg(ang[i])))
        xp=UsdGeom.Xformable(prim);xp.ClearXformOpOrder()
        xp.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,'Hydro').Set(Gf.Vec3d(*xyz[i]))
        xp.AddOrientOp(UsdGeom.XformOp.PrecisionFloat,'Hydro').Set(Gf.Quatf(q[i,3],Gf.Vec3f(*q[i,:3])))
    graph=[]
    for pr in stage.GetPrimAtPath('/World/NecklaceJoints').GetChildren():
        joint=UsdPhysics.Joint(pr)
        graph.append((pathlist.index(str(joint.GetBody0Rel().GetTargets()[0])),pathlist.index(str(joint.GetBody1Rel().GetTargets()[0])),list(joint.GetLocalPos0Attr().Get()),list(joint.GetLocalPos1Attr().Get())))
        for axis in ('rotX','rotY','rotZ'):
            if a.joint_scale!=1.:
                for end in ('low','high'):
                    attr=pr.GetAttribute('limit:'+axis+':physics:'+end)
                    if attr:attr.Set(float(np.clip(attr.Get()*a.joint_scale,-88.,88.)))
    assert len(graph)==len(names)==85
    i0,i1,r0,r1=zip(*graph);i0=np.array(i0);i1=np.array(i1);r0=np.array(r0);r1=np.array(r1)
    world.reset()
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    bodies=sim.create_rigid_body_view('/root/*')
    order=np.array([list(bodies.prim_paths).index(p) for p in pathlist]);inv=np.argsort(order);ids=np.arange(85,dtype=np.uint32)
    assert len(order)==bodies.count==85
    bodies.set_transforms(np.ascontiguousarray(np.c_[xyz,q][inv],dtype='f4'),ids)
    bodies.set_velocities(np.ascontiguousarray(np.c_[lin,ang][inv],dtype='f4'),ids)
    rows_p=list(pos[:sample+1]);rows_q=list(quat[:sample+1]);gaps=list(old['joint_max_gap_m'][:sample+1]);contact=[];pressure=[];peak_velocity=0.
    preview_written=False
    shed_phase=0.
    diameter=.036
    def save(early):
        n=len(rows_p); keys={k:old[k] for k in old.files if k not in ('xyz_m','quat_xyzw','joint_max_gap_m','time_s','surface_z_m')}
        si=np.minimum(np.arange(n),len(old['surface_z_m'])-1)
        # The explicitly retained entry waterline is only for refractive lighting,
        # not output of a new free-surface liquid solve in the submerged segment.
        keys['surface_z_m']=old['surface_z_m'][si]
        file=out/('preview-motion.npz' if early else 'motion.npz')
        tmp=file.with_suffix('.part.npz');np.savez_compressed(tmp,**keys,time_s=np.arange(n)/120,xyz_m=np.asarray(rows_p,dtype='f4'),quat_xyzw=np.asarray(rows_q,dtype='f4'),joint_max_gap_m=np.asarray(gaps,dtype='f4'));tmp.replace(file)
    for tick in range((round(a.duration*120)-sample)*stride):
        tr=bodies.get_transforms()[order].astype(float);vel=bodies.get_velocities()[order].astype(float)
        x=tr[:,:3];R=Rotation.from_quat(tr[:,3:]).as_matrix()
        N=np.einsum('ijk,ik->ij',R[owners],directions);arm=np.einsum('ijk,ik->ij',R[owners],points)
        c=x+np.einsum('ijk,ik->ij',R,com)
        worldpts=c[owners]+arm;w=vel[:,3:];local_v=vel[owners,:3]+np.cross(w[owners],arm)
        # An attenuating cross-current with vertical shear, plus a localized
        # transverse vortex. Far from the entry disturbance, and at the bed,
        # the imposed velocity vanishes. Field depends only on position and time.
        xx,yy,zz=worldpts.T;t=(tick+1)/a.hz;depth=level-zz
        wet=np.clip(depth/.004,0,1);bedfade=np.clip((zz-floor)/.085,0,1)
        # Ramp only the background perturbation off at restart, retain pressure drag.
        envelope=np.exp(-t/1.7)*(1-np.exp(-t/.085))*bedfade
        uc=a.current*np.tanh((.36-depth)/.10)
        vc=.34*a.current*np.cos((depth+.02)*4.8)-a.counterflow
        zc=-.31+a.eddy_z; y0=.055
        gy=(yy-y0)/.14;gz=(zz-zc)/.17; bolus=np.exp(-.5*(gy**2+gz**2))
        flow=np.column_stack((uc,vc-a.eddy*gz*bolus,a.eddy*.17/.14*gy*bolus))*envelope[:,None]
        # Horizontal strain in a short-lived entry eddy. Opposing velocities
        # occur on opposite sides of its stagnation line; there is no link ID
        # or prescribed loop width in this spatial field.
        if a.spread:
            cx=-.05+.07*t
            cy=-.14+.12*t;cw=np.cos(np.deg2rad(a.strain_yaw));sw=np.sin(np.deg2rad(a.strain_yaw))
            ex=((xx-cx)*cw+(yy-cy)*sw)/.075
            ey=(-(xx-cx)*sw+(yy-cy)*cw)/.14
            strain=a.spread*np.exp(-.5*ex**2-.5*ey**2-depth/1.1)*envelope
            ax=ex*(1-ey**2) if a.solenoidal else ex
            ay=ey*(1-ex**2) if a.solenoidal else ey
            # With solenoidal mode these are (dpsi/dy,-dpsi/dx)
            # for a localized horizontal quadrupole stream function.
            flow[:,0]+=strain*(ax*cw+ay*.14/.075*sw)
            flow[:,1]+=strain*(ax*sw-ay*.14/.075*cw)
        if a.wake or a.shedding:
            v_rel=vel[0,:3]-np.mean(flow[:offsets[1]],axis=0);speed=max(.01,np.linalg.norm(v_rel))
            direction=v_rel/speed
            delta=worldpts-c[0];distance=-delta@direction
            radial=np.linalg.norm(delta+distance[:,None]*direction,axis=1)
            positive=np.maximum(0.,distance/diameter)
            width=diameter*(.64+.28*positive**(1/3))
            deficit=a.wake/(1.+.50*positive)**(2/3)*np.exp(-.5*(radial/width)**2)
            wake_envelope=np.clip(distance/(.55*diameter),0,1)*np.where(owners==0,0.,1.)
            flow+=v_rel* (deficit*wake_envelope*wet)[:,None]
        # Pressure on the upstream surface, including angular velocity of each patch.
        rel=local_v-flow;vn=np.maximum(0.,np.einsum('ij,ij->i',rel,N))
        df=-.5*rho*a.cd*(areas*wet*vn**2)[:,None]*N
        F=np.add.reduceat(df,offsets);T=np.add.reduceat(np.cross(arm,df),offsets)
        if a.shedding:
            # Unsteady pressure difference across the two sides of a bluff
            # plate. A Strouhal clock follows relative speed; the spinning
            # jewel's material axes carry the moving centre of pressure.
            # This is a sensitivity parameter, not a target orientation.
            shed_phase+=2*np.pi*.15*speed/diameter*dt
            normal=R[0,:,1];transverse=(np.cos(shed_phase)*R[0,:,0]+
                                        .65*np.sin(shed_phase)*R[0,:,2])
            d_pressure=.5*rho*speed**2*.00104*a.shedding*abs(direction@normal)
            T[0]+=np.cross(.012*transverse,d_pressure*normal)*np.clip((c[0,2]-floor)/.045,0,1)
        wetted=np.clip((level-c[:,2])/.003,0,1)
        F[:,2]+=rho*vol*9.81*wetted
        if a.volume_centre:
            fb=np.zeros((85,3));fb[:,2]=rho*vol*9.81*wetted
            T+=np.cross(np.einsum('ijk,ik->ij',R,cob),fb)
        bodies.apply_forces_and_torques_at_position(np.ascontiguousarray(F[inv],dtype='f4'),np.ascontiguousarray(T[inv],dtype='f4'),None,ids,True)
        world.step(render=False)
        if (tick+1)%stride==0:
            pt=bodies.get_transforms()[order].copy();x=pt[:,:3];qr=pt[:,3:]
            if not np.isfinite(pt).all():raise ValueError(('Nonfinite',tick))
            rr=Rotation.from_quat(qr);gap=np.linalg.norm(x[i0]+rr[i0].apply(r0)-x[i1]-rr[i1].apply(r1),axis=1)
            rows_p.append(x);rows_q.append(qr);gaps.append(gap.max())
            if len(rows_p)%12==0:pressure.append([len(rows_p)-1,F[0].tolist(),T[0].tolist()])
            if len(rows_p)>=209 and not preview_written:save(True);preview_written=True
    save(False)
    out.joinpath('model.json').write_text(json.dumps(dict(engine='Isaac Sim 5.1 PhysX CPU TGS, one-way submerged hydrodynamic loads',native_seed_sample=sample,hz=a.hz,output_hz=120,chain_joints=85,translational_constraints='locked; angular limits from source times joint_scale',rho_kg_m3=rho,cd=a.cd,current_m_s=a.current,eddy_m_s=a.eddy,eddy_z_offset_m=a.eddy_z,joint_scale=a.joint_scale,wake_fraction=a.wake,shedding_coefficient=a.shedding,entry_strain_speed_m_s=a.spread,counterflow_m_s=a.counterflow,tank_walls=a.tank_walls,panels=len(areas),floor_z_m=floor,source_motion=str(a.seed_case/'motion.npz'),no_particle_feedback=True,pose_samples=len(rows_p),peak_joint_gap_mm=float(1000*np.max(gaps[sample+1:])),sampled_pendant_force_torque=pressure),indent=2))
    print('WET FINISHED',out,len(rows_p),max(gaps[sample+1:]),flush=True)
    path=out/'model.json';metadata=json.loads(path.read_text());metadata.update(strain_axis_degrees=a.strain_yaw,solenoidal_strain=a.solenoidal,buoyancy_point='Integrated displaced-volume centroid' if a.volume_centre else 'COM approximation',pendant_displaced_volume_centroid_offset_from_COM_m=cob[0].tolist())
    path.write_text(json.dumps(metadata,indent=2))

try:run()
finally:app.close()
