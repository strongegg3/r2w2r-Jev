"""Simulate the freely articulated Heart of the Ocean on a moving Sharpa fingertip pin."""
import argparse
import ast
import json
from pathlib import Path
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument('--robot', type=Path, help='480Hz FK of the two actual Sharpa pad contact points')
parser.add_argument('--integrated',action='store_true', help='Load actual Vega/Sharpa, joint its thumb to the grasped setting, and servo it in this scene')
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--source', type=Path, default=ROOT/'v3/physics/centered_native.py')
parser.add_argument('--xy-shift', type=float, nargs=2, default=[0., 0.])
parser.add_argument('--z-shift', type=float, default=0.)
parser.add_argument('--yaw', type=float, default=0., help='degrees about up, for initial pendant face orientation')
parser.add_argument('--warmup', type=float, default=2.5)
args = parser.parse_args()
args.solid_envelope = args.local_support = True
args.support_clearance = .00043
args.out.mkdir(exist_ok=True, parents=True)

from isaacsim import SimulationApp
app = SimulationApp({'headless':True,'multi_gpu':False,'active_gpu':0,'physics_gpu':0,'width':128,'height':128})
import carb
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from pxr import Gf, PhysxSchema, Sdf, UsdGeom, UsdPhysics
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

SOURCE = ROOT/'v2/physics'
sys.path.insert(0,str(SOURCE/'pipeline_src'))
from real2sim_harness.physx_mass_properties import author_mass_properties
materials = json.loads((SOURCE/'materials.json').read_text())['records']
geometry = np.load(SOURCE/'material_geometry.npz')
if not args.source.exists():
    args.source = ROOT/'v3/physics/sealed-center-wet/centered_native.py'
original = ast.parse(args.source.read_text(encoding='utf-8-sig'))
needed = {'measured_collider','envelope_groups','gfq','vec3','native_collision','physical_box','make_body','make_joint'}
helpers = [node for node in original.body if isinstance(node,ast.FunctionDef) and node.name in needed]
assert {h.name for h in helpers} == needed
exec(compile(ast.Module(helpers,type_ignores=[]),str(args.source),'exec'))


def trajectory():
    if args.robot:
        data = np.load(args.robot,allow_pickle=False)
        time = data['time_s']; pos = data['pinch_xyz_m']
        release = int(data['release_tick480']) if 'release_tick480' in data else 960
    else:
        # Numeric shakedown only. The production run requires measured pad FK.
        time = np.arange(1249)/480.
        knots = np.array([0.,.65,1.25,1.93,2.60]); points = np.array([
            [-.212,-.104,.932],[-.15,-.112,.998],[-.078,-.081,.956],[-.025,-.030,.815],[-.025,-.030,.815]])
        k = np.searchsorted(knots[1:-1],time); u = np.clip((time-knots[k])/(knots[k+1]-knots[k]),0.,1.)
        w=(u**3*(10.-15.*u+6.*u*u))[:,None]; pos = points[k]*(1.-w)+points[k+1]*w
        release = 960
    if len(time)!=len(pos) or np.max(abs(time-np.arange(len(time))/480.))>1.e-5:
        raise ValueError('Expected uniformly spaced 480Hz pad trajectory starting at zero')
    return pos.astype('f8')+[*args.xy_shift,args.z_shift],release


def run():
    dt=1/480.
    pinch,release=trajectory()
    rest_file=next(p for p in [ROOT/'sim/rest.json',ROOT/'v3/physics/sealed-center-wet/rest.json',SOURCE/'rest.json'] if p.exists())
    rest=json.loads(rest_file.read_text(encoding='utf-8-sig'))
    body_names=rest['names']; held=body_names.index('Link_041')
    mats=np.asarray(rest['matrix_world']); p0=mats[:,:3,3].copy(); r0=Rotation.from_matrix(mats[:,:3,:3])
    world=World(physics_dt=dt,rendering_dt=dt,stage_units_in_meters=1.,backend='numpy',device='cpu')
    stage=world.stage
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    native=None
    if args.integrated:
        from sharpa_native_rig import NativeRig
        native=NativeRig(stage,ROOT,args.robot,[*args.xy_shift,args.z_shift])
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    scene=UsdPhysics.Scene.Define(stage,'/physicsScene'); scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1)); scene.CreateGravityMagnitudeAttr(9.81)
    api=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim()); api.CreateEnableGPUDynamicsAttr(False); api.CreateBroadphaseTypeAttr('MBP'); api.CreateSolverTypeAttr('TGS'); api.CreateEnableCCDAttr(True)
    api.CreateMinPositionIterationCountAttr(64);api.CreateMinVelocityIterationCountAttr(8)
    paths=['/World/Jewelry/'+n for n in body_names]
    nodes=[UsdGeom.Xform.Define(stage,path).GetPrim() for path in paths]
    ops=[make_body(stage,n,name,i) for i,(n,name) in enumerate(zip(nodes,body_names))]
    anchors=np.array(rest['joint_world_m']); pin_x=.0014; pin_z=.02136+.00149*np.sqrt(1.-(pin_x/.00146)**2)
    fork=np.array([[-pin_x,.00036,pin_z],[pin_x,.00036,pin_z]])@r0[0].as_matrix().T+p0[0]
    eye_z=rest['pitch_m']/2-.00023
    old=np.array([p0[1]+r0[1].apply([0.,.00046,-eye_z]),p0[-1]+r0[-1].apply([0.,.00046,eye_z])]); u=(1-np.cos(np.linspace(0,np.pi,84)))/2
    adjust=(1-u[:,None])*(fork[0]-old[0])+u[:,None]*(fork[1]-old[1]); p0[1:]+=adjust; anchors[1:]+=(adjust[:-1]+adjust[1:])/2
    graph=[make_joint(stage,i-1,i,i+1,anchors[i],p0,r0,paths) for i in range(1,84)]
    graph.extend([make_joint(stage,83,0,1,fork[0],p0,r0,paths), make_joint(stage,84,84,0,fork[1],p0,r0,paths)])
    envelope_groups(stage,nodes,None)
    yaw=Rotation.from_euler('z',args.yaw,degrees=True)
    for (tr,qr),pi,ri in zip(ops,yaw.apply(p0-p0[held])+pinch[0],yaw*r0):
        tr.Set(Gf.Vec3d(*map(float,pi)));qr.Set(gfq(ri))
    handle=UsdGeom.Xform.Define(stage,'/World/PadPinch');handle.AddTranslateOp().Set(Gf.Vec3d(*map(float,pinch[0])));handle.AddOrientOp().Set(gfq(Rotation.identity()))
    rb=UsdPhysics.RigidBodyAPI.Apply(handle.GetPrim());rb.CreateKinematicEnabledAttr(True)
    handle_mass=UsdPhysics.MassAPI.Apply(handle.GetPrim());handle_mass.CreateMassAttr(.02);handle_mass.CreateDiagonalInertiaAttr(Gf.Vec3f(1.e-5))
    joint=UsdPhysics.SphericalJoint.Define(stage,'/World/SharpaGrasp/TipPin');joint.CreateBody0Rel().SetTargets([handle.GetPath()]);joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[held])]);joint.CreateLocalPos0Attr(Gf.Vec3f(0));joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateJointEnabledAttr(True)
    if native:
        joint.CreateBody0Rel().SetTargets([native.anchor_body]);joint.GetLocalPos0Attr().Set(vec3(native.anchor_local));joint.CreateExcludeFromArticulationAttr(True)
    stage.GetRootLayer().Export(str(args.out/'grasp-physics.usdc'))
    world.reset()
    if native:
        native.start(world)
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    actors=sim.create_rigid_body_view('/World/Jewelry/*'); handle_view=sim.create_rigid_body_view('/World/PadPinch'); index=np.array([0],dtype=np.uint32)
    perm=[list(actors.prim_paths).index(p) for p in paths]; assert actors.count==85 and handle_view.count==1
    handle_target=np.zeros((1,7),dtype='f4');handle_target[0,6]=1.
    def step(target,tick):
        if native:
            native.command(tick)
        handle_target[0,:3]=target;handle_view.set_kinematic_targets(handle_target,index);world.step(render=False)
    for _ in range(round(args.warmup*480)):
        step(pinch[0],0)
    print('NATIVE WARMUP DONE',flush=True)
    time=[];trans=[];velocity=[]; pin_history=[]
    for tick in range(len(pinch)):
        if tick==release:
            joint.GetJointEnabledAttr().Set(False)
        if tick:
            step(pinch[tick],tick)
        if native:
            native.sample()
        pose=actors.get_transforms()[perm].copy(); v=actors.get_velocities()[perm].copy()
        if trans:
            pose[np.sum(trans[-1][:,3:]*pose[:,3:],axis=1)<0.,3:]*=-1
        if not np.isfinite(pose).all():
            raise ValueError('Non-finite native transform')
        trans.append(pose);velocity.append(v);time.append(tick*dt);pin_history.append(handle_view.get_transforms()[0,:3].copy())
        if tick%240==0:print('NATIVE STEP',tick,'pendant',pose[0,:3],'pin',pose[held,:3],flush=True)
        if tick>release and pose[0,2]<-.060:break
    p=np.asarray(trans,dtype='f4');v=np.asarray(velocity,dtype='f4');pin_history=np.asarray(pin_history);times=np.array(time)
    src=ROOT/'v5/physics/trial-b/submotion.npz'; b=np.load(src, allow_pickle=False)
    compare=np.argmin(abs(p[release:,0,2]-b['xyz_m'][0,0,2]))+release
    vertices=np.unique(geometry[f"tri_{materials[0]['template']}"].reshape(-1,3),axis=0);vertices=vertices[ConvexHull(vertices).vertices]
    water_z=-.018232202
    body_min=np.array([(Rotation.from_quat(row[0,3:]).apply(vertices)[:,2]+row[0,2]).min() for row in p])
    touches=np.where((np.arange(len(times))>=release)&(body_min<=water_z))[0]
    if not len(touches):raise ValueError('Real trajectory did not reach the water; '+str(p[-1,0,:3]))
    hit=int(touches[0]); end=hit+1
    hit_mesh=Rotation.from_quat(p[hit,0,3:]).apply(vertices)+p[hit,0,:3]
    i,j,a,c=zip(*graph); i=np.asarray(i);j=np.asarray(j);a=np.asarray(a);c=np.asarray(c)
    gaps=[]
    for row in p[:end]:
        R=Rotation.from_quat(row[:,3:]);gaps.append(np.linalg.norm(row[i,:3]+R[i].apply(a)-row[j,:3]-R[j].apply(c),axis=1))
    gaps=np.asarray(gaps); target0=b['xyz_m'][0]; recommend=(target0[0,:2]-p[compare,0,:2]); rel=p[compare,:,:3]-p[compare,0,:3]; targetrel=target0-target0[0]
    if native:
        native_pads,pin_history=native.save(args.out/'sharpa_robot_integrated.npz',end)
        pinch=native_pads.mean(axis=1)
    np.savez_compressed(args.out/'air-motion.npz',time_s=times[:end],tick=np.arange(end),jewelry_names=np.array(body_names),names=np.array(body_names),xyz_m=p[:end,:,:3],quat_xyzw=p[:end,:,3:],velocity_com_m_s=v[:end,:,:3],angular_velocity_rad_s=v[:end,:,3:],pinch_xyz_m=pinch[:end],native_grasp_anchor_m=pin_history[:end],release_tick480=release,b_zero_tick480=compare,first_surface_tick480=hit,scenario_shift_m=np.array([*args.xy_shift,args.z_shift]))
    report=dict(engine='Isaac Sim 5.1 native PhysX CPU TGS',simulation_hz=480,prehold_warmup_s=args.warmup,robot_input=str(args.robot) if args.robot else 'PILOT interpolated grip; not production footage',num_dynamic_bodies=85,num_live_D6_joints=85,held_link=body_names[held],hold='One spherical point attachment to a kinematic midpoint of opposed Sharpa pads. All 85 bodies dynamic throughout. Attachment released at tick listed. No friction-only grasp claim.',water='First intersection with the prior B free-surface elevation, not a second liquid simulation.',release_tick480=release,release_time_s=times[release],release_pendant_m=p[release,0,:3].tolist(),release_pendant_com_velocity_m_s=v[release,0,:3].tolist(),pinch_point_error_max_m=float(np.linalg.norm(p[:release,held,:3]-pinch[:release],axis=1).max()),hinge_error_max_m=float(gaps.max()),hinge_error_99pct_m=float(np.quantile(gaps,.99)),handoff_B_zero_tick480=int(compare),handoff_time_s=times[compare],handoff_pendant_m=p[compare,0,:3].tolist(),handoff_pendant_com_velocity_m_s=v[compare,0,:3].tolist(),suggested_additional_xy_shift_m=recommend.tolist(),handoff_B_zero_rel_shape_rms_m=float(np.sqrt(np.mean(np.sum((rel-targetrel)**2,axis=1)))),handoff_B_zero_pendant_angular_difference_deg=float((Rotation.from_quat(b['quat_xyzw'][0,0]).inv()*Rotation.from_quat(p[compare,0,3:])).magnitude()*180/np.pi),first_surface_tick480=hit,first_surface_time_s=times[hit],first_surface_vertex_m=hit_mesh[hit_mesh[:,2].argmin()].tolist(),first_surface_pendant_velocity_m_s=v[hit,0,:3].tolist(),scenario_shift_m=[*args.xy_shift,args.z_shift]);(args.out/'air-report.json').write_text(json.dumps(report,indent=2));print('NATIVE AIR FINISHED',json.dumps(report),flush=True)
    if native:
        report.update(hold='One native spherical fingertip attachment joining the dynamic thumb elastomer at the two-pad midpoint to Link_041. The 64-motor native factory robot, 85 dynamic necklace settings, 85 D6 joints and cross body collisions share one PhysX scene throughout the shot.',articulation_dofs=len(native.rig.names),articulation_bodies=len(native.rig.body_names),actual_release_pad_gap_m=float(np.linalg.norm(native_pads[release,1]-native_pads[release,0])),native_constraint_error_max_m=float(np.linalg.norm(p[:release,held,:3]-pin_history[:release],axis=1).max()))
        (args.out/'air-report.json').write_text(json.dumps(report,indent=2));print('INTEGRATED',json.dumps(report),flush=True)


try:
    run()
except BaseException:
    traceback.print_exc();sys.stdout.flush();sys.stderr.flush();app.close();raise
app.close()
