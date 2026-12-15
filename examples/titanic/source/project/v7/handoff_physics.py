"""Run the two-support handover on the verified 85-body necklace in Isaac PhysX."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).resolve().parent
options=argparse.ArgumentParser(description=__doc__)
options.add_argument('--out', type=Path, required=True)
options.add_argument('--tail-frames', type=int, default=12, help='Added frames after the 84-frame performance.')
args=options.parse_args()
if args.tail_frames < 0:
    options.error('--tail-frames must be nonnegative')
sys.path.insert(0,str(here))
import handoff_motion as motion
from isaacsim import SimulationApp
app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,width=128,height=128))
import carb
import omni.physics.tensors as tensors
from isaacsim.core.api import World
from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema


def run():
    root=here.parent
    data=root/'v6/physics/palm-inward-hero'
    robot=np.load(data/'sharpa_robot_integrated.npz')
    air=np.load(data/'air-motion.npz')
    stage_path=here/'physics-96/necklace-support.usdc'
    tail_frames=args.tail_frames
    out=args.out.resolve();out.mkdir(exist_ok=True,parents=True)
    idx=lambda name:list(air['jewelry_names']).index(name)
    ih,ir=idx(motion.ROSE_LINK),idx(motion.ROBOT_LINK)
    names=list(map(str,air['jewelry_names']));paths=['/World/Jewelry/'+n for n in names]
    hz=960
    substeps=hz//motion.FPS
    world=World(physics_dt=1/hz,rendering_dt=1/hz,stage_units_in_meters=1,backend='numpy',device='cpu')
    stage=world.stage
    stage.DefinePrim('/World').GetReferences().AddReference(str(stage_path),'/World')
    for prim in stage.GetPrimAtPath('/World').GetChildren():
        if prim.GetName() not in ('Jewelry','NecklaceJoints','Filters'):prim.SetActive(False)
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    carb.settings.get_settings().set_bool('/physics/updateToUsd',True)
    sc=UsdPhysics.Scene.Define(stage,'/physicsScene');sc.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));sc.CreateGravityMagnitudeAttr(9.81)
    api=PhysxSchema.PhysxSceneAPI.Apply(sc.GetPrim());api.CreateEnableGPUDynamicsAttr(False);api.CreateBroadphaseTypeAttr('MBP');api.CreateSolverTypeAttr('TGS');api.CreateMinPositionIterationCountAttr(128);api.CreateMinVelocityIterationCountAttr(12)
    delta=motion.offer(0,robot)-air['xyz_m'][0,ih]
    for j,path in enumerate(paths):
        xform=UsdGeom.Xformable(stage.GetPrimAtPath(path))
        pos=air['xyz_m'][0,j]+delta;qx,qy,qz,qw=map(float,air['quat_xyzw'][0,j])
        for op in xform.GetOrderedXformOps():
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:op.Set(Gf.Vec3d(*map(float,pos)))
            if op.GetOpType()==UsdGeom.XformOp.TypeOrient:op.Set(Gf.Quatf(qw,Gf.Vec3f(qx,qy,qz)))
    graph=[]
    for prim in stage.GetPrimAtPath('/World/NecklaceJoints').GetChildren():
        j=UsdPhysics.Joint(prim)
        b=[str(v.GetTargets()[0]) for v in [j.GetBody0Rel(),j.GetBody1Rel()]]
        graph.append((paths.index(b[0]),paths.index(b[1]),tuple(j.GetLocalPos0Attr().Get()),tuple(j.GetLocalPos1Attr().Get())))
    assert len(graph)==85
    targets=[motion.offer(0,robot),robot['pinch_xyz_m'][0].copy()]
    joints=[]
    for k,(label,link) in enumerate([('RoseSupport',ih),('SharpaSupport',ir)]):
        path='/World/'+label
        handle=UsdGeom.Xform.Define(stage,path);handle.AddTranslateOp().Set(Gf.Vec3d(*map(float,targets[k])))
        rb=UsdPhysics.RigidBodyAPI.Apply(handle.GetPrim());rb.CreateKinematicEnabledAttr(True)
        ma=UsdPhysics.MassAPI.Apply(handle.GetPrim());ma.CreateMassAttr(.04);ma.CreateDiagonalInertiaAttr(Gf.Vec3f(1e-5))
        joint=UsdPhysics.SphericalJoint.Define(stage,path+'Pin')
        joint.CreateBody0Rel().SetTargets([Sdf.Path(path)]);joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[link])])
        joint.CreateLocalPos0Attr(Gf.Vec3f(0));joint.CreateLocalPos1Attr(Gf.Vec3f(0));joint.CreateJointEnabledAttr(k==0);joints.append(joint)
    world.reset()
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    bodies=sim.create_rigid_body_view('/World/Jewelry/*')
    order=[list(bodies.prim_paths).index(p) for p in paths]
    handles=[sim.create_rigid_body_view('/World/'+label) for label in ('RoseSupport','SharpaSupport')]
    ids=np.array([0],dtype=np.uint32)
    def step():
        for h,xyz in zip(handles,targets):
            h.set_kinematic_targets(np.array([[*xyz,0,0,0,1]],dtype='f4'),ids)
        world.step(render=False)
        return bodies.get_transforms()[order].copy()
    for _ in range(880):pose=step()
    actual=[];human=[];machine=[];gap=[];bridged=[];catch_position=None
    g0,g1,la,lb=map(np.array,zip(*graph))
    tail_cache=[];tail_velocity=[]
    for tick in range(substeps*(motion.COUNT-1+tail_frames)+1):
        f=tick/substeps
        targets[0]=motion.offer(f,robot)
        if tick==substeps*motion.TOUCH:
            catch_position=pose[ir,:3].astype(float).copy()
            # Place the incoming palm at the suspended link. Both supports
            # stay stationary together before the person lets go.
            targets[1]=catch_position.copy()
            handles[1].set_transforms(np.array([[*targets[1],0,0,0,1]],dtype='f4'),ids)
            error=np.linalg.norm(pose[ir,:3]-targets[1])
            joints[1].GetJointEnabledAttr().Set(True)
        if tick==substeps*motion.RELEASE:joints[0].GetJointEnabledAttr().Set(False)
        if catch_position is not None:
            u=motion.ease(f,motion.RELEASE,motion.COUNT-5)
            targets[1]=(1-u)*catch_position+u*robot['pinch_xyz_m'][0]
        pose=step()
        if not np.isfinite(pose).all():raise RuntimeError(f'Nonfinite pose, tick {tick}')
        R=Rotation.from_quat(pose[:,3:])
        gaps=np.linalg.norm(pose[g0,:3]+R[g0].apply(la)-pose[g1,:3]-R[g1].apply(lb),axis=1)
        gap.append(float(gaps.max()))
        if f>=motion.TOUCH:bridged.append(float(np.linalg.norm(pose[ir,:3]-targets[1])))
        if tick%substeps==0:
            actual.append(pose);human.append(targets[0].copy());machine.append(targets[1].copy())
        if tail_frames and tick>=substeps*(motion.COUNT-1):
            tail_cache.append(pose.copy())
            tail_velocity.append(bodies.get_velocities()[order].copy())
    p=np.asarray(actual);human=np.array(human);machine=np.array(machine)
    for f in range(motion.TOUCH):
        u=motion.ease(f,motion.TOUCH-14,motion.TOUCH)
        machine[f]=robot['pinch_xyz_m'][motion.arm_tick(f)]*(1-u)+p[f,ir,:3]*u
    np.savez_compressed(out/'handoff.npz',names=names,xyz_m=p[:,:,:3],quat_xyzw=p[:,:,3:],
                        human_pin=human,robot_pin=machine,rose_link=ih,robot_link=ir)
    if tail_frames:
        np.savez_compressed(out/'tail-960.npz',names=names,transforms=np.asarray(tail_cache),
                            velocities=np.asarray(tail_velocity),start_frame=motion.COUNT-1,hz=hz)
    report=dict(engine=f'NVIDIA Isaac Sim 5.1 CPU PhysX TGS at {hz} Hz',frames=len(p),dynamic_bodies=len(paths),internal_D6_joints=len(graph),
        rose_contact=motion.ROSE_LINK,sharpa_contact=motion.ROBOT_LINK,robot_grips_on_frame=motion.TOUCH,rose_releases_on_frame=motion.RELEASE,
        max_joint_gap_mm=1000*max(gap),peak_gap_tick=int(np.argmax(gap)),ticks_over_2mm=int(np.sum(np.asarray(gap)>.002)),
        first_robot_contact_mm=1000*float(np.linalg.norm(p[motion.TOUCH,ir,:3]-machine[motion.TOUCH])),last_open_approach_mm=1000*float(np.linalg.norm(p[motion.TOUCH-1,ir,:3]-machine[motion.TOUCH-1])),
        preclose_miss_mm=1000*error,max_sharpa_miss_mm=1000*max(bridged),last_sharpa_miss_mm=1000*bridged[-1],
        transfer='Animated human and native Sharpa visual fingers drive two measured kinematic grasp targets. The chain and setting are dynamically solved. Contact assistance uses spherical joints.')
    (out/'handoff-report.json').write_text(json.dumps(report,indent=2))
    stage.GetRootLayer().Export(str(out/'handoff.usda'))
    print('HANDOFF COMPLETE',json.dumps(report),flush=True)

try:
    run()
finally:
    app.close()
