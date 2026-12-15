"""A force-controlled human-to-Sharpa grip transfer in one Isaac Sim 5.1 PhysX scene."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


FPS, HZ = 24, 960
TOUCH, OPEN, LAST = 46, 54, 66


def solve(args):
    from isaacsim.core.api import World
    import omni.physics.tensors as tensors
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, PhysxSchema
    source=args.input.resolve()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with np.load(source/"grips.npz",allow_pickle=False) as inputs:
        names=list(inputs["names"])
        xyz, quat, targets, links=[inputs[k] for k in ("xyz_m","quat_xyzw","targets_m","held_links")]
    world=World(physics_dt=1/HZ,rendering_dt=1/FPS,stage_units_in_meters=1,backend="numpy",device="cpu")
    stage=world.stage
    stage.DefinePrim("/World").GetReferences().AddReference(str(source/"necklace-support.usdc"),"/World")
    scene=UsdPhysics.Scene.Define(stage,"/physicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(9.81)
    prop=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    prop.CreateEnableGPUDynamicsAttr(False);prop.CreateSolverTypeAttr("TGS");prop.CreateBroadphaseTypeAttr("MBP")
    prop.CreateMinPositionIterationCountAttr(128);prop.CreateMinVelocityIterationCountAttr(12)
    jewel_paths=["/World/Jewelry/"+n for n in names]
    for j,path in enumerate(jewel_paths):
        for op in UsdGeom.Xformable(stage.GetPrimAtPath(path)).GetOrderedXformOps():
            if op.GetOpType()==UsdGeom.XformOp.TypeTranslate:
                op.Set(Gf.Vec3d(*map(float,xyz[j])))
            if op.GetOpType()==UsdGeom.XformOp.TypeOrient:
                x,y,z,w=map(float,quat[j]);op.Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
    anchors=[]
    for prim in stage.GetPrimAtPath("/World/NecklaceJoints").GetChildren():
        j=UsdPhysics.Joint(prim)
        a,b=[jewel_paths.index(str(rel.GetTargets()[0])) for rel in (j.GetBody0Rel(),j.GetBody1Rel())]
        anchors.append([a,b,tuple(j.GetLocalPos0Attr().Get()),tuple(j.GetLocalPos1Attr().Get())])
    assert len(anchors)==len(jewel_paths)==85
    body_a,body_b,pos_a,pos_b=map(np.asarray,zip(*anchors))
    handle_paths=["/World/Hands/Rose","/World/Hands/Sharpa"]
    masses=np.array([.38,.24])
    joints=[]
    for i,path in enumerate(handle_paths):
        surface=UsdGeom.Sphere.Define(stage,path)
        surface.CreateRadiusAttr(.011)
        surface.CreateDisplayColorAttr([(.83,.43,.34) if i==0 else (.14,.33,.62)])
        surface.AddTranslateOp().Set(Gf.Vec3d(*map(float,targets[0,i])))
        rb=UsdPhysics.RigidBodyAPI.Apply(surface.GetPrim());rb.CreateKinematicEnabledAttr(False)
        mass=UsdPhysics.MassAPI.Apply(surface.GetPrim())
        mass.CreateMassAttr(float(masses[i]));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(.0002))
        # The sphere marks the measured pinch centre. A scheduled ball joint models
        # the closed grip; the fingers and the frictional pinch are not re-solved.
        joint=UsdPhysics.SphericalJoint.Define(stage,"/World/Grips/"+("Rose" if i==0 else "Sharpa"))
        joint.CreateBody0Rel().SetTargets([Sdf.Path(path)])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(jewel_paths[links[i]])])
        joint.CreateJointEnabledAttr(i==0)
        joints.append(joint)
    world.reset()
    sim=tensors.create_simulation_view("numpy");sim.set_subspace_roots("/")
    jewels=sim.create_rigid_body_view("/World/Jewelry/*")
    order=np.array([list(jewels.prim_paths).index(path) for path in jewel_paths])
    hands=sim.create_rigid_body_view("/World/Hands/*")
    hand_order=np.array([list(hands.prim_paths).index(path) for path in handle_paths])
    hand_inv=np.argsort(hand_order)
    mi=jewels.get_masses()[order].reshape(-1)
    offsets=jewels.get_coms()[order,:3]
    ids=np.arange(2,dtype=np.uint32)
    zero=np.zeros((2,3),dtype="f4")
    stride=HZ//FPS
    rows=[];hand_rows=[];commands=[];centres=[];forces=[];pins=[];gaps=[];speeds=[]
    upcoming=np.zeros(3)
    fit=None
    last_xyz=targets[0].copy()
    pose=jewels.get_transforms()[order].copy()
    for tick in range(-HZ//3,LAST*stride+1):
        f=max(tick/stride,0.)
        k=int(f);s=f-k
        goal=targets[k]*(1-s)+targets[k+1]*s
        if 35 <= f < TOUCH:
            u=np.clip((f-35)/5,0,1);u=u*u*(3-2*u)
            goal[1]=(1-u)*goal[1]+u*pose[links[1],:3]
            upcoming=goal[1].copy()
        elif f>=TOUCH:
            # Preserve the acquired grasp point, then follow the original measured
            # displacement of the Sharpa pad centre; both conditions get these commands.
            goal[1]=upcoming + goal[1]-targets[TOUCH,1]
        if f>=OPEN:
            u=np.clip((f-OPEN)/12,0,1);u=u*u*(3-2*u)
            goal[0]=goal[0]+np.array([.025,.09,.035])*u
        hp=hands.get_transforms()[hand_order,:3]
        hv=hands.get_velocities()[hand_order,:3]
        if tick==TOUCH*stride:
            fit=float(np.linalg.norm(hp[1]-pose[links[1],:3]))
            if fit>.003:
                raise RuntimeError(f"Incoming grip missed its link by {fit:.5f} m")
            if not args.no_catch:
                joints[1].GetJointEnabledAttr().Set(True)
        if tick==OPEN*stride:
            joints[0].GetJointEnabledAttr().Set(False)
        target_v=(goal-last_xyz)*HZ if tick>0 else np.zeros((2,3))
        force=1250.*(goal-hp)+38.*(target_v-hv)
        force[:,2]+=masses*9.81
        force*=np.minimum(1.,25./np.maximum(1e-9,np.linalg.norm(force,axis=1,keepdims=True)))
        hands.apply_forces_and_torques_at_position(np.ascontiguousarray(force[hand_inv],dtype="f4"),zero,None,ids,True)
        last_xyz=goal.copy()
        world.step(render=False)
        pose=jewels.get_transforms()[order].copy()
        if tick>=0 and tick%stride==0:
            rot=Rotation.from_quat(pose[:,3:])
            shifted=pose[:,:3]+rot.apply(offsets)
            centres.append(np.average(shifted,axis=0,weights=mi))
            lever_a=Rotation.from_quat(pose[body_a,3:]).apply(pos_a)
            lever_b=Rotation.from_quat(pose[body_b,3:]).apply(pos_b)
            gaps.append(float(np.linalg.norm(pose[body_a,:3]+lever_a-pose[body_b,:3]-lever_b,axis=1).max()))
            rows.append(pose);hand_rows.append(hands.get_transforms()[hand_order].copy())
            commands.append(goal);forces.append(force.copy())
            pins.append([f<OPEN, f>=TOUCH and not args.no_catch])
            speeds.append(jewels.get_velocities()[order].copy())
    t=np.arange(LAST+1)/FPS
    centres=np.array(centres);rows=np.array(rows);hand_rows=np.array(hand_rows)
    np.savez_compressed(out/"motion.npz",names=names,time_s=t,jewelry_world_xyzw=rows,
        jewelry_velocity=np.array(speeds),hand_world_xyzw=hand_rows,target_m=commands,held_links=links,
        hand_force_N=forces,grips_closed=pins,jewelry_com_m=centres,apparent_anchor_gap_m=gaps)
    fit_acc=2*np.polyfit(t[OPEN+1:]-t[OPEN+1],centres[OPEN+1:,2],2)[0]
    report=dict(engine="Isaac Sim 5.1 CPU PhysX TGS",hz=HZ,fps=FPS,frames=LAST+1,
        dynamic_necklace_bodies=85,internal_joints=85,dynamic_hand_proxies=2,
        hand_proxy_mass_kg=masses.tolist(),total_jewelry_mass_kg=float(mi.sum()),
        rose_link=names[links[0]],sharpa_link=names[links[1]],incoming_grip_error_m=fit,
        hand_controller="Cartesian PD with force and hand-weight gravity compensation, limit 25 N",
        grip_model="timed spherical grip constraints at the human and measured Sharpa pinch centres",
        support_begins_frame=(None if args.no_catch else TOUCH),rose_opens_frame=OPEN,
        interval_after_release_s=(LAST-OPEN)/FPS,pendant_drop_after_release_m=float(rows[OPEN,0,2]-rows[-1,0,2]),
        center_of_mass_drop_after_release_m=float(centres[OPEN,2]-centres[-1,2]),
        vertical_com_acceleration_fit_m_s2=float(fit_acc),
        maximum_interlink_anchor_gap_m=float(np.max(gaps)))
    (out/"physics.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--no-catch",action="store_true")
    args=parser.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,width=128,height=128))
    try: solve(args)
    finally: app.close()
