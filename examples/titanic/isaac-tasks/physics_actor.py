"""Run the two standing, torque-driven upper bodies and bilateral palm contacts in Isaac Sim 5.1."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


FPS, HZ = 24, 720
STRIDE = HZ // FPS
ACTORS = ("Rose", "Jack")
SIDES = ("L", "R")


def local(rotation, vector):
    return rotation.T @ vector


def pose_sequence(ref, approach):
    names = list(ref["names"])
    template = ref["world_m"].astype(float)
    rotations = Rotation.from_matrix(template[:, :, :3, :3].reshape(-1, 3, 3))
    template[:, :, :3, :3] = rotations.as_matrix().reshape(*template.shape[:2], 3, 3)
    result = template.copy()
    t = ref["time_s"].astype(float)
    for actor in ACTORS:
        # A lead-in opens the arms, then the original bow poses guide the held embrace.
        delay = 0.0 if actor == "Rose" else 0.12
        u = np.clip((t - delay) / (1.80 if actor == "Rose" else 1.94), 0, 1)
        ease = u**3 * (10 + u * (-15 + 6*u))
        for side, sign in (("L", 1), ("R", -1)):
            arm = [names.index(f"{actor}/{side}_{part}") for part in ("upperarm", "forearm", "hand")]
            if actor == "Jack" and approach == "outside":
                # Bend around the outside of Rose's trunk before reaching forward.
                corrections = []
                for proximal, distal, direction in zip(arm[:2], arm[1:], [
                        np.array([sign*.14, -.018, -.21]), np.array([sign*.045, -.14, -.215])]):
                    source = template[0,distal,:3,3]-template[0,proximal,:3,3]
                    axis = np.cross(source/np.linalg.norm(source),direction/np.linalg.norm(direction))
                    angle = np.arctan2(np.linalg.norm(axis),np.dot(source,direction)/(np.linalg.norm(source)*np.linalg.norm(direction)))
                    rot = Rotation.from_rotvec((1-ease[:,None])*axis/np.linalg.norm(axis)*angle).as_matrix()
                    corrections.append(rot)
                    result[:,proximal,:3,:3] = rot @ template[:,proximal,:3,:3]
                    result[:,distal,:3,3] = result[:,proximal,:3,3] + np.einsum(
                        "tij,tj->ti",rot,template[:,distal,:3,3]-template[:,proximal,:3,3])
                result[:,arm[-1],:3,:3] = corrections[-1] @ template[:,arm[-1],:3,:3]
                continue
            degrees = (54 if actor == "Rose" else 67) * (1 - ease)
            sweep = Rotation.from_euler("y", sign*degrees, degrees=True).as_matrix()
            pivot = template[:, arm[0], :3, 3]
            for i in arm:
                result[:, i, :3, 3] = pivot + np.einsum("tij,tj->ti", sweep, template[:, i, :3, 3] - pivot)
                result[:, i, :3, :3] = sweep @ template[:, i, :3, :3]
    return names, t, template, result


def run(args):
    from isaacsim.core.api import World
    import carb
    import omni.physx
    import omni.physics.tensors as tensors
    from pxr import Gf, PhysxSchema, PhysicsSchemaTools, Sdf, UsdGeom, UsdPhysics

    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with np.load(args.reference, allow_pickle=False) as ref:
        names, times, reference, target = pose_sequence(ref, args.approach)
        palm = {str(n): ref["palm_m"][0,i] for i,n in enumerate(ref["palm_names"])}
    n = len(names)
    start, rest = target[0], reference[0]
    coord = lambda v: Gf.Vec3f(*map(float, v))
    def quat(r):
        x,y,z,w = Rotation.from_matrix(r).as_quat()
        return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))

    world = World(physics_dt=1/HZ, rendering_dt=1/FPS, stage_units_in_meters=1, backend="numpy", device="cpu")
    stage = world.stage
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    scene = UsdPhysics.Scene.Define(stage, "/physicsScene")
    scene.CreateGravityMagnitudeAttr(9.81)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    native = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    native.CreateEnableGPUDynamicsAttr(False)
    native.CreateBroadphaseTypeAttr("MBP")
    native.CreateSolverTypeAttr("TGS")
    native.CreateMinPositionIterationCountAttr(32)
    native.CreateMinVelocityIterationCountAttr(8)
    ids = {name:i for i,name in enumerate(names)}
    paths = ["/World/Cast/" + name.replace("/", "_") for name in names]
    parents = {}
    pivots = {}
    masses, gains, damping, limits = {}, {}, {}, {}
    for actor in ACTORS:
        ti, hi = ids[f"{actor}/torso"], ids[f"{actor}/head"]
        parents[hi] = ti
        for side in SIDES:
            u, f, h = [ids[f"{actor}/{side}_{part}"] for part in ("upperarm","forearm","hand")]
            parents.update({u:ti, f:u, h:f})

    def capsule(root, name, p0, p1, radius):
        axis = p1-p0
        shape = UsdGeom.Capsule.Define(stage, root + "/" + name)
        shape.CreateRadiusAttr(radius)
        shape.CreateHeightAttr(max(0.001,float(np.linalg.norm(axis))-2*radius))
        shape.CreateAxisAttr("Z")
        shape.AddTranslateOp().Set(Gf.Vec3d(*map(float, (p0+p1)/2)))
        rotation = Gf.Rotation(Gf.Vec3d(0,0,1), Gf.Vec3d(*map(float,axis)).GetNormalized()).GetQuat()
        shape.AddOrientOp().Set(Gf.Quatf(rotation))
        return shape

    def sphere(root, p, radius):
        shape = UsdGeom.Sphere.Define(stage, root+"/ContactPad")
        shape.CreateRadiusAttr(radius)
        shape.AddTranslateOp().Set(Gf.Vec3d(*map(float,p)))
        return shape

    for i, name in enumerate(names):
        actor, part = name.split("/")
        pos, r = rest[i,:3,3], rest[i,:3,:3]
        shape_root = paths[i]
        body = UsdGeom.Xform.Define(stage, shape_root)
        body.AddTranslateOp().Set(Gf.Vec3d(*map(float, start[i,:3,3])))
        body.AddOrientOp().Set(quat(start[i,:3,:3]))
        rigid = UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        rigid.CreateRigidBodyEnabledAttr(True)
        phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
        phys.CreateSleepThresholdAttr(0.)
        phys.CreateAngularDampingAttr(.02)
        PhysxSchema.PhysxContactReportAPI.Apply(body.GetPrim()).CreateThresholdAttr(0.)
        if part == "torso":
            # The pelvis is held by the standing lower body in this upper-body task.
            centre = np.array([0.,0.,1.03])
            shape = capsule(shape_root, "Trunk", np.array([0.,0.,.78]), np.array([0.,0.,1.38]), .102)
            mass, inertia = 32., [2.5,2.,1.3]
            g,d,cap = 0.,0.,0.
            j = UsdPhysics.FixedJoint.Define(stage, "/World/Pins/"+actor+"_stance")
            j.CreateBody1Rel().SetTargets([body.GetPath()])
            j.CreateLocalPos0Attr(coord(start[i,:3,3]))
            j.CreateLocalRot0Attr(quat(start[i,:3,:3]))
        elif part == "head":
            centre = np.array([0., -.005, .105])
            shape = sphere(shape_root,centre,.083)
            mass, inertia, g, d, cap = 4., [.039,.037,.028], 43., 1.3, 14.
        else:
            side, limb = part.split("_")
            if limb == "hand":
                centre = local(r, palm[f"{actor}/{side}"]-pos)
                shape = sphere(shape_root, centre, .026 if actor == "Jack" else .025)
                mass, inertia, g, d, cap = .40, [.0025,.0028,.0016], 6., .075, 4.
            else:
                next_part = "forearm" if limb == "upperarm" else "hand"
                tip = local(r, rest[ids[f"{actor}/{side}_{next_part}"],:3,3]-pos)
                centre = tip*.46
                shape = capsule(shape_root, "Sleeve", np.zeros(3), tip, .044 if limb=="upperarm" else .039)
                if limb == "upperarm":
                    mass, inertia = 1.65, [.015,.015,.005]
                    g,d,cap = (103.,2.6,42.) if actor=="Rose" else (390.,4.8,65.)
                    if actor == "Rose" and args.approach == "across":
                        g,d = 175.,3.4
                else:
                    mass, inertia = 1.1, [.009,.009,.003]
                    g,d,cap = (33.,.78,20.) if actor=="Rose" else (100.,1.35,32.)
                    if actor == "Rose" and args.approach == "across":
                        g,d = 44.,.85
        shape.CreateDisplayColorAttr([(0.75,.35,.27) if actor=="Rose" else (.22,.45,.72)])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        collider = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        collider.CreateContactOffsetAttr(.0025)
        collider.CreateRestOffsetAttr(0.)
        ma = UsdPhysics.MassAPI.Apply(body.GetPrim())
        ma.CreateMassAttr(mass)
        ma.CreateCenterOfMassAttr(coord(centre))
        ma.CreateDiagonalInertiaAttr(coord(inertia))
        masses[i], gains[i], damping[i], limits[i] = mass,g,d,cap

    for child,parent in parents.items():
        joint = UsdPhysics.SphericalJoint.Define(stage, "/World/Joints/"+names[child].replace("/","_"))
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[parent])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[child])])
        offset = local(rest[parent,:3,:3], rest[child,:3,3]-rest[parent,:3,3])
        joint.CreateLocalPos0Attr(coord(offset))
        joint.CreateLocalPos1Attr(coord([0,0,0]))
        pivots[child] = offset
    # Suppress same-actor contacts. Contacts between the two actors stay enabled.
    # The control excludes only Jack's palm proxy with Rose's corresponding sleeve.
    supports = [(ids[f"Jack/{side}_hand"], ids[f"Rose/{side}_forearm"]) for side in SIDES]
    for i,path in enumerate(paths):
        filtered = [paths[j] for j in range(i+1,n) if names[j].split("/")[0]==names[i].split("/")[0]]
        if args.no_support:
            filtered += [paths[j] for k,j in supports if i==k]
        if filtered:
            api=UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(path))
            api.CreateFilteredPairsRel().SetTargets(filtered)
    stage.GetRootLayer().Export(str(output/"actor-rig.usda"))
    steps = int(round(times[-1]*HZ))+1
    st = np.arange(steps)/HZ
    desired = np.stack([Slerp(times, Rotation.from_matrix(target[:,i,:3,:3]))(st).as_matrix() for i in range(n)], axis=1)
    child, parent = map(np.array, zip(*parents.items()))
    desired_rel = desired[:, parent].transpose(0,1,3,2) @ desired[:, child]
    delta = desired_rel[1:] @ desired_rel[:-1].transpose(0,1,3,2)
    relvel = Rotation.from_matrix(delta.reshape(-1,3,3)).as_rotvec().reshape(steps-1,-1,3)*HZ
    relvel = np.concatenate([relvel[:1],relvel])
    k = np.array([gains[c] for c in child])[:,None]
    d = np.array([damping[c] for c in child])[:,None]
    cap = np.array([limits[c] for c in child])[:,None]
    corner = np.array([pivots[c] for c in child])
    ips = {p:i for i,p in enumerate(paths)}
    support_keys = [tuple(sorted(pair)) for pair in supports]
    contacts = np.zeros((len(times),2))
    min_separation = np.zeros((len(times),2))
    phase = [-1]
    all_impulse = {}
    upward_impulse = np.zeros_like(contacts)
    path_cache = {}
    def decode(handle):
        if handle not in path_cache:
            path_cache[handle]=str(PhysicsSchemaTools.intToSdfPath(handle))
        return path_cache[handle]
    def contact(headers, data):
        if phase[0]<0:
            return
        frame = min(len(times)-1,phase[0]//STRIDE)
        for item in headers:
            a,b = ips.get(decode(item.actor0)),ips.get(decode(item.actor1))
            if a is None or b is None:
                continue
            pair = tuple(sorted((a,b)))
            for p in data[item.contact_data_offset:item.contact_data_offset+item.num_contact_data]:
                v = p.impulse
                vector = np.array([v.x,v.y,v.z]) if hasattr(v,"x") else np.asarray(v)
                impulse = np.linalg.norm(vector)
                key = names[pair[0]] + " + " + names[pair[1]]
                all_impulse[key] = all_impulse.get(key,0.) + float(impulse)
                if pair in support_keys:
                    side = support_keys.index(pair)
                    contacts[frame,side] += impulse
                    # PhysX contact normals point from actor1 towards actor0.
                    # Orient the reported impulse onto the supported sleeve.
                    vec = p.normal
                    normal = np.array([vec.x,vec.y,vec.z]) if hasattr(vec,"x") else np.asarray(vec)
                    signed = vector * np.sign(np.dot(vector,normal)) if vector.shape==(3,) else normal*impulse
                    upward_impulse[frame,side] += signed[2]*(1 if a==supports[side][1] else -1)
                    min_separation[frame,side] = min(min_separation[frame,side],float(p.separation))
    subscription = omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact)
    world.reset()
    sim = tensors.create_simulation_view("numpy")
    sim.set_subspace_roots("/")
    bodies = sim.create_rigid_body_view("/World/Cast/*")
    order = np.array([list(bodies.prim_paths).index(p) for p in paths])
    inverse = np.argsort(order)
    indices = np.arange(n,dtype=np.uint32)
    assert bodies.count==n
    zero = np.zeros((n,3),dtype="f4")
    frames, gaps, speeds, torques = [],[],[],[]
    for tick in range(-HZ//2,steps):
        phase[0]=tick
        i=max(tick,0)
        state=bodies.get_transforms()[order]
        omega=bodies.get_velocities()[order,3:]
        r=Rotation.from_quat(state[:,3:]).as_matrix()
        actual_rel=r[parent].transpose(0,2,1)@r[child]
        err=Rotation.from_matrix(desired_rel[i]@actual_rel.transpose(0,2,1)).as_rotvec()
        want_omega = relvel[i] if tick>0 else 0.
        rel_omega=np.einsum("nij,nj->ni",r[parent].transpose(0,2,1),omega[child]-omega[parent])
        effort=k*err+d*(want_omega-rel_omega)
        effort*=np.minimum(1.,cap/np.maximum(1e-10,np.linalg.norm(effort,axis=1,keepdims=True)))
        moment=np.einsum("nij,nj->ni",r[parent],effort)
        torque=np.zeros((n,3));np.add.at(torque,child,moment);np.add.at(torque,parent,-moment)
        bodies.apply_forces_and_torques_at_position(zero,np.ascontiguousarray(torque[inverse],dtype="f4"),None,indices,True)
        world.step(render=False)
        if tick>=0 and tick%STRIDE==0:
            tr=bodies.get_transforms()[order].astype(float)
            mat=np.tile(np.eye(4),(n,1,1));mat[:,:3,:3]=Rotation.from_quat(tr[:,3:]).as_matrix();mat[:,:3,3]=tr[:,:3]
            offset=np.einsum("nij,nj->ni",mat[parent,:3,:3],corner)
            gaps.append(float(np.linalg.norm(mat[parent,:3,3]+offset-mat[child,:3,3],axis=1).max()))
            frames.append(mat)
            speeds.append(float(np.max(np.linalg.norm(omega,axis=1))))
            torques.append(effort.copy())
    frames=np.array(frames)
    assert frames.shape==target.shape and np.isfinite(frames).all()
    state=output/"motion.npz"
    np.savez_compressed(state,names=names,world_m=frames,reference_world_m=rest,time_s=times,
                        target_world_m=target,contact_impulse_ns=contacts,upward_sleeve_impulse_ns=upward_impulse,
                        contact_min_separation_m=min_separation,
                        joint_names=[names[c] for c in child],actuator_torque_nm=torques)
    lift = {a+"/"+s: float(frames[-1,ids[f"{a}/{s}_hand"],2,3]-frames[0,ids[f"{a}/{s}_hand"],2,3])
            for a in ACTORS for s in SIDES}
    error = np.linalg.norm(frames[:,:, :3,3]-target[:,:, :3,3],axis=2)
    result=dict(engine="Isaac Sim 5.1.0 / CPU PhysX TGS",approach=args.approach,hz=HZ,fps=FPS,frames=len(times),
        gravity_m_s2=9.81,gravity_compensation=False,dynamic_bodies=n,ball_joints=len(parents),fixed_stance_pins=2,
        control="pairwise equal and opposite torque PD; position written only when authoring the initial USD",
        shape_model="standing lower-body support, trunk/head and left/right upper-arm/forearm/hand rigid proxies; palms use pad spheres",
        condition="palm contacts disabled" if args.no_support else "palm contacts enabled",
        maximum_joint_pivot_gap_m=max(gaps),max_angular_speed_rad_s=max(speeds),
        final_wrist_lift_m=lift,mean_node_origin_target_distance_m=float(error.mean()),
        per_side_palm_impulse_ns=contacts.sum(axis=0).tolist(),contact_frames=(contacts>0).sum(axis=0).tolist(),
        deepest_support_proxy_penetration_m=(-min_separation.min(axis=0)).tolist(),
        last_24_frames_mean_palm_force_magnitude_N=(contacts[-25:-1].mean(axis=0)*FPS).tolist(),
        last_24_frames_upward_force_on_rose_N=(upward_impulse[-25:-1].mean(axis=0)*FPS).tolist(),
        impulse_by_pair_ns=all_impulse)
    (output/"physics.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    print(json.dumps(result,indent=2),flush=True)
    return subscription


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--no-support",action="store_true")
    parser.add_argument("--approach",choices=("outside","across"),default="outside",
                        help="The outside reach is the final choreography. Across reconstructs the rejected initial reach and gains.")
    args=parser.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,width=128,height=128))
    try:
        subscription=run(args)
    finally:
        app.close()
