"""Couple the Blender jewel and its 84 settings to native Isaac Sim 5.1 PhysX water.

Run with Isaac Sim Python, the repository's real2sim/src on PYTHONPATH, and
the Blender rest-pose JSON. The optional --asset supplies the original USD
visuals. A sibling native_fluid.py is also supported for isolated deployment.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import traceback

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rest", type=Path, required=True)
parser.add_argument("--asset", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--spacing", type=float, default=.0027)
parser.add_argument("--seconds", type=float, default=1.2)
parser.add_argument("--settle", type=float, default=2.4)
parser.add_argument("--empty-control", action="store_true", help="Keep the jewelry suspended above the tank for the matched control.")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False, "physics_gpu": 0, "active_gpu": 0,
                     "disable_viewport_updates": True})

import carb
import omni.physx
from isaacsim.core.api import World
from isaacsim.core.version import get_version
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics
from scipy.ndimage import gaussian_filter, binary_propagation
from scipy.spatial.transform import Rotation

try:
    from calibrated_scene_reconstruction.sim.native_fluid import NativeFluid
except ModuleNotFoundError:
    from native_fluid import NativeFluid


def gfq(rotation):
    x, y, z, w = rotation.as_quat()
    return Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z)))


def vec3(v):
    return Gf.Vec3f(*map(float, v))


def native_collision(shape, offset, proxy=True):
    prim = shape.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
    api.CreateContactOffsetAttr(offset)
    api.CreateRestOffsetAttr(0.)
    if proxy:
        shape.CreatePurposeAttr(UsdGeom.Tokens.guide)


def physical_box(stage, path, center, size, offset=.00035):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    cube.AddScaleOp().Set(vec3(size))
    native_collision(cube, offset)
    return cube


def half_heart(stage, path, sign):
    # Separate convex lobes preserve the top cleft of the setting.
    outline = [(0., -.0185), (.009, -.0085), (.0168, .0005), (.0181, .0072),
               (.0162, .0128), (.0117, .0158), (.0065, .016), (0., .011)]
    coords = np.array([(x * sign, z) for x, z in outline])
    n = len(coords)
    rings = [np.array([(x*.72, -.0053, z*.71) for x,z in coords]),
             np.array([(x, -.0015, z) for x,z in coords]),
             np.array([(x*.82, .0034, z*.82) for x,z in coords])]
    faces = [list(range(n-1, -1, -1)), list(range(2*n, 3*n))]
    for k in range(2):
        for i in range(n):
            j = (i+1)%n
            faces.append([k*n+i, k*n+j, (k+1)*n+j, (k+1)*n+i])
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([vec3(v) for v in np.vstack(rings)])
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr("none")
    native_collision(mesh, .0004)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")


def water_skin(points, xs, ys, z0):
    # Height of the liquid region connected to the lower part of the slab.
    # Disconnected spray is excluded. The same reconstruction is used on every frame.
    d = xs[1] - xs[0]
    e = ys[1] - ys[0]
    dz = .0022
    bottom = z0 - .027
    nz = 38
    selected = points[(points[:,2] > bottom) & (points[:,2] < bottom + nz*dz)]
    ix = np.floor((selected[:,0]-xs[0]+.5*d)/d).astype(int)
    iy = np.floor((selected[:,1]-ys[0]+.5*e)/e).astype(int)
    iz = np.floor((selected[:,2]-bottom)/dz).astype(int)
    ok = (ix>=0)&(ix<len(xs))&(iy>=0)&(iy<len(ys))&(iz>=0)&(iz<nz)
    idx = (iy[ok]*len(xs)+ix[ok])*nz+iz[ok]
    volume = np.bincount(idx, minlength=len(ys)*len(xs)*nz).reshape(len(ys),len(xs),nz).astype(np.float32)
    density = gaussian_filter(volume, (.8,.8,.95), mode='nearest')
    occupancy = density > max(.09, .4 * float(np.median(density[:,:,3:7])))
    connected_seed = np.zeros_like(occupancy)
    connected_seed[:,:,0] = occupancy[:,:,0]
    connected = binary_propagation(connected_seed, mask=occupancy)
    count = np.where(connected, np.arange(nz)[None,None,:]+1, 0).max(axis=2)
    lower = np.maximum(0, count-1)
    upper = np.minimum(nz-1, count)
    lo = np.take_along_axis(density, lower[:,:,None], axis=2)[:,:,0]
    hi = np.take_along_axis(density, upper[:,:,None], axis=2)[:,:,0]
    cutoff = max(.09, .4 * float(np.median(density[:,:,3:7])))
    fraction = np.clip((lo-cutoff)/np.maximum(lo-hi,1e-6), 0., 1.)
    height = bottom + (lower + .5 + fraction)*dz
    missing = count == 0
    if missing.any():
        from scipy.ndimage import distance_transform_edt
        nearest = distance_transform_edt(missing, return_distances=False, return_indices=True)
        height[missing] = height[tuple(nearest[:,missing])]
    return gaussian_filter(height, .5).astype(np.float32)


def source_nodes(stage, names):
    if args.asset is None:
        return [UsdGeom.Xform.Define(stage, '/World/Jewelry/' + n).GetPrim() for n in names]
    source = Usd.Stage.Open(str(args.asset.resolve()))
    if source is None or not np.isclose(UsdGeom.GetStageMetersPerUnit(source), 1.):
        raise ValueError('Expected a Blender source USD in meters')
    if UsdGeom.GetStageUpAxis(source) != UsdGeom.Tokens.z:
        raise ValueError('Expected a Z-up Blender USD')
    stage.GetRootLayer().subLayerPaths.append(str(args.asset.resolve()))
    mapped = {}
    for prim in stage.Traverse():
        name = prim.GetName()
        if name in names:
            if name in mapped:
                raise ValueError(f'Ambiguous visual body {name}')
            mapped[name] = prim
    if set(mapped) != set(names):
        raise ValueError('Missing visual USD body roots: ' + str(sorted(set(names)-set(mapped))[:8]))
    cache = UsdGeom.XformCache()
    for node in mapped.values():
        ancestor = np.asarray(cache.GetParentToWorldTransform(node)).T
        if not np.allclose(ancestor, np.eye(4), atol=1e-5):
            raise ValueError(f'Visual root has transformed parent {node.GetPath()}: {ancestor}')
    return [mapped[n] for n in names]


def make_body(stage, node, name, index):
    path = str(node.GetPath())
    xf = UsdGeom.Xformable(node)
    # Override imported xformOpOrder and use dedicated ops. Source meshes remain children.
    xf.ClearXformOpOrder()
    translate = xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble, 'sim')
    orient = xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat, 'sim')
    rigid = UsdPhysics.RigidBodyAPI.Apply(node)
    rigid.CreateKinematicEnabledAttr(False)
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(node)
    rb.CreateDisableGravityAttr(False)
    rb.CreateSolverPositionIterationCountAttr(32)
    rb.CreateSolverVelocityIterationCountAttr(8)
    rb.CreateLinearDampingAttr(0.)
    rb.CreateAngularDampingAttr(.035)
    rb.CreateSleepThresholdAttr(0.)
    mass = UsdPhysics.MassAPI.Apply(node)
    mass.CreateMassAttr(.018 if index == 0 else (.00056 if index==42 else .00033))
    if index==0:
        half_heart(stage, path+'/SimulationLobeL', -1)
        half_heart(stage, path+'/SimulationLobeR', 1)
        # Two side rails and a crown enclose the bail opening.
        physical_box(stage, path+'/SimulationBailL', (-.0021, 0., .0184), (.0014,.002,.0082))
        physical_box(stage, path+'/SimulationBailR', (.0021, 0., .0184), (.0014,.002,.0082))
        physical_box(stage, path+'/SimulationBailCrown', (0., 0., .0223), (.0052,.002,.0014))
    else:
        physical_box(stage, path+'/SimulationSetting', (0.,0.,0.), (.00415,.00235,.00455), .00025)
    return translate, orient


def make_joint(stage, idx, i, j, anchor, p0, r0, paths):
    # Anchor frames coincide in world space at release, also for the curved top links.
    local_a = r0[i].inv().apply(anchor - p0[i])
    local_b = r0[j].inv().apply(anchor - p0[j])
    q_a = Rotation.identity()
    q_b = r0[j].inv() * r0[i]
    joint = UsdPhysics.Joint.Define(stage, f'/World/NecklaceJoints/Hinge_{idx:03}')
    joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[i])])
    joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[j])])
    joint.CreateLocalPos0Attr(vec3(local_a))
    joint.CreateLocalPos1Attr(vec3(local_b))
    joint.CreateLocalRot0Attr(gfq(q_a))
    joint.CreateLocalRot1Attr(gfq(q_b))
    joint.CreateCollisionEnabledAttr(False)
    for axis in ['transX','transY','transZ']:
        api = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
        api.CreateLowAttr(1.)
        api.CreateHighAttr(-1.)
    for axis, angle in [('rotX',58),('rotY',58),('rotZ',38)]:
        api = UsdPhysics.LimitAPI.Apply(joint.GetPrim(), axis)
        freedom = 82 if i == 0 or j == 0 else angle
        api.CreateLowAttr(-freedom)
        api.CreateHighAttr(freedom)
    return i, j, local_a, local_b


def run():
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    rest = json.loads(args.rest.read_text(encoding='utf-8-sig'))
    names = ['Pendant']+[f'Link_{i:03d}' for i in range(84)]
    if rest['names'] != names:
        raise ValueError('Expected ordered named pendant and 84 independent settings')
    matrices = np.array(rest['matrix_world'], dtype=float)
    p0 = matrices[:,:3,3]
    r0 = Rotation.from_matrix(matrices[:,:3,:3])
    dt, stride = 1/480, 4
    world = World(physics_dt=dt, rendering_dt=1/30, stage_units_in_meters=1., backend='numpy', device='cpu')
    stage = world.stage
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    carb.settings.get_settings().set_bool('/physics/updateToUsd', True)
    carb.settings.get_settings().set_bool('/physics/updateParticlesToUsd', True)
    scene = UsdPhysics.Scene.Define(stage, '/physicsScene')
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1))
    scene.CreateGravityMagnitudeAttr(9.81)
    scene_api = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    scene_api.CreateEnableGPUDynamicsAttr(True)
    scene_api.CreateBroadphaseTypeAttr('GPU')
    scene_api.CreateSolverTypeAttr('TGS')
    scene_api.CreateMinPositionIterationCountAttr(16)
    scene_api.CreateMinVelocityIterationCountAttr(4)
    nodes = source_nodes(stage, names)
    paths = [str(n.GetPath()) for n in nodes]
    ops = [make_body(stage,n,name,i) for i,(n,name) in enumerate(zip(nodes,names))]
    anchors = np.array(rest['joint_world_m'])
    attachment = p0[0] + r0[0].apply(rest.get('pendant_attachment_local_m', [0.,0.,.022]))
    graph = [make_joint(stage, i-1, i,i+1,anchors[i],p0,r0,paths) for i in range(1,84)]
    graph.append(make_joint(stage,83,0,1,attachment,p0,r0,paths))
    graph.append(make_joint(stage,84,84,0,attachment,p0,r0,paths))
    UsdPhysics.FilteredPairsAPI.Apply(nodes[1]).CreateFilteredPairsRel().AddTarget(nodes[-1].GetPath())
    hx, hy, floor = .115, .088, -.22
    physical_box(stage,'/World/Tank/Floor',(0.,0.,floor-.005),(2*hx+.02,2*hy+.02,.01))
    wall_height=.65
    for sign, side in [(-1,'Minus'),(1,'Plus')]:
        physical_box(stage,'/World/Tank/X'+side,(sign*(hx+.005),0.,floor+wall_height/2),(.01,2*hy+.02,wall_height))
        physical_box(stage,'/World/Tank/Y'+side,(0.,sign*(hy+.005),floor+wall_height/2),(2*hx+.02,.01,wall_height))
    spacing = args.spacing
    xs0 = np.arange(-hx+.004, hx-.003, spacing)
    ys0 = np.arange(-hy+.004, hy-.003, spacing)
    zs0 = np.arange(floor+.004, floor+.320, spacing)
    points = np.stack(np.meshgrid(xs0,ys0,zs0,indexing='ij'),-1).reshape(-1,3)
    material = dict(basis='Uncalibrated synthetic water and replica for free-entry motion', spacing_m=spacing,
                    density_kg_m3=1000., iterations=16, max_velocity_m_s=7., max_depenetration_velocity_m_s=3.,
                    pbd=dict(friction=.05,cohesion=.01,viscosity=.001,surface_tension=0.,adhesion=0.,damping=0.),
                    isosurface=False)
    fluid = NativeFluid(stage, '/World/Water', '/physicsScene', points, material)
    print('NECKLACE fluid ready', len(points), 'asset=', args.asset, flush=True)

    tilt = Rotation.from_euler('xyz', [24., -11., 5.], degrees=True)
    desired_q = tilt * r0
    offsets = tilt.apply(p0-p0[0])
    def place(origin):
        for (tr,rot), p, q in zip(ops, offsets+origin, desired_q):
            tr.Set(Gf.Vec3d(*map(float,p)))
            rot.Set(gfq(q))
    # The complete dynamic assembly is already in its release pose above the initial
    # seed. Settling and release use identical sets of dynamic actors, joints and solver iterations.
    release_origin = np.array([-.006,-.002,.145])
    place(release_origin)
    # A physical release rack carries the chain and pendant during stabilization.
    # All jewelry remains dynamic, under gravity, with live neighbor joints.
    # Opening only these world-to-body clamps leaves the chain and water intact.
    clamps=[]
    for i,(path,p,q) in enumerate(zip(paths,offsets+release_origin,desired_q)):
        clamp=UsdPhysics.FixedJoint.Define(stage,f'/World/ReleaseRack/Clamp_{i:03}')
        clamp.CreateBody1Rel().SetTargets([Sdf.Path(path)])
        clamp.CreateLocalPos0Attr(vec3(p)); clamp.CreateLocalPos1Attr(vec3([0,0,0]))
        clamp.CreateLocalRot0Attr(gfq(q)); clamp.CreateLocalRot1Attr(gfq(Rotation.identity()))
        clamp.CreateJointEnabledAttr(True)
        clamps.append(clamp)
    world.reset()
    def particle_xyz():
        # The reference implementation explicitly requests PhysX-to-USD synchronization.
        omni.physx.get_physx_interface().update_transformations(False,True,True,False)
        sim = fluid.pset.GetSimulationPointsAttr()
        points_attr = sim if sim.HasAuthoredValue() else fluid.particles.GetPointsAttr()
        return np.asarray(points_attr.Get(),dtype=np.float32).reshape(-1,3)
    settled_heights=[]
    for i in range(round(args.settle/dt)):
        world.step(render=False)
        if (i+1) % 96 == 0:
            cloud=particle_xyz()
            center=cloud[(abs(cloud[:,0])<.06)&(abs(cloud[:,1])<.045)]
            settled_heights.append(float(np.quantile(center[:,2],.995)))
    baseline = float(np.median(settled_heights[-3:]))
    if not args.empty_control:
        for clamp in clamps:
            clamp.GetJointEnabledAttr().Set(False)
    # Save a loadable dynamic stage at release, including the actual settled water.
    stage_target = out / 'necklace-physics.usdc'
    stage.GetRootLayer().Export(str(stage_target))
    if args.asset:
        layer = Sdf.Layer.FindOrOpen(str(stage_target))
        resolved_asset = str(args.asset.resolve())
        layer.subLayerPaths = [os.path.relpath(resolved_asset,out) if p==resolved_asset else p for p in layer.subLayerPaths]
        layer.Save()
    xs = np.linspace(-hx+.0025,hx-.0025,97,dtype=np.float32)
    ys = np.linspace(-hy+.0025,hy-.0025,75,dtype=np.float32)
    xyz, quat, heights, times, gap_max, floor_min = [],[],[],[],[],[]
    domain_escape = []
    segments = [(a,b) for a,b,_,_ in graph]
    first = np.array([a for a,b in segments])
    second = np.array([b for a,b in segments])
    anchor_a = np.array([a for i,j,a,b in graph])
    anchor_b = np.array([b for i,j,a,b in graph])
    def sample(t):
        cloud=particle_xyz()
        cache=UsdGeom.XformCache()
        mats=[cache.GetLocalToWorldTransform(n) for n in nodes]
        p=np.array([list(m.ExtractTranslation()) for m in mats])
        qq=[m.ExtractRotationQuat() for m in mats]
        q=np.array([[*a.GetImaginary(),a.GetReal()] for a in qq])
        if quat:
            q[np.sum(quat[-1]*q,axis=1)<0]*=-1
        rot=Rotation.from_quat(q)
        gap=np.linalg.norm(p[first]+rot[first].apply(anchor_a)-p[second]-rot[second].apply(anchor_b),axis=1)
        gap_max.append(float(gap.max()))
        floor_min.append(float(np.min(p[:,2]-floor)))
        if len(cloud)!=len(points) or not np.isfinite(cloud).all():
            raise ValueError('Native fluid particle count/finite-state failure')
        escaped=(abs(cloud[:,0])>hx+.005)|(abs(cloud[:,1])>hy+.005)|(cloud[:,2]<floor-.005)
        domain_escape.append(float(escaped.mean()))
        xyz.append(p.astype(np.float32)); quat.append(q.astype(np.float32)); times.append(t)
        heights.append(water_skin(cloud,xs,ys,baseline))
    sample(0.)
    held_drift=float(np.max(np.linalg.norm(xyz[0]-(offsets+release_origin),axis=1)))
    if held_drift>.001:
        raise ValueError(f'Unforced drift before release {held_drift} m')
    print('NECKLACE release', baseline, 'initial anchor gap', gap_max[-1], flush=True)
    for step in range(1,round(args.seconds/dt)+1):
        world.step(render=False)
        if step%stride==0:
            sample(step*dt)
        if step%120==0:
            print('NECKLACE native time', round(step*dt,3), 'maxgap', gap_max[-1], flush=True)
    arr=np.array(xyz); water=np.stack(heights); qarr=np.array(quat)
    initial_level=float(np.median(water[0]))
    core=(abs(xs[None,:])<.055)&(abs(ys[:,None])<.055)
    release_depth=arr[:,0,2]-initial_level
    first_sub=np.flatnonzero(release_depth<0)
    last_sub=np.flatnonzero(arr[:,:,2].max(axis=1)<initial_level)
    peak_local=float(np.quantile(np.max(water[:,core]-water[0,core],axis=0),.99))
    report=dict(isaac_sim=get_version()[0],solver='GPU PhysX PBD + 85 dynamic rigid bodies + 85 D6 joints; single timeline',
                source_usd=(str(args.asset.name) if args.asset else None), geometry_looks_bound=bool(args.asset),
                water_representation='surface_z_m is a connected single-valued reconstruction of the sampled native fluid particles, disconnected droplets excluded',
                gpu_water_particle_count=len(points), water_particle_spacing_m=spacing, water_material=material,
                water_z_m=initial_level, floor_z_m=floor, settling_s=args.settle, control_surface_samples_m=settled_heights,
                held_pose_max_drift_m=held_drift, empty_tank_control=args.empty_control,
                full_tank_median_surface_excursion_m=float(np.ptp(np.median(water,axis=(1,2)))),
                physics_dt_s=dt, cache_hz=1/(stride*dt), duration_s=times[-1],
                hypothesized_pendant_mass_kg=.018,hypothesized_normal_link_mass_kg=.00033,hypothesized_clasp_link_mass_kg=.00056,
                global_tilt_xyz_deg=[24.,-11.,5.], solver_release_velocity_m_s=[0.,0.,0.],
                pendant_center_first_submerged_s=(times[first_sub[0]] if len(first_sub) else None),
                all_body_centers_submerged_s=(times[last_sub[0]] if len(last_sub) else None),
                max_joint_anchor_gap_m=max(gap_max), minimum_body_origin_floor_clearance_m=min(floor_min),
                max_escaped_particle_fraction=max(domain_escape), peak_local_surface_rise_p99_m=peak_local,
                rest_sha256=hashlib.sha256(args.rest.read_bytes()).hexdigest(),
                finite=bool(np.isfinite(arr).all() and np.isfinite(qarr).all() and np.isfinite(water).all()))
    np.savez_compressed(out/'motion.npz', names=np.array(names),time_s=np.array(times),xyz_m=arr,quat_xyzw=qarr,
        water_z_m=initial_level, surface_x_m=xs,surface_y_m=ys,surface_z_m=water, floor_z_m=floor,
        tank_half_xy_m=np.array([hx,hy]), joint_max_gap_m=gap_max, stage_body_paths=np.array(paths))
    (out/'physics-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('NECKLACE_REPORT',json.dumps(report),flush=True)
    if not report['finite'] or max(gap_max)>.002 or (not args.empty_control and len(first_sub)==0) or max(domain_escape)>.002:
        raise ValueError('Native QA threshold failed, inspect physics-report.json')


try:
    run()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
