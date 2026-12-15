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
import sys
import zipfile
import io

import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'review'))
from sealed_coupling import Coupling, author as author_water_skins
from sealed_boundary import planes,Ledger
SOURCE=HERE.parent.parent/'v2'/'physics'
sys.path.insert(0,str(SOURCE/'pipeline_src'))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--rest", type=Path, required=True)
parser.add_argument("--asset", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--spacing", type=float, default=.0027)
parser.add_argument("--seconds", type=float, default=1.2)
parser.add_argument("--settle", type=float, default=2.4)
parser.add_argument("--empty-control", action="store_true", help="Keep the jewelry suspended above the tank for the matched control.")
parser.add_argument("--dry", action="store_true")
parser.add_argument("--bare-pendant", action="store_true", help="Keep all unconnected links on the release rack.")
parser.add_argument("--grid", action="store_true")
parser.add_argument("--pitch-deg",type=float,default=24.)
parser.add_argument("--calibration",type=Path,default=HERE/'water_calibration.json')
parser.add_argument("--solid-envelope",action="store_true",help="Add complete setting hulls for solid contacts, including non-neighbor self-collision.")
parser.add_argument("--support-clearance",type=float,default=0.,help="Solid-support rest offset (m); positive values also enclose all measured CAD vertices.")
parser.add_argument("--separate-fork",action="store_true",help="Place the end eyes on the two sides of the authored metal suspension ring.")
parser.add_argument("--local-support",action="store_true",help="Fit bounded-error convex guards to each setting and split the pendant into four regions.")
parser.add_argument("--static-release",action="store_true",help="Hold the CAD-clear mount kinematically during fluid equilibration, then release the connected bodies once from rest.")
parser.add_argument("--live-rack-release",action="store_true",help="Use the CAD-clear wider mount with 85 dynamic simulated bodies throughout water equilibration.")
parser.add_argument("--bed-material",action="store_true",help="Author and bind wet frosted acrylic and jewelry contact coefficients.")
parser.add_argument("--hold-duration",type=float,default=0.,help="Stop after a validated surface displacement window, in physical seconds, with a one-second tail.")
parser.add_argument("--pilot",action="store_true",help="Measure the empty full-size deep water column at unit particle mass scale.")
parser.add_argument("--quiet-track",type=Path,help="Sample underwater density along the wet reference path in an empty tank.")
parser.add_argument("--column",action="store_true",help="Narrow native hydrostatic prior at the same depth and particle resolution.")
parser.add_argument("--preload-water",type=Path,help="Import a native preconditioned fluid state before physical equilibration.")
parser.add_argument("--conditioning",action="store_true",help="Save the actual stable unforced full-size native water state for both shot and control.")
parser.add_argument('--release-config',type=Path,required=True,help='Measured whole-asset static world release origin and reference footprint')
args = parser.parse_args()
if args.empty_control and args.quiet_track is not None and (args.quiet_track.parent/'stop-after-save.json').exists():
    print('Wet trajectory saved early; its automatic quiet sibling is not a completed-shot control',flush=True)
    raise SystemExit(0)

from isaacsim import SimulationApp

app = SimulationApp({"headless": True, "multi_gpu": False, "physics_gpu": 0, "active_gpu": 0,
                     "disable_viewport_updates": True})

import carb
import omni.physx
from isaacsim.core.api import World
from isaacsim.core.version import get_version
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.ndimage import gaussian_filter, binary_propagation
from scipy.spatial.transform import Rotation
from scipy.spatial import ConvexHull
from real2sim_harness.physx_mass_properties import author_mass_properties
materials=json.loads((SOURCE/'materials.json').read_text())['records']
geometry=np.load(SOURCE/'material_geometry.npz')


def measured_collider(stage,path,index):
    record=materials[index]
    template=record['template']
    tri=geometry[f'tri_{template}']
    slot=geometry[f'slot_{template}']
    surface=np.unique(tri[slot==(2 if index==0 else 1)].reshape(-1,3),axis=0)
    hull=ConvexHull(surface)
    mesh=UsdGeom.Mesh.Define(stage,path)
    mesh.CreatePointsAttr([vec3(v) for v in surface])
    mesh.CreateFaceVertexCountsAttr([3]*len(hull.simplices))
    mesh.CreateFaceVertexIndicesAttr(hull.simplices.reshape(-1).tolist())
    mesh.CreateSubdivisionSchemeAttr('none')
    native_collision(mesh,.00016)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
    UsdPhysics.MassAPI.Apply(mesh.GetPrim()).CreateDensityAttr(record['mass_kg']/record['volume_m3'])


def envelope_groups(stage,nodes,fluid):
    def group(name,objects):
        g=UsdPhysics.CollisionGroup.Define(stage,'/World/Filters/'+name)
        g.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets([Sdf.Path(p) for p in objects])
        return g
    aux,primary=[],[]
    reduced={}
    def support_mesh(root,name,verts,faces):
        mesh=UsdGeom.Mesh.Define(stage,root.GetPath().AppendChild(name))
        mesh.CreatePointsAttr([vec3(v) for v in verts]);mesh.CreateFaceVertexCountsAttr([3]*len(faces))
        mesh.CreateFaceVertexIndicesAttr(faces.reshape(-1).tolist())
        mesh.CreateSubdivisionSchemeAttr('none')
        native_collision(mesh,.00023+args.support_clearance)
        PhysxSchema.PhysxCollisionAPI(mesh.GetPrim()).GetRestOffsetAttr().Set(args.support_clearance)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr('convexHull')
        aux.append(str(mesh.GetPath()))
    for j,root in enumerate(nodes):
        primary.extend(str(c.GetPath()) for c in root.GetChildren() if c.HasAPI(UsdPhysics.CollisionAPI))
        ident=materials[j]['template']
        if args.local_support:
            if ident not in reduced:
                tris=geometry[f'tri_{ident}']
                mid=tris.mean(axis=1)
                labels=(np.where(mid[:,2]>.0184,3,np.where(mid[:,2]>.015,2,(mid[:,0]>0).astype(int)))
                          if j==0 else np.zeros(len(tris),int))
                parts=[]
                for k in np.unique(labels):
                    points=np.unique(tris[labels==k].reshape(-1,3),axis=0).astype('f8')
                    points=points[ConvexHull(points).vertices]
                    idx=list(np.unique(np.argmax(points@np.vstack((np.eye(3),-np.eye(3))).T,axis=0)))
                    for _ in range(len(idx),62):
                        h=ConvexHull(points[idx])
                        outside=(points@h.equations[:,:3].T+h.equations[:,3]).max(axis=1)
                        far=outside.argmax()
                        if outside[far]<.000003:break
                        idx.append(far)
                    vertices=points[idx]
                    h=ConvexHull(vertices);faces=h.simplices.copy()
                    faceverts=vertices[faces]
                    rev=np.einsum('ij,ij->i',np.cross(faceverts[:,1]-faceverts[:,0],faceverts[:,2]-faceverts[:,0]),h.equations[:,:3])<0
                    faces[rev]=faces[rev,::-1]
                    parts.append((vertices,faces))
                reduced[ident]=parts
            for k,(vertices,faces) in enumerate(reduced[ident]):
                support_mesh(root,f'TankOnlyOuterSetting{k}',vertices,faces)
            continue
        if ident not in reduced:
            points=np.unique(geometry[f'tri_{ident}'].reshape(-1,3),axis=0)
            # Exposed supports in a Fibonacci sphere plus the six axes; ≤62 vertices
            # so GPU cooking never exceeds the GPU convex-vertex limit.
            t=np.arange(56); phi=(3.-np.sqrt(5.))*np.pi*t
            z=1.-(t+.5)*2./len(t)
            dirs=np.vstack([np.column_stack((np.sqrt(1-z*z)*np.cos(phi),np.sqrt(1-z*z)*np.sin(phi),z)),np.eye(3),-np.eye(3)])
            vertices=points[np.unique(np.argmax(points@dirs.T,axis=0))]
            if args.support_clearance:
                # Homothetically enlarge the reduced hull just enough to enclose
                # every original CAD vertex. Additional rest skin is independent.
                h=ConvexHull(vertices)
                c=vertices.mean(0)
                n=h.equations[:,:3];d=-h.equations[:,3]-n@c
                s=np.max(((points-c)@n.T).max(axis=0)/d)
                vertices=c+max(1.,s)*(vertices-c)
            faces=ConvexHull(vertices).simplices.copy()
            meshcent=vertices.mean(0)
            faceverts=vertices[faces]
            reverse=np.einsum('ij,ij->i',np.cross(faceverts[:,1]-faceverts[:,0],faceverts[:,2]-faceverts[:,0]),faceverts[:,0]-meshcent)<0
            faces[reverse]=faces[reverse,::-1]
            reduced[ident]=vertices,faces
        verts,faces=reduced[ident]
        support_mesh(root,'TankOnlyOuterSetting',verts,faces)
    guard=group('TankOnlyJewelrySupports',aux)
    bodies=group('CrystalAndBailContacts',primary)
    # Neighbor collisions are separately suppressed by the native connected D6s.
    # Non-neighbor guard/guard contacts keep the true settings from interpenetrating.
    filtered=[bodies.GetPath()]
    if fluid:
        water=group('Liquid',[str(fluid.system_path),str(fluid.particles.GetPath())])
        filtered.append(water.GetPath())
    guard.CreateFilteredGroupsRel().SetTargets(filtered)


class FieldArchive:
    def __init__(self,out,kind,step,lo,hi):
        self.f=zipfile.ZipFile(out/(kind+'_grid.npz'),'w',compression=zipfile.ZIP_DEFLATED,compresslevel=1)
        self.edge=np.array(lo,dtype=np.float32)
        self.delta=step
        self.n=np.ceil((np.array(hi)-self.edge)/step-1e-5).astype(int)
        for i,name in enumerate(('x_m','y_m','z_m')):
            self.add(name,self.edge[i]+(np.arange(self.n[i])+.5)*step)
        self.times=[];self.origins=[]
    def add(self,name,data):
        f=io.BytesIO();np.save(f,np.asarray(data),allow_pickle=False)
        self.f.writestr(name+'.npy',f.getvalue())
    def sample(self,t,cloud,vel=None,additional_density=None,origin=None):
        edge=self.edge if origin is None else self.edge+origin
        if origin is not None:self.origins.append(np.array(origin,dtype=np.float32))
        coord=np.floor((cloud-edge)/self.delta).astype(np.int32)
        ok=np.all((coord>=0)&(coord<self.n),axis=1)
        ind=coord[ok]
        ids=ind[:,0]+self.n[0]*(ind[:,1]+self.n[1]*ind[:,2])
        count=np.bincount(ids,minlength=int(np.prod(self.n)))
        shape=tuple(self.n[::-1]); num=len(self.times); self.times.append(t)
        if additional_density is not None:
            if count.max()>255:raise ValueError('full-tank count overflow')
            additional_density.times.append(t)
            additional_density.add(f'density_counts_{num:04}',count.reshape(shape).astype('u1'))
        if vel is None:
            if count.max()>255:raise ValueError('density count overflow')
            self.add(f'density_counts_{num:04}',count.reshape(shape).astype('u1'))
        else:
            result=np.full((len(count),3),-32768,dtype='i2')
            for j in range(3):
                total=np.bincount(ids,weights=vel[ok,j],minlength=len(count))
                result[count>0,j]=np.rint(1000*total[count>0]/count[count>0]).clip(-32767,32767).astype('i2')
            field=result.reshape((*shape,3))
            self.add(f'velocity_mm_s_{num:04}',field)
            return field
    def close(self):
        self.add('time_s',self.times)
        if self.origins:self.add('origin_xyz_m',self.origins)
        self.f.close()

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
    if args.solid_envelope:
        rb.CreateEnableCCDAttr(True)
    measured=materials[index]
    author_mass_properties(node,dict(mass_kg=measured['mass_kg'],center_of_mass_m=measured['com_m'],
        inertia_kg_m2=measured['inertia_kg_m2'],source='Integrated authored faceted crystal and silver geometry, assumed material densities'))
    measured_collider(stage,path+'/CrystalCollision',index)
    if index==0:
        # Two side rails and a crown enclose the bail opening.
        physical_box(stage, path+'/SimulationBailL', (-.0021, 0., .0184), (.0014,.002,.0082))
        physical_box(stage, path+'/SimulationBailR', (.0021, 0., .0184), (.0014,.002,.0082))
        physical_box(stage, path+'/SimulationBailCrown', (0., 0., .0223), (.0052,.002,.0014))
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
    limit_deg=(20,42,18) if args.solid_envelope else (58,58,38)
    for axis, angle in zip(('rotX','rotY','rotZ'),limit_deg):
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
    if args.solid_envelope:
        scene_api.CreateEnableCCDAttr(True)
    scene_api.CreateBroadphaseTypeAttr('GPU')
    scene_api.CreateSolverTypeAttr('TGS')
    scene_api.CreateMinPositionIterationCountAttr(16)
    scene_api.CreateMinVelocityIterationCountAttr(4)
    nodes = source_nodes(stage, names)
    paths = [str(n.GetPath()) for n in nodes]
    ops = [make_body(stage,n,name,i) for i,(n,name) in enumerate(zip(nodes,names))]
    anchors = np.array(rest['joint_world_m'])
    attachment = p0[0] + r0[0].apply(rest.get('pendant_attachment_local_m', [0.,0.,.022]))
    fork=np.array([attachment,attachment])
    if args.separate_fork:
        # CAD upper suspension eye in author_necklace.py (width and height are
        # ellipse radii). Suspend each end-eye on a separate upper quadrant.
        pin_x=.00140 if args.static_release or args.live_rack_release else .001
        pin_z=.02136+.00149*np.sqrt(1-(pin_x/.00146)**2)
        fork=np.array([[-pin_x,.00036,pin_z],[pin_x,.00036,pin_z]])@r0[0].as_matrix().T+p0[0]
        local_eye_z=rest['pitch_m']/2-.00023
        old=np.array([p0[1]+r0[1].apply([0.,.00046,-local_eye_z]),
                      p0[-1]+r0[-1].apply([0.,.00046,local_eye_z])])
        # Smooth millimetric opening of the initial rack. Adjacent corrections
        # differ by at most ~0.04 mm; the native joints are never moved after release.
        u=(1-np.cos(np.linspace(0,np.pi,len(p0)-1)))/2
        adjust=(1-u[:,None])*(fork[0]-old[0])+u[:,None]*(fork[1]-old[1])
        p0[1:]+=adjust
        anchors[1:]+=(adjust[:-1]+adjust[1:])/2
    graph = [make_joint(stage, i-1, i,i+1,anchors[i],p0,r0,paths) for i in range(1,84)]
    graph.append(make_joint(stage,83,0,1,fork[0],p0,r0,paths))
    graph.append(make_joint(stage,84,84,0,fork[1],p0,r0,paths))
    if args.bare_pendant:
        for j in (83,84):
            UsdPhysics.Joint.Get(stage,f'/World/NecklaceJoints/Hinge_{j:03}').GetJointEnabledAttr().Set(False)
        # A bare object has no setting in its bail; held links cannot push
        # against it when the two pendant hinges are removed.
        UsdPhysics.FilteredPairsAPI.Apply(nodes[0]).CreateFilteredPairsRel().SetTargets([n.GetPath() for n in nodes[1:]])
    if not args.separate_fork:
        UsdPhysics.FilteredPairsAPI.Apply(nodes[1]).CreateFilteredPairsRel().AddTarget(nodes[-1].GetPath())
    hx,hy=(.045,.045) if args.column else (float(os.environ.get('WATER_HX','.145')),float(os.environ.get('WATER_HY','.260')))
    cal=args.calibration.resolve()
    shift=0. if args.pilot else json.loads(cal.read_text())['tank_vertical_offset_m']
    floor=-.898+shift
    wall_height=1.38
    if os.environ.get('WATER_TANK','planes')=='planes':
        planes(stage,hx,hy,floor,native_collision)
    else:
        physical_box(stage,'/World/Tank/Floor',(0.,0.,floor-.005),(2*hx+.02,2*hy+.02,.01))
        wall_height=1.38
        for sign, side in [(-1,'Minus'),(1,'Plus')]:
            physical_box(stage,'/World/Tank/X'+side,(sign*(hx+.005),0.,floor+wall_height/2),(.01,2*hy+.02,wall_height))
            physical_box(stage,'/World/Tank/Y'+side,(0.,sign*(hy+.005),floor+wall_height/2),(2*hx+.02,.01,wall_height))
    spacing = args.spacing
    lattice=spacing*.67354**(1/3)
    xs0=np.arange(-.145+.002,.145-.0015,lattice,dtype=np.float32)
    ys0=np.arange(-.260+.002,.260-.0015,lattice,dtype=np.float32)
    zs0=np.arange(-.898+.002,-.018,lattice,dtype=np.float32)+shift
    points=np.empty((len(xs0),len(ys0),len(zs0),3),dtype=np.float32)
    points[:,:,:,0]=xs0[:,None,None];points[:,:,:,1]=ys0[None,:,None];points[:,:,:,2]=zs0[None,None,:]
    points=points.reshape(-1,3)
    with np.load(args.preload_water) as preload:
        unshifted=preload['positions_m']
        cx,cy=(float(os.environ.get('WATER_CX','0')),float(os.environ.get('WATER_CY','0')))
        keep=(np.abs(unshifted[:,0]-cx)<hx+.00025)&(np.abs(unshifted[:,1]-cy)<hy+.00025)&(unshifted[:,2]>=-.898-.00025)
        print('TRUE INIT COUNT',len(unshifted),int(keep.sum()),flush=True)
    points=points[:int(keep.sum())]
    print('DEEP seeds',len(points),lattice,'range',float(zs0[0]),float(zs0[-1]),flush=True)
    material = dict(basis='Uncalibrated synthetic water and replica for free-entry motion', spacing_m=spacing,
                    density_kg_m3=1000., iterations=16, max_velocity_m_s=7., max_depenetration_velocity_m_s=3.,
                    pbd=dict(friction=.05,cohesion=.01,viscosity=.001,surface_tension=0.,adhesion=0.,damping=0.),
                    isosurface=False)
    if not args.pilot:
        material['solver_volume_calibration']={'evidence':str(cal),'sha256':hashlib.sha256(cal.read_bytes()).hexdigest()}
    fluid = None if args.dry else NativeFluid(stage, '/World/Water', '/physicsScene', points, material)
    if args.preload_water:
        with np.load(args.preload_water) as loaded:
            coords=loaded['positions_m'][keep].copy();coords[:,0]-=cx;coords[:,1]-=cy
            vel=loaded['velocity_m_s'][keep].copy()
        assert coords.shape==vel.shape==points.shape and np.isfinite(coords).all() and np.isfinite(vel).all()
        coords[:,2]+=shift
        fluid.particles.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(coords))
        simattr=fluid.pset.GetSimulationPointsAttr()
        if simattr.HasAuthoredValue():simattr.Set(Vt.Vec3fArray.FromNumpy(coords))
        fluid.particles.GetVelocitiesAttr().Set(Vt.Vec3fArray.FromNumpy(vel))
        del coords,vel
    if fluid:
        # Rigid/liquid separation is independent of the particle-particle fluid rest distance.
        # Slim faceted ornaments need a contact shell well below their own thickness.
        system=PhysxSchema.PhysxParticleSystem.Get(stage,fluid.system_path)
        system.CreateEnableCCDAttr(True)
        print('NATIVE PARTICLE CCD',system.GetEnableCCDAttr().Get(),flush=True)
        system.GetRestOffsetAttr().Set(.00020)
        system.GetContactOffsetAttr().Set(.00125)
    if args.solid_envelope:
        envelope_groups(stage,nodes,fluid)
    if args.bed_material:
        def contact_material(name,sta,dyn):
            mat=UsdShade.Material.Define(stage,'/World/ContactMaterials/'+name)
            m=UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
            m.CreateStaticFrictionAttr(sta)
            m.CreateDynamicFrictionAttr(dyn)
            m.CreateRestitutionAttr(.015)
            ph=PhysxSchema.PhysxMaterialAPI.Apply(mat.GetPrim())
            ph.CreateFrictionCombineModeAttr('average')
            ph.CreateRestitutionCombineModeAttr('average')
            return mat
        jewelry=contact_material('FacetedSettings',.46,.32)
        acrylic=contact_material('FrostedAcrylic',.60,.42)
        for node in nodes:
            for child in node.GetChildren():
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdShade.MaterialBindingAPI.Apply(child).Bind(jewelry,UsdShade.Tokens.weakerThanDescendants,'physics')
        for wall in stage.GetPrimAtPath('/World/Tank').GetChildren():
            UsdShade.MaterialBindingAPI.Apply(wall).Bind(acrylic,UsdShade.Tokens.weakerThanDescendants,'physics')
    print('NECKLACE fluid ready', len(points), 'asset=', args.asset, flush=True)

    tilt = Rotation.from_euler('xyz', [args.pitch_deg, -11., 5.], degrees=True)
    desired_q = tilt * r0
    offsets = tilt.apply(p0-p0[0])
    def place(origin):
        for (tr,rot), p, q in zip(ops, offsets+origin, desired_q):
            tr.Set(Gf.Vec3d(*map(float,p)))
            rot.Set(gfq(q))
    # The complete dynamic assembly is already in its release pose above the initial
    # seed. Settling and release use identical sets of dynamic actors, joints and solver iterations.
    release_origin = np.asarray(json.loads(args.release_config.read_text())['release_origin_world_m'],dtype=float)-[cx,cy,0.]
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
        clamp.CreateJointEnabledAttr(not args.static_release)
        clamps.append(clamp)
    tick=[-1];touches={};first_native={'bed':None,'wall':None};path_cache={};contact_token=None
    body_id={str(n.GetPath()):j for j,n in enumerate(nodes)}
    tank_names=['Floor','XMinus','XPlus','YMinus','YPlus']
    for j,n in enumerate(tank_names):body_id['/World/Tank/'+n]=85+j
    if args.grid:
        for node in nodes:
            PhysxSchema.PhysxContactReportAPI.Apply(node).CreateThresholdAttr(0.)
        def decode(raw):
            if raw not in path_cache:
                path_cache[raw]=str(PhysicsSchemaTools.intToSdfPath(raw))
            return path_cache[raw]
        def actor_index(raw,shape):
            path=decode(raw)
            if path in body_id:return body_id[path]
            return body_id.get(decode(shape),-1)
        def contact_report(headers,data):
            if tick[0]<0:return
            for h in headers:
                a,b=sorted((actor_index(h.actor0,h.collider0),actor_index(h.actor1,h.collider1)))
                if a<0 or b<0:continue
                impulse=0.;min_sep=0.
                for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                    v=data[k].impulse
                    if hasattr(v,'x'):mag=(v.x*v.x+v.y*v.y+v.z*v.z)**.5
                    else:mag=float(np.linalg.norm(v))
                    impulse+=mag
                    min_sep=min(min_sep,float(data[k].separation))
                if impulse<=1e-13:continue
                key=((tick[0]+stride-1)//stride,a,b)
                entry=touches.get(key)
                if entry is None:touches[key]=[impulse,min_sep]
                else:entry[0]+=impulse;entry[1]=min(entry[1],min_sep)
                cat='bed' if b==85 else ('wall' if b>85 else None)
                if cat and first_native[cat] is None:
                    first_native[cat]={'time_s':tick[0]*dt,'jewelry':names[a] if a<85 else None,
                                       'surface':tank_names[b-85],'impulse_native':impulse}
                    print('DEEP FIRST LOADED CONTACT',cat,first_native[cat],flush=True)
        contact_token=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
    if args.static_release:
        for node in nodes:
            UsdPhysics.RigidBodyAPI(node).GetKinematicEnabledAttr().Set(True)
        for i in range(len(graph)):
            UsdPhysics.Joint.Get(stage,f'/World/NecklaceJoints/Hinge_{i:03}').GetJointEnabledAttr().Set(False)
    if not args.grid or not args.solid_envelope:
        raise ValueError('Partitioned water needs real native fields and both sets of collision geometry')
    skin_paths=author_water_skins(stage,nodes,fluid,offsets+release_origin,desired_q)
    world.reset()
    def particle_xyz():
        if fluid is None:
            return np.empty((0,3),dtype=np.float32)
        # The reference implementation explicitly requests PhysX-to-USD synchronization.
        omni.physx.get_physx_interface().update_transformations(False,True,True,False)
        sim = fluid.pset.GetSimulationPointsAttr()
        points_attr = sim if sim.HasAuthoredValue() else fluid.particles.GetPointsAttr()
        return np.asarray(points_attr.Get(),dtype=np.float32).reshape(-1,3)
    settled_heights=[];column_profiles=[];clock_settle=0.
    for i in range(round(args.settle/dt) if fluid else 3):
        world.step(render=False)
        if (i+1) % 96 == 0:
            cloud=particle_xyz()
            center=cloud[(abs(cloud[:,0])<min(.06,hx*.75))&(abs(cloud[:,1])<min(.045,hy*.75))]
            settled_heights.append(float(np.quantile(center[:,2],.999)))
            clock_settle=(i+1)*dt
            print('DEEP settle',round(clock_settle,3),settled_heights[-1],flush=True)
            if args.column:
                column_profiles.append(np.quantile(center[:,2],np.linspace(.001,.999,200)))
            if args.conditioning and len(settled_heights)>=10:
                if np.ptp(settled_heights[-8:])<.00035:break
    if args.column:
        np.savez_compressed(out/'column-cdf.npz',times=np.arange(1,len(column_profiles)+1)*.2,
                            quantiles=np.linspace(.001,.999,200),z=np.array(column_profiles))
    if args.conditioning:
        if len(settled_heights)<7 or np.ptp(settled_heights[-7:])>=.00045:
            print('CONDITIONING ACQUISITION LIMIT; raw state retained for continued equilibration',flush=True)
        pos=particle_xyz()
        vel=np.asarray(fluid.particles.GetVelocitiesAttr().Get(),dtype=np.float32).reshape(-1,3)
        np.savez(out/'hydrostatic-state.npz',positions_m=pos,velocity_m_s=vel)
        np.savez_compressed(out/'height-history.npz',time_s=np.arange(1,len(settled_heights)+1)*.2,z=np.array(settled_heights))
    baseline = float(np.median(settled_heights[-3:])) if fluid else -.0122
    if args.static_release and not args.empty_control:
        for node in (nodes[:1] if args.bare_pendant else nodes):
            actor=UsdPhysics.RigidBodyAPI(node)
            actor.GetKinematicEnabledAttr().Set(False)
            actor.CreateVelocityAttr(Gf.Vec3f(0))
            actor.CreateAngularVelocityAttr(Gf.Vec3f(0))
        if not args.bare_pendant:
            for i in range(len(graph)):
                UsdPhysics.Joint.Get(stage,f'/World/NecklaceJoints/Hinge_{i:03}').GetJointEnabledAttr().Set(True)
    elif not args.empty_control:
        for clamp in (clamps[:1] if args.bare_pendant else clamps):
            clamp.GetJointEnabledAttr().Set(False)
        if args.live_rack_release:
            for node in (nodes[:1] if args.bare_pendant else nodes):
                actor=UsdPhysics.RigidBodyAPI(node)
                actor.CreateVelocityAttr(Gf.Vec3f(0))
                actor.CreateAngularVelocityAttr(Gf.Vec3f(0))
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
    previous_cloud=None
    max_flow_speed=[]
    near_lo=(-hx,max(-hy,-.245),-.180);near_hi=(hx,min(hy,.092),.065)
    deep_lo=(-hx,-hy,floor);deep_hi=(hx,hy,.065)
    export_fluid=args.grid and fluid is not None
    density_export=FieldArchive(out,'density',.002,near_lo,near_hi) if export_fluid else None
    flow_export=FieldArchive(out,'flow',.006,near_lo,near_hi) if export_fluid else None
    deep_density=FieldArchive(out,'coarse_density',.006,deep_lo,deep_hi) if export_fluid else None
    deep_flow=FieldArchive(out,'coarse_flow',.006,deep_lo,deep_hi) if export_fluid else None
    wake_density=FieldArchive(out,'wake_density',.002,(-.060,-.060,-.065),(.060,.060,.075)) if export_fluid else None
    quiet_track=np.load(args.quiet_track) if args.quiet_track else None
    reference_path=quiet_track['xyz_m'][:,0] if quiet_track else None
    radius=np.array([np.linalg.norm(geometry[f"tri_{r['template']}"],axis=-1).max() for r in materials])
    vertices_by_template={}
    for ident in np.unique(geometry['template_per_body']):
        points_local=np.unique(geometry[f'tri_{ident}'].reshape(-1,3),axis=0)
        vertices_by_template[ident]=points_local[ConvexHull(points_local).vertices]
    full_submergence=[None]
    hold_from=None
    last_surface_bound=None
    stable_history=[]
    quarter=round(.25/(stride*dt))
    segments = [(a,b) for a,b,_,_ in graph]
    first = np.array([a for a,b in segments])
    second = np.array([b for a,b in segments])
    anchor_a = np.array([a for i,j,a,b in graph])
    anchor_b = np.array([b for i,j,a,b in graph])
    ledger=Ledger(hx,hy,floor,fluid.particle_mass,dt,out)
    stop_reason=None
    def sample(t):
        nonlocal previous_cloud
        cloud=particle_xyz()
        cache=UsdGeom.XformCache()
        mats=[cache.GetLocalToWorldTransform(n) for n in nodes]
        p=np.array([list(m.ExtractTranslation()) for m in mats])
        qq=[m.ExtractRotationQuat() for m in mats]
        q=np.array([[*a.GetImaginary(),a.GetReal()] for a in qq])
        if round(t/dt)%12==0:
            v_native=np.asarray(fluid.particles.GetVelocitiesAttr().Get(),dtype=np.float32).reshape(-1,3)
            ledger.sample(t,cloud,v_native,p[0])
        if quat:
            q[np.sum(quat[-1]*q,axis=1)<0]*=-1
        rot=Rotation.from_quat(q)
        gap=np.linalg.norm(p[first]+rot[first].apply(anchor_a)-p[second]-rot[second].apply(anchor_b),axis=1)
        gap_max.append(float((gap[:83] if args.bare_pendant else gap).max()))
        floor_min.append(float(np.min(p[:,2]-floor)))
        if (fluid is not None and len(cloud)!=len(points)) or not np.isfinite(cloud).all():
            raise ValueError('Native fluid particle count/finite-state failure')
        escaped=(abs(cloud[:,0])>hx+.005)|(abs(cloud[:,1])>hy+.005)|(cloud[:,2]<floor-.005)
        domain_escape.append(float(escaped.mean()) if len(cloud) else 0.)
        xyz.append(p.astype(np.float32)); quat.append(q.astype(np.float32)); times.append(t)
        heights.append(water_skin(cloud,xs,ys,baseline) if fluid else np.full((len(ys),len(xs)),baseline,'f4'))
        if args.grid and not args.empty_control and t<=1.25:
            wet_surface=heights[-1];all_under=True
            for j,ident in enumerate(geometry['template_per_body']):
                vertices_world=rot[j].apply(vertices_by_template[ident])+p[j]
                xx=np.clip((vertices_world[:,0]-xs[0])/(xs[1]-xs[0]),0,len(xs)-1.-1e-5)
                yy=np.clip((vertices_world[:,1]-ys[0])/(ys[1]-ys[0]),0,len(ys)-1.-1e-5)
                ix,iy=xx.astype(int),yy.astype(int);u,v=xx-ix,yy-iy
                zw=(1-u)*(1-v)*wet_surface[iy,ix]+u*(1-v)*wet_surface[iy,ix+1]+(1-u)*v*wet_surface[iy+1,ix]+u*v*wet_surface[iy+1,ix+1]
                if np.any(vertices_world[:,2]>=zw):all_under=False;break
            if all_under and full_submergence[0] is None:
                full_submergence[0]=t
                print('DEEP FULL VISIBLE IMMERSION',t,flush=True)
            if not all_under: full_submergence[0]=None
        latest_field=None
        if flow_export:
            # The particle count, initial order and set membership are constant for this solve.
            # Derive velocity from consecutive USD-writeback positions rather than rely on a
            # version-dependent live particle velocity attribute. First sample is held at rest.
            near=(cloud[:,2]>near_lo[2]-.006)&(cloud[:,2]<near_hi[2]+.006)&(cloud[:,1]>near_lo[1]-.006)&(cloud[:,1]<near_hi[1]+.006)
            nearcloud=cloud[near]
            nearvelocity=np.zeros_like(nearcloud) if previous_cloud is None else (nearcloud-previous_cloud[near])/(stride*dt)
            density_export.sample(t,nearcloud);flow_export.sample(t,nearcloud,nearvelocity)
            frame_id=len(times)-1
            if frame_id%4==0:
                velocity=np.zeros_like(cloud) if previous_cloud is None else (cloud-previous_cloud)/(stride*dt)
                latest_field=deep_flow.sample(t,cloud,velocity,additional_density=deep_density)
                max_flow_speed.append(float(np.sqrt((velocity*velocity).sum(axis=1).max())))
            if frame_id%2==0:
                if quiet_track is not None and abs(float(quiet_track['time_s'][frame_id])-t)>1e-7:raise ValueError('quiet/wet trace clock')
                origin=(reference_path[frame_id] if quiet_track is not None else p[0]).astype(np.float32)
                inside=(np.abs(cloud[:,0]-origin[0])<.061)&(np.abs(cloud[:,1]-origin[1])<.061)&(cloud[:,2]>origin[2]-.066)&(cloud[:,2]<origin[2]+.076)
                wake_density.sample(t,cloud[inside],origin=origin)
            previous_cloud=cloud.copy()
        coupling.observe(t,latest_field,heights[-1],p,q)
    coupling=Coupling(paths,skin_paths,offsets+release_origin,SOURCE/'materials.json',SOURCE/'material_geometry.npz',dt,baseline)
    coupling.configure(deep_flow,xs,ys,floor)
    sample(0.)
    held_drift=float(np.max(np.linalg.norm(xyz[0]-(offsets+release_origin),axis=1)))
    if held_drift>.001:
        raise ValueError(f'Unforced drift before release {held_drift} m')
    print('NECKLACE release', baseline, 'initial anchor gap', gap_max[-1], flush=True)
    for step in range(1,round(args.seconds/dt)+1):
        tick[0]=step
        coupling.step(grounded=first_native['bed'] is not None)
        world.step(render=False)
        if step%stride==0:
            sample(step*dt)
            wall_event=first_native['wall'];bed_event=first_native['bed']
            if (wall_event and (bed_event is None or wall_event['time_s']<bed_event['time_s'])
                    and step*dt>wall_event['time_s']+.12):
                stop_reason='measured wall contact before floor'
            if (out/'STOP_AFTER_SAVE').is_file():
                stop_reason='operator requested STOP_AFTER_SAVE'
            if stop_reason is not None:
                print('CLOSING NATIVE ARCHIVES AT',step*dt,stop_reason,flush=True)
                break
            if args.grid and step in (240,480,720,960,1440,1920,2880,3840,4800,5760):
                preview=out/'preview-motion-tmp.npz'
                np.savez_compressed(preview,names=np.array(names),time_s=np.array(times),xyz_m=np.asarray(xyz),quat_xyzw=np.asarray(quat),
                    surface_x_m=xs,surface_y_m=ys,surface_z_m=np.asarray(heights),water_z_m=float(np.median(heights[0])),floor_z_m=floor,
                    tank_half_xy_m=np.array([hx,hy]),tank_bounds_xyz_m=np.array([[-hx,-hy,floor],[hx,hy,floor+wall_height]]),
                    joint_max_gap_m=gap_max,stage_body_paths=np.array(paths))
                for field in (density_export,flow_export,deep_density,deep_flow,wake_density):
                    if field:field.f.fp.flush()
                preview.replace(out/'preview-motion.npz')
                phase=out/'preview-status-tmp.json'
                phase.write_text(json.dumps(dict(t_s=times[-1],first_native_rigid_contacts=first_native,
                    full_CAD_immersion_s=full_submergence[0],
                    current_pendant_height_above_bed_m=float(xyz[-1][0,2]-floor),water_z_m=float(np.median(heights[0])),
                    floor_z_m=floor,tank_bounds_xyz_m=[[-hx,-hy,floor],[hx,hy,floor+wall_height]]),indent=2))
                phase.replace(out/'preview-status.json')
            if len(xyz)>quarter and args.hold_duration and times[-1]>3:
                # Bound displacement of all CAD points by origin shift plus the
                # largest angular chord. Compare each frame of the past 0.25 s
                # against this one, rather than checking only the two endpoints.
                p=np.array(xyz[-quarter-1:],dtype=np.float64)
                q=np.array(quat[-quarter-1:],dtype=np.float64)
                # Euclidean quaternion difference is well-conditioned near rest.
                q=np.where((q*q[-1]).sum(2)[:,:,None]<0,-q,q)
                d=np.linalg.norm(q-q[-1],axis=2)/2
                ang=4*np.arcsin(np.minimum(d,1))
                q/=np.linalg.norm(q,axis=2,keepdims=True)
                per_step=np.minimum(np.linalg.norm(q[1:]-q[:-1],axis=2),np.linalg.norm(q[1:]+q[:-1],axis=2))/2
                swept=np.linalg.norm(np.diff(p,axis=0),axis=2)+2*radius*np.sin(2*np.arcsin(np.minimum(per_step,1)))
                last_surface_bound=float(swept.sum(axis=0).max())
                stable_history.append((times[-1],last_surface_bound))
                at_bed=(np.max(p[-1,:,2]+radius-floor)<.045 and first_native['bed'] is not None)
                if last_surface_bound<.00050 and at_bed:
                    if hold_from is None:hold_from=times[-1]
                else:hold_from=None
                if hold_from is not None and times[-1]-hold_from>=args.hold_duration+1.0:break
        if step%120==0:
            print('NECKLACE native time', round(step*dt,3), 'maxgap', gap_max[-1], 'surface_motion_mm', (1000*last_surface_bound if last_surface_bound is not None else None), 'quiet_since',hold_from, flush=True)
    for file in (density_export,flow_export,deep_density,deep_flow,wake_density):
        if file: file.close()
    if contact_token is not None:
        keys=np.array(list(touches),dtype=np.int32).reshape(-1,3)
        vals=np.array(list(touches.values()),dtype=np.float32).reshape(-1,2)
        np.savez_compressed(out/'rigid_contacts.npz',sample_index=keys[:,0],body_a=keys[:,1],body_b=keys[:,2],
            sum_impulse_Ns=vals[:,0],minimum_separation_m=vals[:,1],names=np.array([*names,*tank_names]),time_s=np.array(times))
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
                gpu_water_particle_count=len(points) if fluid else 0, water_particle_spacing_m=spacing, water_material=material,
                water_z_m=initial_level, floor_z_m=floor, settling_s=args.settle, control_surface_samples_m=settled_heights,
                held_pose_max_drift_m=held_drift, empty_tank_control=args.empty_control,
                bed_contact_material={'bed_static':.60,'bed_dynamic':.42,'setting_static':.46,'setting_dynamic':.32,'combine':'average','restitution':.015,'basis':'Reconstruction scenario for wet frosted acrylic against faceted settings; not measured on the prop.'} if args.bed_material else 'unbound engine defaults',
                numeric_sleep_threshold=0.,stable_window_limit_m=.00050,hold_since_s=hold_from,
                rolling_surface_displacement_bounds=stable_history,
                full_tank_median_surface_excursion_m=float(np.ptp(np.median(water,axis=(1,2)))),
                physics_dt_s=dt, cache_hz=1/(stride*dt), duration_s=times[-1],
                pendant_mass_kg=materials[0]['mass_kg'], chain_mass_kg=sum(r['mass_kg'] for r in materials[1:]),
                calibrated_particle_volume_scale=1. if args.pilot else json.loads(cal.read_text())['particle_volume_scale'],
                tank_bounds_xyz_m=[[-hx,-hy,floor],[hx,hy,floor+wall_height]],
                first_native_rigid_contacts=first_native,
                full_CAD_immersion_s=full_submergence[0],
                physical_water_conditioning_s=clock_settle,conditioning_tail_excursion_m=float(np.ptp(settled_heights[-7:])) if settled_heights else None,
                release_origin_world_m=release_origin.tolist(),seed_lattice_pitch_m=lattice,
                multiscale_native_fields=dict(surface_density_m=.002,surface_velocity_m=.006,surface_hz=120,deep_density_and_vel_m=.006,deep_hz=30,moving_pendant_density_m=.002,moving_hz=60,matched_wet_roi=bool(args.quiet_track)),
                nonneighbor_outer_CAD_collisions=bool(args.solid_envelope),
                auxiliary_solid_support_clearance_m=args.support_clearance,
                separate_terminal_eye_collisions=args.separate_fork,
                local_error_supports=args.local_support,
                static_release_after_water_equilibration=args.static_release,
                live_rack_zero_speed_release=args.live_rack_release,
                pendant_pin_points_rest_m=fork.tolist(),
                per_axis_joint_range_deg=([20,42,18] if args.solid_envelope else [58,58,38]),
                measured_bulk_density_kg_m3=(len(points)*fluid.particle_mass/((float(np.mean(water[0]))-floor)*4*hx*hy) if fluid else None),
                max_sampled_water_speed_m_s=max(max_flow_speed) if max_flow_speed else None,
                global_tilt_xyz_deg=[args.pitch_deg,-11.,5.], solver_release_velocity_m_s=[0.,0.,0.],
                pendant_center_first_submerged_s=(times[first_sub[0]] if len(first_sub) else None),
                all_body_centers_submerged_s=(times[last_sub[0]] if len(last_sub) else None),
                max_joint_anchor_gap_m=max(gap_max), minimum_body_origin_floor_clearance_m=min(floor_min),
                max_escaped_particle_fraction=max(domain_escape), peak_local_surface_rise_p99_m=peak_local,
                rest_sha256=hashlib.sha256(args.rest.read_bytes()).hexdigest(),
                finite=bool(np.isfinite(arr).all() and np.isfinite(qarr).all() and np.isfinite(water).all()))
    np.savez_compressed(out/'motion.npz', names=np.array(names),time_s=np.array(times),xyz_m=arr,quat_xyzw=qarr,
        water_z_m=initial_level, surface_x_m=xs,surface_y_m=ys,surface_z_m=water, floor_z_m=floor,
        tank_half_xy_m=np.array([hx,hy]),tank_bounds_xyz_m=np.array([[-hx,-hy,floor],[hx,hy,floor+wall_height]]),joint_max_gap_m=gap_max,stage_body_paths=np.array(paths))
    report['partitioned_water_coupling']=coupling.save(out)
    report['solver']='GPU PhysX PBD liquid, 85 dynamic coupled solids, 85 D6 joints and body-driven water boundaries in one simulation'
    report['completion_state']='stopped_after_saving' if stop_reason else 'completed'
    report['stop_reason']=stop_reason
    (out/'physics-report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print('NECKLACE_REPORT',json.dumps(report),flush=True)
    if stop_reason:
        (out/'stop-after-save.json').write_text(json.dumps(dict(time_s=times[-1],reason=stop_reason,first_native_contacts=first_native,closed_fields=True),indent=2))
        return
    if not report['finite'] or max(gap_max)>.002 or (not args.empty_control and len(first_sub)==0) or max(domain_escape)>.002:
        raise ValueError('Native QA threshold failed, inspect physics-report.json')


try:
    run()
except Exception:
    traceback.print_exc()
    raise
finally:
    app.close()
