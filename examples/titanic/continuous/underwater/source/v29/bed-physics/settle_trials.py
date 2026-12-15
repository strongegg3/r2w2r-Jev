"""Continue the 85 original rigid bodies in Isaac/PhysX close to the sandy bed."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[2]
SEED=ROOT/'v9/water/continuation-gg/motion.npz'
LIQUID=ROOT/'v9/water/palm-extended/necklace-physics.usdc'


def geometry(records):
    source=np.load(ROOT/'v2/physics/material_geometry.npz')
    by_template={}
    offsets=[]
    normals=[]
    areas=[]
    owners=[]
    arms=[]
    hulls=[]
    for i,e in enumerate(records):
        key=e['template']
        if key not in by_template:
            tri=source[f'tri_{key}']
            v=np.unique(tri.reshape(-1,3),axis=0)
            hull=ConvexHull(v);h=v[hull.simplices];normal=hull.equations[:,:3]
            area=np.linalg.norm(np.cross(h[:,1]-h[:,0],h[:,2]-h[:,0]),axis=1)*.5
            bins=(np.floor((np.arctan2(normal[:,1],normal[:,0])+np.pi)*6/np.pi)%12+
                  12*np.minimum(5,np.floor((normal[:,2]+1)*3))).astype(int)
            groups=[]
            for b in np.unique(bins):
                sel=bins==b
                n=np.average(normal[sel],axis=0,weights=area[sel]);length=np.linalg.norm(n)
                groups.append((np.average(h[sel].mean(axis=1),axis=0,weights=area[sel]),n/length,area[sel].sum()*length))
            by_template[key]=(groups,v[hull.vertices])
        data,verts=by_template[key]
        hulls.append(verts);offsets.append(len(arms))
        for point,n,area in data:
            owners.append(i);arms.append(point-e['com_m']);normals.append(n);areas.append(area)
    return np.array(owners),np.array(arms),np.array(normals),np.array(areas),np.array(offsets),hulls


def run(a):
    from isaacsim.core.api import World
    import omni.physics.tensors as tensors
    from pxr import UsdGeom,UsdPhysics,PhysxSchema,Gf,PhysicsSchemaTools
    import omni.physx
    import carb
    old=np.load(a.seed);floor=float(old['floor_z_m']);n=a.start
    records=json.loads((ROOT/'v2/physics/materials.json').read_text())['records']
    mass=np.array([r['mass_kg'] for r in records])
    volume=np.array([r['volume_m3'] for r in records])
    offset_com=np.array([r['com_m'] for r in records])
    inertia=np.array([r['inertia_kg_m2'] for r in records])
    owner,arms,normals,area,offsets,hulls=geometry(records)
    groups={k:np.array([i for i,e in enumerate(records) if e['template']==k]) for k in {e['template'] for e in records}}
    dt=1/a.hz;rho=1025.;gravity=9.81
    world=World(physics_dt=dt,rendering_dt=dt,stage_units_in_meters=1,backend='numpy',device='cpu')
    stage=world.stage;stage.GetRootLayer().subLayerPaths.append(str(LIQUID))
    for path in ['/World/ReleaseRack','/World/ResolvedWaterBoundary','/World/Water','/Render']:
        node=stage.GetPrimAtPath(path)
        if node:node.SetActive(False)
    if a.open_seabed:
        tank=stage.GetPrimAtPath('/World/Tank')
        for wall in tank.GetChildren():
            if wall.GetName()!='Floor':
                wall.SetActive(False)
        if tank.GetChild('Floor').GetTypeName()!='Plane':
            raise ValueError('Expected the original native half-space floor')
    scene=UsdPhysics.Scene.Define(stage,'/physicsScene')
    api=PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    api.CreateEnableGPUDynamicsAttr(False);api.CreateBroadphaseTypeAttr('MBP');api.CreateSolverTypeAttr('TGS')
    api.CreateMinPositionIterationCountAttr(96);api.CreateMinVelocityIterationCountAttr(20)
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0,0,-1));scene.CreateGravityMagnitudeAttr(gravity)
    carb.settings.get_settings().set_bool('/physics/updateToUsd',False)
    # Real contact friction is complemented by granular rolling resistance:
    # a faceted setting presses into the support instead of rocking indefinitely.
    sand=UsdPhysics.MaterialAPI(stage.GetPrimAtPath('/World/ContactMaterials/FrostedAcrylic'))
    if sand:
        sand.CreateStaticFrictionAttr(a.static_friction);sand.CreateDynamicFrictionAttr(a.dynamic_friction)
        sand.CreateRestitutionAttr(0.)
    x=old['xyz_m'][n].astype(float);q=old['quat_xyzw'][n].astype(float)
    xp=old['xyz_m'][n-1];qp=old['quat_xyzw'][n-1]
    xm=old['xyz_m'][n-2];qm=old['quat_xyzw'][n-2]
    coms=[t+Rotation.from_quat(r).apply(offset_com) for t,r in ((x,q),(xp,qp),(xm,qm))]
    v=(3*coms[0]-4*coms[1]+coms[2])*60
    w=(1.5*(Rotation.from_quat(q)*Rotation.from_quat(qp).inv()).as_rotvec()
       -.5*(Rotation.from_quat(qp)*Rotation.from_quat(qm).inv()).as_rotvec())*120
    paths=list(map(str,old['stage_body_paths']))
    for i,path in enumerate(paths):
        node=stage.GetPrimAtPath(path);rb=UsdPhysics.RigidBodyAPI(node)
        rb.CreateKinematicEnabledAttr(False);rb.CreateVelocityAttr(Gf.Vec3f(*v[i]))
        rb.CreateAngularVelocityAttr(Gf.Vec3f(*np.rad2deg(w[i])))
        if a.report_contacts:
            PhysxSchema.PhysxContactReportAPI.Apply(node).CreateThresholdAttr(0.)
        px=PhysxSchema.PhysxRigidBodyAPI.Apply(node)
        px.CreateSleepThresholdAttr(2e-5)
        px.CreateMaxDepenetrationVelocityAttr(.32)
        px.CreateAngularDampingAttr(.12)
        xf=UsdGeom.Xformable(node);xf.ClearXformOpOrder()
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble,'WetBed').Set(Gf.Vec3d(*x[i]))
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionFloat,'WetBed').Set(Gf.Quatf(q[i,3],Gf.Vec3f(*q[i,:3])))
    graph=[]
    for jointprim in stage.GetPrimAtPath('/World/NecklaceJoints').GetChildren():
        j=UsdPhysics.Joint(jointprim)
        graph.append((paths.index(str(j.GetBody0Rel().GetTargets()[0])),paths.index(str(j.GetBody1Rel().GetTargets()[0])),list(j.GetLocalPos0Attr().Get()),list(j.GetLocalPos1Attr().Get())))
    i0,i1,s0,s1=map(np.array,zip(*graph))
    world.reset()
    # A native impulse, unlike a clearance threshold, identifies a loaded contact.
    first_bed={}
    late_impulses={}
    worst_non_neighbour={'separation_m':0.}
    latest_pair_overlaps={}
    connected={tuple(sorted((left,right))) for left,right in zip(i0,i1)}
    end_time=float(old['time_s'][-1])
    labels=list(map(str,old['names']))+['Floor']
    body_by_path={path:i for i,path in enumerate(paths)}
    path_cache={}
    clock=[0]
    def decode(raw):
        if raw not in path_cache:
            path_cache[raw]=str(PhysicsSchemaTools.intToSdfPath(raw))
        return path_cache[raw]
    def contact_report(headers,data):
        for h in headers:
            actors=[decode(h.actor0),decode(h.actor1)]
            shapes=[decode(h.collider0),decode(h.collider1)]
            if a.audit_support:
                indices=[body_by_path.get(p,85 if p=='/World/Tank/Floor' or shape=='/World/Tank/Floor' else -1)
                         for p,shape in zip(actors,shapes)]
                pair=tuple(sorted(indices))
                now=n/120+clock[0]*dt
                if min(pair)>=0 and pair[0]!=pair[1]:
                    for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                        point=data[k];impulse=point.impulse
                        mag=(impulse.x**2+impulse.y**2+impulse.z**2)**.5 if hasattr(impulse,'x') else np.linalg.norm(impulse)
                        if mag<=1e-13:continue
                        sep=float(point.separation)
                        if max(pair)<85 and pair not in connected and sep<worst_non_neighbour['separation_m']:
                            worst_non_neighbour.update(separation_m=sep,pair=[labels[i] for i in pair],time_s=now)
                        if now>=end_time-1:
                            late_impulses[pair]=late_impulses.get(pair,0.)+float(mag)
                            latest_pair_overlaps[pair]=min(latest_pair_overlaps.get(pair,0.),sep)
            if '/World/Tank/Floor' not in (actors+shapes):
                continue
            part=next((body_by_path[p] for p in actors if p in body_by_path),None)
            if part is None or part in first_bed:continue
            for k in range(h.contact_data_offset,h.contact_data_offset+h.num_contact_data):
                impulse=data[k].impulse
                mag=(impulse.x**2+impulse.y**2+impulse.z**2)**.5 if hasattr(impulse,'x') else np.linalg.norm(impulse)
                if mag>1e-13:
                    first_bed[part]={'body':str(old['names'][part]),'time_s':n/120+clock[0]*dt,'impulse_Ns':float(mag)}
                    break
    if a.report_contacts:
        contact_subscription=omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(contact_report)
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    bodies=sim.create_rigid_body_view('/root/*');order=np.array([list(bodies.prim_paths).index(p) for p in paths])
    inv=np.argsort(order);ids=np.arange(len(paths),dtype=np.uint32)
    def stage_order(data):return np.ascontiguousarray(data[inv],dtype='f4')
    bodies.set_transforms(stage_order(np.c_[x,q]),ids)
    bodies.set_velocities(stage_order(np.c_[v,w]),ids)
    P=list(old['xyz_m'][:n+1]);Q=list(old['quat_xyzw'][:n+1]);gaps=list(old['joint_max_gap_m'][:n+1])
    gap_min=[];currents=[];energy=[]
    for step in range((len(old['time_s'])-n-1)*(a.hz//120)):
        tr=bodies.get_transforms()[order].astype(float)
        vel=bodies.get_velocities()[order].astype(float)
        x=tr[:,:3];R=Rotation.from_quat(tr[:,3:]).as_matrix();w=vel[:,3:]
        zmin=np.empty(len(x))
        for ix in groups.values():
            zmin[ix]=x[ix,2]+(R[ix,2,:]@hulls[ix[0]].T).min(1)-floor
        local_arm=np.einsum('ijk,ik->ij',R[owner],arms)
        norm=np.einsum('ijk,ik->ij',R[owner],normals)
        com=x+np.einsum('ijk,ik->ij',R,offset_com)
        pts=com[owner]+local_arm
        water_depth=np.maximum(pts[:,2]-floor,0)
        t=(step+1)*dt
        # A single slowly passing orbital flow, attenuated in the no-slip layer.
        # Horizontal orbital motion at the bed is in phase across neighbouring links.
        orbital=np.cos(2*np.pi*t/2.35-1.55*pts[:,0]+a.phase)*np.exp(-t/1.15)
        bed_profile=1-np.exp(-water_depth/.019)
        horizontal=a.wave*orbital*bed_profile
        field=np.c_[.68*horizontal,-.735*horizontal,
                    .13*a.wave*np.sin(2*np.pi*t/2.35-1.55*pts[:,0]+a.phase)*np.tanh(water_depth/.14)*np.exp(-t/.9)]
        # A current along the release direction crosses the entire necklace.
        # Its depth profile approaches zero at the solid bed.
        shear=np.tanh((water_depth-a.shear_height)/a.shear_thickness)
        pulse=(1-np.exp(-t/.12))*np.exp(-t/1.65)*bed_profile
        residual=(a.current_y+a.layer_velocity*shear)*pulse
        field[:,0]+=(a.current_x+a.layer_x*shear)*pulse
        field[:,1]+=residual
        rel=vel[owner,:3]+np.cross(w[owner],local_arm)-field
        vn=np.maximum(0,np.einsum('ij,ij->i',rel,norm))
        df=-.5*rho*1.5*(area*vn*vn)[:,None]*norm
        F=np.add.reduceat(df,offsets);T=np.add.reduceat(np.cross(local_arm,df),offsets)
        F[:,2]+=rho*volume*gravity
        if a.cushion:
            # Thin water trapped beneath approaching settings has to drain
            # sideways. Use a regularised normal squeeze resistance before contact.
            clearance=np.maximum(zmin,0.)
            freq=a.cushion*(.006/(.0015+clearance))*np.exp(-clearance/.044)
            F[:,2]-=np.maximum(0,-vel[:,2])*(-mass*np.minimum(freq,110))
        # Wet joints dissipate relative spin. Apply equal and opposite moments
        # and use the reduced inertia of each constrained body pair.
        principal=np.trace(inertia,axis1=1,axis2=2)/3
        reduced=principal[i0]*principal[i1]/(principal[i0]+principal[i1])
        d=w[i1]-w[i0]
        torque=(a.hinge*reduced)[:,None]*d
        np.add.at(T,i0,torque);np.add.at(T,i1,-torque)
        # The distributed normal force is carried by floor or touching chain
        # settings. Model only the lost rolling work within a grain-sized reach.
        weight=(mass-rho*volume)*gravity
        close=np.clip(1-zmin/.0017,0,1)
        near=np.exp(-np.maximum(zmin,0)/.012)
        spin=np.linalg.norm(w,axis=1)
        rate=np.minimum(weight*a.rolling/np.maximum(spin,.65),.23*principal/dt)
        T-=((close*rate+a.shear*principal*near)[:,None]*w)
        slip=np.minimum(.3*weight/np.maximum(np.linalg.norm(vel[:,:2],axis=1),.008),.11*mass/dt)
        F[:,:2]-=(close*slip)[:,None]*vel[:,:2]
        bodies.apply_forces_and_torques_at_position(stage_order(F),stage_order(T),None,ids,True)
        clock[0]=step+1
        world.step(render=False)
        if (step+1)%(a.hz//120)==0:
            tr=bodies.get_transforms()[order].copy();x=tr[:,:3];q=tr[:,3:]
            rot=Rotation.from_quat(q)
            P.append(x);Q.append(q)
            gaps.append(np.linalg.norm(x[i0]+rot[i0].apply(s0)-x[i1]-rot[i1].apply(s1),axis=1).max())
            gap_min.append(float(zmin.min()))
            currents.append([t,float(field[:,1].max()),float(field[:,1].min())])
            energy.append(float(.5*(mass*(vel[:,:3]**2).sum(1)+principal*spin**2).sum()))
    result={k:old[k] for k in old.files if k not in ('xyz_m','quat_xyzw','joint_max_gap_m')}
    result.update(xyz_m=np.asarray(P,dtype='f4'),quat_xyzw=np.asarray(Q,dtype='f4'),joint_max_gap_m=np.asarray(gaps,dtype='f4'),
                  inherited_surface_valid_sample=np.arange(len(P))<=n)
    a.out.mkdir(exist_ok=True,parents=True);np.savez_compressed(a.out/'motion.npz',**result)
    if a.audit_support:
        native_edges=[{'bodies':[labels[i] for i in pair],'summed_impulse_Ns':imp,'min_separation_m':latest_pair_overlaps[pair]}
                      for pair,imp in sorted(late_impulses.items())]
        supports={85}
        while True:
            more={i for pair in late_impulses if any(j in supports for j in pair) for i in pair}-supports
            if not more:break
            supports|=more
        audit={'late_window_s':[end_time-1,end_time],'impulse_edges_last_second':native_edges,
               'bodies_directly_on_floor':[labels[i] for i,j in sorted(late_impulses) if j==85],
               'connected_to_floor_via_native_contacts':[labels[i] for i in sorted(supports-{85})],
               'missing_from_native_contact_graph':[labels[i] for i in sorted(set(range(85))-supports)],
               'worst_non_neighbour_loaded_collider_separation':worst_non_neighbour}
        (a.out/'contact-support.json').write_text(json.dumps(audit,indent=2))
    (a.out/'model.json').write_text(json.dumps(dict(
        engine='Isaac Sim 5.1 PhysX TGS, 85 native inertial bodies and closed joint constraints',
        seed=a.seed.name,seed_frame_120=n,frequency_hz=a.hz,fluid='one-way CAD surface pressure, buoyancy, damped near-bed orbital flow',
        orbital_amplitude_m_s=a.wave,orbital_period_s=2.35,orbital_phase_rad=a.phase,squeeze_film_rate_s=a.cushion,hinge_relative_viscous_rate_s=a.hinge,
        y_current_scale_m_s=a.current_y,bed_static_friction=a.static_friction,bed_dynamic_friction=a.dynamic_friction,
        x_current_scale_m_s=a.current_x,x_shear_scale_m_s=a.layer_x,
        sheared_current_scale_m_s=a.layer_velocity,shear_transition_height_m=a.shear_height,shear_transition_thickness_m=a.shear_thickness,
        first_loaded_bed_contact_per_body=sorted(first_bed.values(),key=lambda e:e['time_s']),
        open_seabed=a.open_seabed,hydrodynamic_fields_after_seed='prescribed decaying water velocity, no particle-surface solve',
        near_bed_viscous_rate_s=a.shear,rolling_resistance_length_m=a.rolling,bed_distances_min_m=min(gap_min),
        peak_constraint_residual_m=float(max(gaps[n+1:])),max_current_samples=currents[::12],kinetic_energy_J=energy
    )))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=Path,default=SEED,help='Submerged 120 Hz motion.npz to continue')
    parser.add_argument('--start',type=int,default=180)
    parser.add_argument('--hz',type=int,default=1440)
    parser.add_argument('--wave',type=float,default=.078)
    parser.add_argument('--phase',type=float,default=.38)
    parser.add_argument('--current-y',type=float,default=0.)
    parser.add_argument('--current-x',type=float,default=0.)
    parser.add_argument('--layer-x',type=float,default=0.)
    parser.add_argument('--static-friction',type=float,default=.69)
    parser.add_argument('--dynamic-friction',type=float,default=.49)
    parser.add_argument('--open-seabed',action='store_true')
    parser.add_argument('--layer-velocity',type=float,default=0.)
    parser.add_argument('--shear-height',type=float,default=.16)
    parser.add_argument('--shear-thickness',type=float,default=.08)
    parser.add_argument('--report-contacts',action='store_true')
    parser.add_argument('--audit-support',action='store_true')
    parser.add_argument('--cushion',type=float,default=0.)
    parser.add_argument('--hinge',type=float,default=52.)
    parser.add_argument('--shear',type=float,default=50.)
    parser.add_argument('--rolling',type=float,default=.00042)
    a=parser.parse_args()
    from isaacsim import SimulationApp
    app=SimulationApp(dict(headless=True,multi_gpu=False,active_gpu=0,physics_gpu=0,width=128,height=128))
    try:run(a)
    finally:app.close()
