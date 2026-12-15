"""Partitioned PhysX water boundary and rigid load evaluation on a single clock."""
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from hydro_reference import WaterLoads
from sealed_boundary import ResolvedBed
import os


def author(stage,nodes,fluid,positions,rotations):
    from pxr import Gf,Sdf,UsdGeom,UsdPhysics,PhysxSchema
    base='/World/ResolvedWaterBoundary'
    UsdGeom.Xform.Define(stage,base)
    paths=[];shapes=[]
    original=[]
    for i,(node,pos,rotation) in enumerate(zip(nodes,positions,rotations)):
        path=f'{base}/Skin_{i:03}'
        xf=UsdGeom.Xform.Define(stage,path)
        xf.AddTranslateOp().Set(Gf.Vec3d(*map(float,pos)))
        x,y,z,w=map(float,rotation.as_quat())
        xf.AddOrientOp().Set(Gf.Quatf(w,Gf.Vec3f(x,y,z)))
        actor=UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
        actor.CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(xf.GetPrim()).CreateDisableGravityAttr(True)
        for child in node.GetChildren():
            if not child.HasAPI(UsdPhysics.CollisionAPI):continue
            original.append(child.GetPath())
            if child.GetName().startswith('TankOnlyOuterSetting'):continue
            # The water sees the same crystal/bail boundary geometry. Its transform
            # is computed anew from the live dynamic body at every physics step.
            copy=xf.GetPath().AppendChild(child.GetName())
            if not Sdf.CopySpec(stage.GetRootLayer(),child.GetPath(),stage.GetRootLayer(),copy):
                raise RuntimeError(f'Water boundary geometry missing: {child.GetPath()}')
            shapes.append(copy)
        paths.append(path)
    def collection(name,paths):
        group=UsdPhysics.CollisionGroup.Define(stage,'/World/Filters/'+name)
        group.GetCollidersCollectionAPI().CreateIncludesRel().SetTargets(paths)
        return group
    wet=collection('RuntimeResolvedWaterSkins',shapes)
    tank=collection('RuntimeTankSolids',[p.GetPath() for p in stage.GetPrimAtPath('/World/Tank').GetChildren()])
    guards=UsdPhysics.CollisionGroup.Get(stage,'/World/Filters/TankOnlyJewelrySupports')
    crystal=UsdPhysics.CollisionGroup.Get(stage,'/World/Filters/CrystalAndBailContacts')
    liquid=UsdPhysics.CollisionGroup.Get(stage,'/World/Filters/Liquid')
    wet.CreateFilteredGroupsRel().SetTargets([wet.GetPath(),tank.GetPath(),guards.GetPath(),crystal.GetPath()])
    liquid.CreateFilteredGroupsRel().SetTargets([guards.GetPath(),crystal.GetPath()])
    # Also author the equivalent particle-system shape pairs, supported by NVIDIA's
    # 107.3 particle API regression for an individual collider on a dynamic rigid.
    particle=stage.GetPrimAtPath(fluid.system_path)
    UsdPhysics.FilteredPairsAPI.Apply(particle).CreateFilteredPairsRel().SetTargets(original)
    return paths


class Coupling:
    def __init__(self,paths,water_paths,positions,materials,geometry,dt,surface_z):
        import omni.physics.tensors as tensors
        from local_water import LocalWaterEstimator
        self.estimator_type=LocalWaterEstimator
        self.sim=tensors.create_simulation_view('numpy')
        self.sim.set_subspace_roots('/')
        self.body=self.sim.create_rigid_body_view(paths)
        self.skin=self.sim.create_rigid_body_view(water_paths)
        self.model=WaterLoads(geometry,materials)
        n=len(self.model.mass)
        self.geom=geometry
        self.indices=np.arange(n,dtype=np.int32)
        self.dt=dt
        self.order=[];self.inverse=[]
        for v in (self.body,self.skin):
            if v.count!=n:raise RuntimeError(('wrong coupling body count',v.count))
            dist,order=cKDTree(positions).query(v.get_transforms()[:,:3])
            if dist.max()>.001 or len(set(order))!=n:raise ValueError('Ambiguous body/skin order')
            self.order.append(order);self.inverse.append(np.argsort(order))
        physical_mass=self.body.get_masses().ravel()[self.inverse[0]]
        if not np.allclose(physical_mass,self.model.mass,rtol=1e-5):raise ValueError('Body mass differs from CAD')
        self.surface=np.full(n,surface_z);self.flow=np.zeros((n,3))
        self.last_field=None;self.last_skin=None;self.records=[]
        self.max_position_error=0.;self.max_axis_error=0.
        self.last_force=np.zeros_like(self.flow)
        self.last_torque=np.zeros_like(self.flow)
        self.entrained_mass=np.zeros(n)
        self.entry_impulse=np.zeros_like(self.flow)
        self.missing_wet=0;self.wet_observations=0
        self.errors={'air':[],'entry':[],'immersed':[],'grounded':[]}
        self.bounds_radius=np.array([np.linalg.norm(self.model.point[self.model.body==j],axis=1).max()
                                     for j in range(n)])

    def configure(self,grid,x,y,floor):
        from local_water import bounds_from_triangles
        axes=[grid.edge[k]+(np.arange(grid.n[k])+.5)*grid.delta for k in range(3)]
        self.numerical_bed=ResolvedBed(self.geom,floor,.0036,os.environ.get('WATER_BED_MODE','lift'))
        self.water=self.estimator_type(*axes,x,y,bounds_from_triangles(self.geom),floor)

    def observe(self,t,field,height,position,rotation):
        if field is not None:self.last_field=field
        if self.last_field is None:raise RuntimeError('Missing native liquid current field')
        velocity=self.body.get_velocities()[self.inverse[0],:3]
        sample=self.water.estimate(self.last_field,height,position,rotation,velocity,self.flow)
        self.surface=sample.surface_z_m
        usable=sample.valid
        self.flow[usable]=sample.velocity_m_s[usable]
        self.flow[sample.immersion<0]=0.
        wet=sample.immersion>=0
        self.missing_wet+=int(np.sum(wet&~usable))
        self.wet_observations+=int(wet.sum())
        self.snapshot(t)

    def step(self,grounded=False):
        body=self.body.get_transforms()[self.inverse[0]]
        velocity=self.body.get_velocities()[self.inverse[0]]
        pos,quat=body[:,:3],body[:,3:]
        rot=Rotation.from_quat(quat)
        if self.last_skin is not None:
            position_error=np.linalg.norm(pos-self.last_skin[:,:3],axis=1)
            self.max_position_error=max(self.max_position_error,float(position_error.max()))
            delta=(rot*Rotation.from_quat(self.last_skin[:,3:]).inv()).magnitude()
            self.max_axis_error=max(self.max_axis_error,float(np.degrees(delta).max()))
            phase=('grounded' if grounded else 'immersed' if np.min(self.model.wet_fraction)>.9999 else
                   'air' if np.max(self.model.wet_fraction)<.0001 else 'entry')
            self.errors[phase].append(position_error+2*self.bounds_radius*np.sin(delta/2))
        if hasattr(self,'last_actual_water_target'):
            wt=self.last_actual_water_target
            ang=(rot*Rotation.from_quat(wt[:,3:]).inv()).magnitude()
            bound=np.linalg.norm(pos-wt[:,:3],axis=1)+2*self.bounds_radius*np.sin(ang/2)
            self.max_true_water_CAD_gap=max(getattr(self,'max_true_water_CAD_gap',0.),float(bound.max()))
            self.current_true_gap=bound
        # Predict the body origin from the measured COM velocity. Both systems
        # advance through the same interval. No release or landing poses are prescribed.
        next_rot=Rotation.from_rotvec(velocity[:,3:]*self.dt)*rot
        origin_next=pos+rot.apply(self.model.com)+velocity[:,:3]*self.dt-next_rot.apply(self.model.com)
        target=np.column_stack((origin_next,next_rot.as_quat())).astype('f')
        self.last_skin=target.copy()
        target=self.numerical_bed.correct(target)
        self.last_actual_water_target=target.copy()
        self.skin.set_kinematic_targets(target[self.order[1]],self.indices)
        force,torque,_=self.model.at(pos,quat,velocity[:,:3],velocity[:,3:],self.flow,self.surface)
        # Only newly wetted area entrains previously stationary water. The thin-disc
        # normal added mass is a geometry prior, not a measured slamming coefficient.
        mass=self.model.disk_added_mass*self.model.wet_fraction**1.5
        gain=np.maximum(mass-self.entrained_mass,0.)
        self.entrained_mass=mass
        n=rot.apply(self.model.broadside_normal)
        relative_normal=((velocity[:,:3]-self.flow)*n).sum(axis=1)
        impulse=-n*(gain*relative_normal/(1+gain/self.model.mass))[:,None]
        force+=impulse/self.dt
        self.entry_impulse+=impulse
        self.last_force=force;self.last_torque=torque
        self.body.apply_forces_and_torques_at_position(force[self.order[0]],torque[self.order[0]],None,self.indices,True)

    def snapshot(self,t):
        if not hasattr(self,'film_offsets'):self.film_offsets=[]
        self.film_offsets.append((t,self.numerical_bed.last.copy(),getattr(self,'current_true_gap',np.zeros_like(self.numerical_bed.last)).copy()))
        self.records.append((t,self.last_force.astype('f'),self.last_torque.astype('f'),self.flow.astype('f'),self.surface.astype('f')))

    def save(self,out):
        bt,of,bd=zip(*self.film_offsets)
        np.savez_compressed(Path(out)/'actual-water-solid-gaps.npz',time_s=bt,deliberate_liquid_only_shift_z_m=of,actual_plus_prediction_CAD_error_bound_m=bd)
        t,f,m,v,h=zip(*self.records)
        np.savez_compressed(Path(out)/'hydrodynamic-loads.npz',time_s=t,force_N=f,torque_Nm=m,upstream_m_s=v,local_height_m=h)
        return dict(near_bed_subgrid_model='Keep liquid-only boundary two native particle spacings above the bed; real rigid contacts and mass remain at true position. Half-spacing smooth transition.', maximum_deliberate_liquid_surface_shift_m=self.numerical_bed.peak,maximum_actual_CAD_to_water_skin_bound_m=getattr(self,"max_true_water_CAD_gap",0.),minimum_fluid_gap_m=self.numerical_bed.minimum_gap,method='85 dynamic rigid bodies with CAD volume buoyancy and orientation/rotation-dependent wetted pressure and shear, driven by measured PhysX water state. Coincident solid boundaries displace the native water at 480 Hz. Pressure on the kinematic boundaries and the reduced rigid-side force are not identical; exact discrete interphase momentum conservation is not enforced.',
                    maximum_skin_prediction_translation_error_m=self.max_position_error,
                    maximum_skin_prediction_angle_error_deg=self.max_axis_error,
                    missing_ambient_samples_while_wet=self.missing_wet,wet_body_samples=self.wet_observations,
                    total_entry_added_mass_impulse_Ns=self.entry_impulse.sum(axis=0).tolist(),
                    predicted_surface_error_bounds_mm={k:np.percentile(np.asarray(e)*1000,[50,95,99,100]).tolist()
                                                       for k,e in self.errors.items() if e},
                    normal_pressure_coefficient=self.model.cn,water_density_kg_m3=self.model.rho)
