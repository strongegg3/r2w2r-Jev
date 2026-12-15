"""Integrate the underway liner at full scale; reduced-order hydrostatics in Isaac PhysX."""
import argparse
import json
from pathlib import Path
import numpy as np
from isaacsim import SimulationApp

def run(app, out, asset=None):
    import omni.physics.tensors as tensors
    from isaacsim.core.api import World
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics
    from scipy.spatial.transform import Rotation
    out.mkdir(parents=True,exist_ok=True)
    dt=1/120
    world=World(physics_dt=dt,rendering_dt=1/24,stage_units_in_meters=1,backend='numpy',device='cpu')
    stage=world.stage
    if asset:
        stage.GetRootLayer().subLayerPaths.append(str(asset.resolve()))
    name='/World/RMS_Titanic'
    body=UsdGeom.Xform.Define(stage,name)
    # The art layer was exported at the first filmed substep. Reset that
    # baked pose before PhysX performs its own two start-up substeps.
    body.MakeMatrixXform().Set(Gf.Matrix4d(1.))
    shape=UsdGeom.Cube.Define(stage,name+'/DisplacementEnvelope')
    shape.CreateSizeAttr(1.)
    shape.AddTranslateOp().Set(Gf.Vec3d(0,0,-2.5))
    shape.AddScaleOp().Set(Gf.Vec3f(258,26.5,15))
    shape.MakeInvisible()
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
    rb=UsdPhysics.RigidBodyAPI.Apply(body.GetPrim()); rb.CreateVelocityAttr(Gf.Vec3f(-8.6,0,0))
    m=5.2e7; inertia=np.array([m*11**2,m*68**2,m*69**2])
    mass=UsdPhysics.MassAPI.Apply(body.GetPrim());mass.CreateMassAttr(m)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0));mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia.tolist()))
    native_path=out/'NativePropulsion.usdc'
    stage.GetRootLayer().Export(str(native_path.resolve()))
    if asset:
        portable=Sdf.Layer.FindOrOpen(str(native_path.resolve()))
        portable.subLayerPaths=['./Atlantic_geometry.usdc']
        portable.Save()
    world.reset()
    sim=tensors.create_simulation_view('numpy');sim.set_subspace_roots('/')
    hull=sim.create_rigid_body_view(name)
    assert hull.count==1
    ids=np.array([0],dtype=np.uint32)
    hull.set_velocities(np.array([[-8.6,0,0,0,0,0]],np.float32),ids)
    rows=[];forces=[]
    for k in range(96*5):
        t=k*dt;p=hull.get_transforms()[0];vel=hull.get_velocities()[0]
        angles=Rotation.from_quat(p[3:]).as_rotvec()
        wave=.13*np.sin(t*.74)+.065*np.sin(t*1.12-.3)
        slope=np.array([.004*np.sin(.93*t+.48), .0018*np.sin(.69*t-.26),0.])
        # Linearized waterplane restoring load and radiation damping.
        fz=m*9.81+1025*9.81*4200*(wave-p[2])-m*.59*vel[2]
        # Constant shaft thrust balanced by quadratic hull drag at service speed.
        drag=2.6e6/8.6**2
        force=np.array([-2.6e6-drag*vel[0]*abs(vel[0]),-m*.3*vel[1],fz],np.float32)[None]
        torque=(inertia*((slope-angles)*[.66,.38,.15]-vel[3:]*[.67,.55,.63])).astype(np.float32)[None]
        if k%5==0: rows.append(p.copy());forces.append(force[0].copy())
        hull.apply_forces_and_torques_at_position(force,torque,None,ids,True)
        world.step(render=False)
    rows=np.array(rows);time=np.arange(96)/24
    if not np.isfinite(rows).all() or not -35<rows[-1,0]<-33:raise ValueError(rows[-1])
    np.savez_compressed(out/'ship-motion.npz',time_s=time,xyz_m=rows[:,:3],quat_xyzw=rows[:,3:],forces_N=np.array(forces))
    report=dict(engine='NVIDIA Isaac Sim 5.1 / PhysX',hz=120,fps=24,mass_kg=m,frames=len(rows),travel_m=float(rows[0,0]-rows[-1,0]),heave_range_m=np.ptp(rows[:,2]).item(),fluid_model='linear hydrostatic waterplane, wave slope and damping, axial quadratic drag; rendered sea is a spectral surface')
    (out/'propulsion.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--asset',type=Path);a=ap.parse_args()
    app=SimulationApp({'headless':True,'hide_ui':True})
    try:run(app,a.out,a.asset)
    finally:app.close()
