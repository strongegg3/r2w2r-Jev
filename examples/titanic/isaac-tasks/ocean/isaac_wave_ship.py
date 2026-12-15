"""Run the online wave-load loop with a live Isaac Sim 5.1 PhysX hull."""
import argparse
import json
from pathlib import Path

import numpy as np

from ship_waves import DRAG, FPS, FRAMES, MASS, SPEED, THRUST, WARMUP, Sea


def simulate(world, hull, sea, feedback):
    ids = np.array([0],dtype=np.uint32)
    hull.set_transforms(np.array([[WARMUP*SPEED,0,0,0,0,0,1]],dtype="f4"),ids)
    hull.set_velocities(np.array([[-SPEED,0,0,0,0,0]],dtype="f4"),ids)
    t0 = -WARMUP
    z0, v0 = sea.incident(t0)
    z, dzdt = np.fft.rfft2(z0), np.fft.rfft2(v0)
    rows, surfaces = [], []
    total = round(WARMUP*FPS) + FRAMES
    for step in range(total):
        t = t0 + step/FPS
        x = float(hull.get_transforms()[0,0])
        u = float(hull.get_velocities()[0,0])
        reaction = sea.reaction(z, sea.load(x,t,True))
        if t >= -1e-10:
            rows.append((t,x,u,reaction))
            if feedback:
                grid = np.fft.irfft2(z,s=sea.shape,axes=(0,1))
                surfaces.append(grid[np.ix_(sea.iy,sea.ix)].astype("f4"))
        if step == total-1:
            break
        fx = THRUST-DRAG*u*abs(u) + (reaction if feedback else 0.)
        hull.apply_forces_and_torques_at_position(
            np.array([[fx,0,0]],dtype="f4"),None,None,ids,True)
        world.step(render=False)
        x1 = float(hull.get_transforms()[0,0])
        p = sea.load((x+x1)/2,t+0.5/FPS,True)
        z, dzdt = sea.advance_wave(z,dzdt,p)
    return np.array(rows), np.array(surfaces)


def run(out):
    import omni.physics.tensors as tensors
    from isaacsim.core.api import World
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics

    out.mkdir(parents=True,exist_ok=False)
    world = World(physics_dt=1/FPS,rendering_dt=1/FPS,stage_units_in_meters=1,
                  backend="numpy",device="cpu")
    stage = world.stage
    path = "/World/SurgeBody"
    body = UsdGeom.Cube.Define(stage,path)
    body.CreateSizeAttr(1)
    body.AddScaleOp().Set(Gf.Vec3f(258,26.5,15))
    UsdPhysics.CollisionAPI.Apply(body.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    phys = PhysxSchema.PhysxRigidBodyAPI.Apply(body.GetPrim())
    phys.CreateDisableGravityAttr(True)
    phys.CreateLinearDampingAttr(0.)
    mass = UsdPhysics.MassAPI.Apply(body.GetPrim())
    mass.CreateMassAttr(MASS)
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(MASS*121,MASS*68**2,MASS*69**2))
    world.reset()
    view = tensors.create_simulation_view("numpy")
    view.set_subspace_roots("/")
    hull = view.create_rigid_body_view(path)
    if hull.count != 1:
        raise RuntimeError(f"Expected one PhysX hull, found {hull.count}")
    sea = Sea(4,1/FPS)
    driven, surface = simulate(world,hull,sea,True)
    prescribed, _ = simulate(world,hull,sea,False)
    _, comparison, _ = sea.run(all_surfaces=False)
    no_hull, baseline, _ = sea.run(pressure=False,feedback=False)
    err = float(np.max(np.abs(driven[:,1] - comparison[:,1])))
    report = {
        "engine": "Isaac Sim 5.1 PhysX CPU rigid-body surge, live numerical free surface",
        "frames": len(driven), "warmup_s": WARMUP, "rate_hz": FPS,
        "mass_kg": MASS, "sea_depth_m": 40., "gravity_axis": "Wave restoring gravity 9.81 m/s2. Vertical hull motion is outside the surge model.",
        "native_surge_travel_m": float(driven[0,1]-driven[-1,1]),
        "native_minus_no_feedback_end_x_m": float(driven[-1,1]-prescribed[-1,1]),
        "native_minus_no_feedback_end_speed_m_s": float(driven[-1,2]-prescribed[-1,2]),
        "mean_wave_reaction_N": float(driven[:,3].mean()),
        "native_vs_reference_max_position_difference_m":err,
        "reference": "Independent NumPy kick/drift/kick integration; native PhysX steps are first order.",
        "intervention": "Same external pressure and incident wave inputs; remove only hull reaction in the second run.",
    }
    if len(driven)!=FRAMES or err>0.05 or abs(report["native_minus_no_feedback_end_speed_m_s"]) < 0.001:
        raise ValueError(json.dumps(report))
    np.savez_compressed(out/"wave-field.npz",x_m=sea.x[sea.ix],y_m=sea.y[sea.iy],
                        surface_z_m=surface,no_hull_z_m=no_hull,motion=driven,
                        no_feedback_motion=prescribed,no_hull_motion=baseline)
    (out/"physx-wave-checks.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2),flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    from isaacsim import SimulationApp
    app = SimulationApp({"headless":True,"hide_ui":True})
    try:
        run(args.output)
    finally:
        app.close()
