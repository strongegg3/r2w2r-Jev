"""Measure the three funnels and the plume from the distributed OpenVDB sequence."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import openvdb


HERE = Path(__file__).resolve().parent
MOUTHS = [(-45.15, 0, 40.2), (-12.15, 0, 40.2), (20.85, 0, 39.7), (53.85, 0, 39.7)]
PROOF_FRAMES = (1, 49, 96)


def slice_stats(mask, xyz, weights):
    w = weights[mask]
    if not len(w):
        return {"concentration_volume_m3": 0.0, "mean_height_m": None}
    return {"concentration_volume_m3": float(w.sum()), "mean_height_m": float(np.average(xyz[mask, 2], weights=w))}


def measure(path, sections):
    grid = openvdb.read(str(path), "density")
    low, high = np.asarray(grid.evalActiveVoxelBoundingBox())
    shape = high - low + 1
    if np.any(shape <= 0) or grid.activeVoxelCount() == 0:
        raise ValueError(f"No active density in {path.name}")
    density = np.empty(tuple(shape), dtype=np.float32)
    grid.copyToArray(density, tuple(map(int, low)))
    if not np.isfinite(density).all() or density.min() < 0:
        raise ValueError(f"Invalid concentration in {path.name}")
    origin = np.asarray(grid.transform.indexToWorld((0, 0, 0)))
    axes = np.stack([np.asarray(grid.transform.indexToWorld(tuple(axis))) - origin for axis in np.eye(3)])
    cell_volume = abs(float(np.linalg.det(axes)))
    if not np.isfinite(cell_volume) or cell_volume <= 0:
        raise ValueError(f"Invalid voxel transform in {path.name}")
    weights = density[density > 0].astype(np.float64) * cell_volume
    if not len(weights):
        raise ValueError(f"No positive tracer in {path.name}")
    ijk = np.column_stack(np.nonzero(density > 0)) + low
    xyz = ijk @ axes + origin
    metrics = {
        "active_voxels": int(grid.activeVoxelCount()),
        "positive_voxels": int(len(weights)),
        "cell_volume_m3": cell_volume,
        "concentration_volume_m3": float(weights.sum()),
        "centroid_m": np.average(xyz, axis=0, weights=weights).tolist(),
        "array_sha256": hashlib.sha256(density.tobytes()).hexdigest(),
    }
    if sections:
        x, y, z = xyz.T
        half_cell_z = 0.5 * sum(abs(axes[:, 2]))
        mouths = []
        for cx, cy, cz in MOUTHS:
            opening = ((x-cx)/4.05)**2 + ((y-cy)/2.94)**2 <= 1
            above_lip = (z >= cz - half_cell_z) & (z <= cz + 3.0)
            w = weights[opening & above_lip]
            mouths.append({"center_m": [cx, cy, cz], "concentration_volume_m3": float(w.sum()),
                           "peak_concentration": float(w.max()/cell_volume) if len(w) else 0.0})
        metrics["outlet_sections"] = mouths
        cx, _, cz = MOUTHS[0]
        metrics["forward_funnel"] = {
            "upwind": slice_stats((x >= cx-24) & (x < cx-12), xyz, weights),
            "near": slice_stats((x >= cx-2) & (x < cx+4), xyz, weights),
            "downwind": slice_stats((x >= cx+12) & (x < cx+24), xyz, weights),
            "above_lip": slice_stats((x >= cx-2) & (x < cx+24) & (z >= cz+3), xyz, weights),
        }
    return metrics


def check(folder):
    with_sections = {}
    samples = []
    for f in range(1, 97):
        path = folder / f"Exhaust_{f:04}.vdb"
        data = measure(path, f in PROOF_FRAMES)
        if f in PROOF_FRAMES:
            with_sections[str(f)] = data
        samples.append(data)
    counts = [r["active_voxels"] for r in samples]
    tracer = [r["concentration_volume_m3"] for r in samples]
    changes = sum(a["array_sha256"] != b["array_sha256"] for a,b in zip(samples, samples[1:]))
    if changes == 0:
        raise ValueError("The VDB concentration array did not change across the shot")
    for frame, sample in with_sections.items():
        for i, source in enumerate(sample["outlet_sections"][:3], 1):
            if source["concentration_volume_m3"] == 0:
                raise ValueError(f"Frame {frame}: no exhaust at working outlet {i}")
        zones = sample["forward_funnel"]
        if zones["downwind"]["concentration_volume_m3"] <= zones["upwind"]["concentration_volume_m3"]:
            raise ValueError(f"Frame {frame}: forward funnel has no aft plume signature")
        if zones["above_lip"]["concentration_volume_m3"] == 0:
            raise ValueError(f"Frame {frame}: no exhaust three metres above the forward lip")
    return {
        "frame_range": [1,96], "files_read": len(samples), "successive_changed_arrays": changes,
        "active_voxels_min_max": [min(counts),max(counts)],
        "concentration_volume_m3_min_max": [min(tracer),max(tracer)],
        "active_voxels_by_frame": counts, "concentration_volume_m3_by_frame": tracer,
        "notes": [
            "Density is a relative tracer. Its volume integral is not kilograms of soot.",
            "Coordinates and integrals come from each VDB's own index-to-world transform, in ship-local metres.",
            "Mouth probes use the modeled 4.05 by 2.94 m ellipse; voxel centers span the rim (half-cell tolerance) to 3 m above it.",
            "The fourth probe reports concentration only. A downwind passing plume can cross an inactive funnel; source status requires the independent emitter configuration.",
            "Upwind/downwind slabs lie 12 to 24 m either side of the forward funnel; the near slab lies -2 to +4 m. None includes a second working funnel.",
            "These density probes measure plume placement. Actual velocities and pressure integration belong to the solver.",
        ],
        "proof_frames": with_sections,
    }


def check_sources(blend, motion_path):
    """Inspect the actual Mantaflow scene independently of the solve.py declarations."""
    import bpy
    from mathutils import Quaternion

    bpy.ops.wm.open_mainfile(filepath=str(blend.resolve()))
    scene = bpy.context.scene
    emitters = []
    domains = []
    colliders = []
    for obj in scene.objects:
        for mod in obj.modifiers:
            if mod.type != "FLUID":
                continue
            if mod.fluid_type == "DOMAIN" and mod.domain_settings.domain_type == "GAS":
                domains.append(obj)
            if mod.fluid_type == "FLOW" and mod.flow_settings.flow_behavior in ("INFLOW", "GEOMETRY"):
                emitters.append((obj,mod.flow_settings))
            if mod.fluid_type == "EFFECTOR" and mod.effector_settings.effector_type == "COLLISION":
                colliders.append(obj.name)
    if len(domains) != 1 or len(emitters) != 3:
        raise ValueError(f"Unexpected gas domain / emitter count: {len(domains)} / {len(emitters)}")
    with np.load(motion_path,allow_pickle=False) as motion:
        ship_positions, ship_rotations = motion["xyz_m"], motion["quat_xyzw"]
    first = scene.frame_end - len(ship_positions) + 1
    found = {}
    permitted = np.asarray(MOUTHS)
    for i,(pos,quat) in enumerate(zip(ship_positions,ship_rotations)):
        scene.frame_set(first+i)
        rotation = np.asarray(Quaternion((quat[3],quat[0],quat[1],quat[2])).normalized().to_matrix())
        for obj,settings in emitters:
            if settings.flow_type != "SMOKE" or not settings.use_inflow or not settings.use_initial_velocity:
                raise ValueError(f"Unexpected or disabled flow at {obj.name}, frame {first+i}")
            # The published solver uses ten metres per Blender unit, with its
            # inertial coordinate origin at world (0,0,40) m.
            world_m = 10.0*np.asarray(obj.matrix_world.translation) + (0,0,40.0)
            local_m = (world_m-pos) @ rotation
            distances = np.linalg.norm(permitted-local_m,axis=1)
            rim = int(np.argmin(distances))+1
            info = found.setdefault(obj.name, {"outlet":rim,"maximum_mount_residual_m":0.0,
                                              "density":float(settings.density),"temperature":float(settings.temperature)})
            if "emitter_center_offset_from_mount_m" not in info:
                bounds = np.asarray(obj.bound_box)
                info["emitter_center_offset_from_mount_m"] = ((bounds.min(axis=0)+bounds.max(axis=0))*5.0).tolist()
            if info["outlet"] != rim:
                raise ValueError(f"Emitter moved between funnels: {obj.name}")
            info["maximum_mount_residual_m"] = max(info["maximum_mount_residual_m"],float(min(distances)))
    if sorted(v["outlet"] for v in found.values()) != [1,2,3]:
        raise ValueError("Expected inflows in the first three funnels only")
    if any(v["maximum_mount_residual_m"] > 0.001 for v in found.values()):
        raise ValueError("A gas source misses the measured moving rim by over 1 mm")
    return {"native_domain":domains[0].name, "timeline_warmup_frames":first-1,
            "checked_motion_frames": len(ship_positions), "active_emitters":found,"fourth_funnel_has_inflow":False,
            "native_collision_effectors":sorted(colliders)}


def check_native(folder, raw_folder):
    """Compare viewer density to its native field and sample the gas's vertical velocity."""
    summary = {}
    for f in PROOF_FRAMES:
        released = openvdb.read(str(folder / f"Exhaust_{f:04}.vdb"), "density")
        raw_f = int(released.metadata["native_frame"])
        path = str(raw_folder / f"fluid_data_{raw_f:04}.vdb")
        native = openvdb.read(path, "density")
        bounds = np.asarray([native.evalActiveVoxelBoundingBox(), released.evalActiveVoxelBoundingBox()])
        low, high = bounds[:,0].min(axis=0), bounds[:,1].max(axis=0)
        shape = tuple(high-low+1)
        old = np.empty(shape,np.float32)
        new = np.empty(shape,np.float32)
        native.copyToArray(old, tuple(map(int,low)))
        released.copyToArray(new, tuple(map(int,low)))
        old[old < 0.002] = 0
        error = float(np.max(abs(old-new)))
        if error != 0:
            raise ValueError(f"Frame {f}: published density differs from the thresholded native field")
        ijk = np.column_stack(np.nonzero(new))
        origin = np.asarray(released.transform.indexToWorld(tuple(map(int,low))))
        basis = np.stack([np.asarray(released.transform.indexToWorld(tuple(low+axis))) - origin for axis in np.eye(3)])
        xyz = ijk @ basis + origin
        cx, cy, cz = MOUTHS[0]
        rim = (((xyz[:,0]-cx)/4.05)**2 + ((xyz[:,1]-cy)/2.94)**2 <= 1) & (xyz[:,2] >= cz) & (xyz[:,2] < cz+3)
        velocity = np.empty((*shape,3),np.float32)
        openvdb.read(path,"velocity").copyToArray(velocity,tuple(map(int,low)))
        # This is the sign and magnitude in *native solver velocity units*;
        # no assumed conversion to a measured exhaust speed in m/s.
        indices = tuple(ijk[rim].T)
        mean_vertical = float(np.average(velocity[...,2][indices],weights=new[indices]))
        if mean_vertical <= 0:
            raise ValueError(f"Frame {f}: expected upward velocity at the forward outlet")
        summary[str(f)] = {"native_solver_frame":raw_f,"max_published_density_error_after_cutoff":error,
                           "concentration_weighted_native_vertical_velocity_at_forward_rim":mean_vertical}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, default=HERE/"frames")
    parser.add_argument("--out", type=Path, help="Optional JSON report destination")
    parser.add_argument("--solver", type=Path, default=HERE/"Funnel_Gas.blend", help="Mantaflow production .blend")
    parser.add_argument("--native-cache", type=Path, help="Optional native cache/data folder from the production bake")
    if "--" in sys.argv:
        args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    else:
        args = parser.parse_args([] if "blender" in Path(sys.argv[0]).stem.lower() else sys.argv[1:])
    result = check(args.frames)
    result["source_check"] = check_sources(args.solver, HERE.parent/"scenes/Ship/ship-motion.npz")
    if args.native_cache:
        result["native_check"] = check_native(args.frames, args.native_cache)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(f"Read {result['files_read']} frames, {result['successive_changed_arrays']} differing consecutive fields.")
    for frame, sample in result["proof_frames"].items():
        probes = [round(m["peak_concentration"],4) for m in sample["outlet_sections"]]
        zones = sample['forward_funnel']
        print(f"Frame {frame}: four rim peaks {probes}, near / aft center heights "
              f"{zones['near']['mean_height_m']:.2f} / {zones['downwind']['mean_height_m']:.2f} m")


if __name__ == "__main__":
    main()
