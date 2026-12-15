"""Check a native contact-on/contact-off pair. Optionally compare the rejected choreography."""
import argparse
import json
from pathlib import Path

import numpy as np


def read_run(path):
    with np.load(path / "motion.npz", allow_pickle=False) as data:
        arrays = {key: data[key] for key in data.files}
    report = json.loads((path / "physics.json").read_text(encoding="utf8"))
    return arrays, report


def torso_load(report):
    return sum(value for name, value in report["impulse_by_pair_ns"].items()
               if "Rose/torso" in name and name.startswith("Rose/torso + Jack/"))


def check(nominal, control, initial, out):
    active, physics = read_run(nominal)
    free, free_physics = read_run(control)
    times = active["time_s"]
    names = list(active["names"])
    if len(times) != 84 or len(names) != 16 or not np.allclose(np.diff(times), 1/24):
        raise ValueError("Expected the 84-frame, 24 Hz bow reference and sixteen simulated links")
    for key in ("names", "time_s", "reference_world_m", "target_world_m", "joint_names"):
        if not np.array_equal(active[key], free[key]):
            raise ValueError(f"A different {key} was used in the control")
    if physics.get("approach") != free_physics.get("approach"):
        raise ValueError("Contact controls require the same approach and gains")
    if free_physics["condition"] != "palm contacts disabled" or physics["condition"] != "palm contacts enabled":
        raise ValueError("Pass the nominal directory before the matched disabled-palm control")
    measured = active["world_m"][:,:,:3,3]
    other = free["world_m"][:,:,:3,3]
    if not np.isfinite(measured).all() or not np.isfinite(other).all():
        raise ValueError("Both motion arrays must be finite")
    # Each impulse row covers the interval beginning at that shot frame; exclude
    # the last row, which contains only the final simulation step.
    hold = slice(-25, -1)
    fps = physics["fps"]
    palms = active["contact_impulse_ns"][:-1] * fps
    unsupported = free["contact_impulse_ns"][:-1] * fps
    lift = {}
    for actor in ("Rose", "Jack"):
        for side in ("L", "R"):
            k = names.index(f"{actor}/{side}_hand")
            lift[f"{actor}/{side}"] = float(measured[-1,k,2] - measured[0,k,2])
    wrist = [names.index("Rose/L_hand"), names.index("Rose/R_hand")]
    difference = measured[hold][:,wrist,2]-other[hold][:,wrist,2]
    force = active["contact_impulse_ns"][hold].mean(axis=0)*fps
    upwards = active["upward_sleeve_impulse_ns"][hold].mean(axis=0)*fps
    before = float(np.linalg.norm(measured[:12]-other[:12],axis=2).max())
    contacts = (palms > .1).sum(axis=0)
    max_gap = max(physics["maximum_joint_pivot_gap_m"], free_physics["maximum_joint_pivot_gap_m"])
    gates = {
        "wrist_raise_over_0.20_m_for_both_actors": min(lift.values()) > .20,
        "unintended_trunk_impulse_below_1_Ns": torso_load(physics) < 1.,
        "supported_frames_per_side_at_least_24": bool(np.all(contacts >= 24)),
        "hold_upward_load_exceeds_0.5_N_per_sleeve": bool(np.all(upwards > .5)),
        "disabled_pair_force_below_0.0001_N": float(unsupported.max()) < .0001,
        "rose_hands_higher_with_support_by_at_least_1_mm": bool(np.all(difference.mean(axis=0) > .001)),
        "precontact_motion_matches_within_1_mm": before < .001,
        "joint_pivots_within_2_mm": max_gap < .002,
    }
    result = {
        "frames": len(times), "names": ["left", "right"], "physics_hz": physics["hz"],
        "first_supported_frame_zero_based": [
            int(np.flatnonzero(palms[:,i]>.1)[0]) if np.any(palms[:,i]>.1) else None for i in range(2)],
        "wrist_raise_m": lift, "supported_frames": contacts.tolist(),
        "mean_hold_palm_force_N": force.tolist(), "mean_hold_upward_force_on_Rose_N": upwards.tolist(),
        "control_peak_palm_force_N": unsupported.max(axis=0).tolist(),
        "rose_mean_supported_minus_control_wrist_height_mm": (difference.mean(axis=0)*1000).tolist(),
        "precontact_maximum_position_difference_m": before, "maximum_joint_gap_m": max_gap,
        "audited_frames_for_hold_zero_based_inclusive": [len(times)-25, len(times)-2],
        "jack_on_rose_trunk_impulse_Ns": torso_load(physics),
        "gates": gates,
    }
    if initial:
        _, rejected = read_run(initial)
        result["rejected_initial"] = {
            "jack_on_rose_trunk_impulse_Ns": torso_load(rejected),
            "wrist_raise_m": rejected["final_wrist_lift_m"],
            "maximum_angular_speed_rad_s": rejected["max_angular_speed_rad_s"],
            "change": "Jack reaches around the outside of the torso and Rose uses lower shoulder and elbow gains.",
        }
        gates["initial_collision_exceeds_final_by_over_10_Ns"] = torso_load(rejected) > torso_load(physics)+10.
    result["passed"] = all(gates.values())
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
    print(json.dumps(result, indent=2))
    return result["passed"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nominal", type=Path, required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--initial", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(0 if check(args.nominal,args.control,args.initial,args.out) else 1)
