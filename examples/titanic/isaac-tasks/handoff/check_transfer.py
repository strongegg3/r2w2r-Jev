"""Measure the effect of disabling only the incoming Sharpa grip in the original handoff."""
import argparse
import json
from pathlib import Path
import numpy as np


def compare(received, missed, output):
    with np.load(received/"motion.npz",allow_pickle=False) as a, np.load(missed/"motion.npz",allow_pickle=False) as b:
        targets_equal=np.array_equal(a["target_m"],b["target_m"])
        time=a["time_s"]
        positions=a["jewelry_world_xyzw"][:,:,:3]
        absent=b["jewelry_world_xyzw"][:,:,:3]
        rose,sharpa=a["held_links"]
        take=46; drop=54
        before=float(np.linalg.norm(positions[:take]-absent[:take],axis=2).max())
        grasp_gap=float(np.linalg.norm(positions[take:,sharpa]-a["hand_world_xyzw"][take:,1,:3],axis=1).max())
        main_fall=float(positions[drop,0,2]-positions[-1,0,2])
        missed_fall=float(absent[drop,0,2]-absent[-1,0,2])
        mask=time>time[drop]
        acc=float(2*np.polyfit(time[mask]-time[mask][0],b["jewelry_com_m"][mask,2],2)[0])
        residual=[]
        for axis in range(3):
            degree=2 if axis==2 else 1
            z=b["jewelry_com_m"][mask,axis];dt=time[mask]-time[mask][0]
            coef=np.polyfit(dt,z,degree);residual.append(float(np.max(np.abs(np.polyval(coef,dt)-z))))
        overlap=np.all(a["grips_closed"],axis=1).nonzero()[0].tolist()
        max_gap=float(max(a["apparent_anchor_gap_m"].max(),b["apparent_anchor_gap_m"].max()))
        flags={
            "two_runs_use_same_targets":targets_equal,
            "before_grasp_difference_below_1_mm":before<.001,
            "double_support_from_46_through_53":overlap==list(range(46,54)),
            "control_never_engages_receiver":bool(not b["grips_closed"][:,1].any()),
            "receiver_gap_below_3_mm":grasp_gap<.003,
            "original_85_chain_joints_within_2_mm":max_gap<.002,
            "received_pendant_vertical_excursion_below_0.15_m":abs(main_fall)<.15,
            "missed_pendant_falls_over_0.9_m_in_half_a_second":missed_fall>.9,
            "free_mass_centre_acceleration_within_0.3_m_s2_of_gravity":abs(acc+9.81)<.3,
        }
        report=dict(passed=all(flags.values()),gates=flags,pre_catch_position_diff_m=before,
            overlap_frames_zero_based=overlap,max_receiver_gap_m=grasp_gap,
            max_joint_anchor_gap_m=max_gap,accepted_pendant_drop_after_release_m=main_fall,
            missed_pendant_drop_after_release_m=missed_fall,missed_com_fitted_acceleration_m_s2=acc,
            max_com_ballistic_fit_residual_xyz_m=residual,free_duration_s=float(time[-1]-time[drop]))
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(json.dumps(report,indent=2))
    return report["passed"]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receive",type=Path,required=True)
    parser.add_argument("--miss",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    raise SystemExit(0 if compare(args.receive,args.miss,args.out) else 1)
