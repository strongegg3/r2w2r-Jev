# Titanic physics tasks in Isaac Sim

Reproduce three interactions from the Titanic example. Lift Rose's arms into Jack's hands on the bow, transfer the chain to a Sharpa pinch point, and advance the liner under its own wave load. Each experiment includes an intervention you can repeat and measure. The [original film and its production kit](https://github.com/real2worlds2real/real2worlds2real/tree/main/examples/titanic) document how the released edit was made. This companion contains new native simulations of those interactions.

[![Rose raises her arms as Jack reaches around her sleeves](preview/Bow_Cast_Triptych.jpg)](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-isaac-v28.1/Bow_Cast_RTX.mp4)

[Watch the new 3.5-second Isaac RTX render](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-isaac-v28.1/Bow_Cast_RTX.mp4) 路 [Download the complete source, inputs and recorded stages](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-isaac-v28.1/Titanic_Isaac_Physics_Tasks.zip)

## Open or run

Extract the complete ZIP. Open **`result/Bow_Cast.usdc`** or **`ocean/native/Liner.usda`** in Isaac Sim. Select `/World/Camera` for the published composition or orbit the stage and scrub the timeline. The cast spans 84 frames and the ship spans 96 frames, both at 24 fps. Preserve the relative folder layout when moving the stages.

For live solves, use Linux with an installed **Isaac Sim 5.1** Python environment, a supported NVIDIA GPU/driver, NumPy and SciPy. Use the Python executable or launcher that can import `isaacsim.SimulationApp`. From the extracted folder, with `ISAAC_PYTHON` pointing to that executable, run

```sh
python run_task.py --isaac-python "$ISAAC_PYTHON" --output outputs/titanic-native
```

From a repository checkout, one command downloads the hash-pinned archive and runs the same entry point.

```sh
python examples/titanic/isaac-tasks/reproduce.py --isaac-python "$ISAAC_PYTHON" --output outputs/titanic-native
```

Choose a new output directory for each run. Use `--task cast`, `--task handoff` or `--task ocean` for one experiment. Add `--render` for native RTX frames of the cast and the ship controls. Results include a newly built `cast/Bow_Cast.usdc`, two `handoff/*/motion.npz` traces and `ocean/Liner.usda`. To make the cast MP4 from fresh RGB images, use Python with Pillow and FFmpeg with libx264.

```sh
python assemble_cast.py --frames outputs/titanic-native/cast/rtx --out outputs/new-preview
```

## What to inspect

| Experiment | Matched intervention | Recorded result |
|---|---|---|
| Jack supports Rose's sleeves. Sixteen massive rigid bodies, fourteen spherical joints, pelvis stance supports and finite actuator torques drive the two upper bodies at 720 Hz. | Disable only the two palm-to-sleeve collision pairs. Keep the same targets, gains, gravity and initial conditions. | In a one-second hold Jack supplies 3.78 N upward on Rose's left sleeve and 3.73 N on her right. Both loads disappear in the control. The wrists settle 2.85 mm and 6.20 mm lower. [Contact comparison](evidence/contact-checks.json) |
| Rose transfers the 85-body jewel to a force-driven receiving hand at the original Sharpa grip point. The hands overlap their grasps for eight frames at 24 fps. Physics runs at 960 Hz. | Disable the receiving grasp and open Rose's grasp at the same frame. | Over the next half-second the pendant descends 0.039 m with the receiver and 1.228 m without. The full jewel's free-fall fit is 9.8104 m/s虏. [Handoff method](handoff/README.md) 路 [Numerical comparison](handoff/recorded/comparison.json) |
| The liner's native PhysX surge step exchanges load and displacement with a finite-depth spectral free surface. A previously solved gas field follows three funnel outlets. | Disable the force fed back from the water to the hull, and separately remove hull forcing from the free surface. | The ship travels 34.002 m over the shot. Removing the wave-load feedback changes final speed by 0.0102 m/s. The mean wave resistance is 17.9 kN. [Ship, waves and exhaust](ocean/README.md) |

The cast starts from the project's authored MakeHuman character surfaces and a Blender pose reference. PhysX computes the motion using torques, gravity, joints and inter-person contact. The preview maps body transforms to those meshes and deforms three garments with skin weights. Finger shapes and supported standing legs come from the artwork. The handoff uses timed grasp constraints on two dynamic grip proxies. The full robot's release scene lives in the original kit. The ship experiment models longitudinal motion and nonbreaking waves. Its 96-frame Mantaflow exhaust was baked independently and registered to the hull. The tests establish simulated loads and motion under those assumptions. The film footage provided composition guidance; it did not measure performer contact force, chain mass distribution or ship resistance. [Asset sources and credits](THIRD_PARTY.md)

## Trace the evolution and motion

Jack's first across-body approach put 402 N路s of accumulated impulse into Rose's torso. The revised target brings the arm around the outside. The unintended torso impulse falls to zero while both sleeve contacts carry load. The ZIP contains the failed run, the adopted run and the contact-disabled control in `evidence/{initial,production,control}`. Each `motion.npz` stores all link poses and applied torques, sampled contact impulses and the pose targets. Frame times are seconds; link matrices map homogeneous column vectors from local to world in metres. For the exact trace used when dressing the preview, see `result/visual-motion.npz`. Its body matrices are identical to the adopted run. The latter also records signed upward sleeve impulses.

The repository evolution ledger ran all three native solves and their comparison before adopting the revised procedure for this class of standing two-person performances. Inspect the [portable receipt](evidence/public-receipt.json), [review](scoped-review.json) and [reusable procedure](EXPERIENCE.md). To repeat that ledger run from the extracted task folder, point `FRAMEWORK` at the repository's `real2sim` directory and use a fresh records folder.

```sh
for step in recall propose run; do
  python evolve_case.py "$step" --framework "$FRAMEWORK" --root outputs/ledger --isaac-python "$ISAAC_PYTHON" || exit 1
done
python evolve_case.py review --framework "$FRAMEWORK" --root outputs/ledger --review scoped-review.json
python evolve_case.py status --framework "$FRAMEWORK" --root outputs/ledger
```

A separate [clean-directory check](evidence/entry-check.json) ran the combined entry point. Its three cast trajectory hashes and three report hashes matched the ledger.

The visual asset exporter, pose sampler, USD binding, renderer and MP4 assembly scripts are included. The shipped inputs allow an Isaac-only rerun. To re-export the authored look or targets, open the v27.1 `scenes/Bow/Bow_Original_With_Rails.blend` in Blender 4.5, invoke `export_targets.py` or `export_look.py` with `--actors` set to the v27.1 `project/v7/actors` folder, and pass the output with `--out`. [USD binding readback](evidence/stage-qa.json) 路 [RTX frame receipts](preview/render.json)
