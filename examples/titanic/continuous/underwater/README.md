# Underwater necklace motion and photography

This module rebuilds the slow-motion settlement and the underwater camera move across first seabed contact. It includes the Isaac Sim continuation recipe, its recorded trajectory, both Cycles scene entry points and the exposure mix. Frame numbers count from zero in the 677-frame, 24 fps edit.

## Quick check

Run these commands from `examples/titanic`. Install Python, NumPy, SciPy and Pillow. Extract the companion assets and replace `/path/to/assets/project` with their `project` directory. The launcher accepts that directory as `--project` when it already contains the hydrated public files and the companion data together.

```sh
python run.py assets
python continuous/underwater/reproduce.py plan --project source/project --assets /path/to/assets/project --output outputs/underwater
```

The launcher verifies 37 inputs against SHA-256 checksums, stages the selected inputs in the output directory and recomputes both camera plans. Open `outputs/underwater/camera/checks.json` for numerical errors against the recorded take. `camera/bridge/bridge.npz` includes the native time, all 85 rigid transforms, both cameras, projection type and clipping distance for each exposure from 535 through 562. `verify` checks the input files alone. [Pinned inputs](inputs.json)

## Run the physics

Use a Linux NVIDIA Isaac Sim 5.1 environment with NumPy and SciPy. Give `--isaac-python` the interpreter or the standalone Isaac Sim `python.sh`. The launcher also uses NumPy and SciPy in the Python environment running the command.

```sh
python continuous/underwater/reproduce.py solve --project source/project --assets /path/to/assets/project --output outputs/underwater-solve --isaac-python /path/to/isaac-sim/python.sh
```

The included entry state comes from a 4,163,684-particle PhysX acquisition. The continuation takes over at 0.650 seconds and preserves the first 79 recorded samples. It recomputes all subsequent poses using a 960 Hz rigid-body solve and writes 603 samples at 120 Hz. This command starts at the checkpoint. The public example documents the earlier particle-water experiment. [Public reconstruction and rendering guide](../../RENDERING.md)

The model contains a 22.57 g pendant and 84 links with a combined mass of 6.75 g. Gravity, CAD-volume buoyancy, orientation-dependent drag, prescribed sheared water flow, 85 constraints and seabed contact determine the continued motion. The selected solve records the pendant's first seabed impulse at 1.40521 seconds and the upper link `Link_042` at 1.97917 seconds. Fluid velocities after the handoff and the prop material parameters are reconstruction assumptions. The movie clock includes slow motion. [Solver](source/v29/bed-physics/settle_trials.py) · [Numerical measurements](source/v29/bed-physics/score_motion.py)

`solve/motion.npz` contains the new simulation. `solve/model.json` records contact times and parameters. `solve/score.json` gives geometric and settling measurements, and `solve/comparison.json` measures deviations from the recorded trajectories. Pose-level drift can vary with the PhysX build and platform. Camera and photography commands use the archived take so the original image timing can be studied independently.

## Render the contact transition

Install Blender 4.5.15 and FFmpeg with the FFV1 encoder on PATH. Cycles uses OptiX by default. `--cpu` selects CPU rendering. The marine set includes the robot and its deck. Prepare the original visual assembly with OpenUSD and the converter in the hydrated public source. The official assembly snapshot includes the vendor license and attribution. [Vega 1P and Sharpa at the production revision](https://github.com/real2worlds2real/real2worlds2real/tree/576cbd561ad1853ee90b9a4c331d3029ee499687/real2sim/assets/robots/assemblies/vega_1p_sharpa)

```sh
python source/project/v6/asset/prepare_visual.py --asset /path/to/vega_1p_sharpa/vega_1p_sharpa.usd --out outputs/sharpa_visual.usdc
python continuous/underwater/reproduce.py render --project source/project --assets /path/to/assets/project --output outputs/underwater-render --robot-visual outputs/sharpa_visual.usdc
```

The default render produces 26 frames at 1080 × 1350 and assembles `underwater-transition.mkv`, a silent, graded lossless clip. Append `--blender /path/to/blender` to select an executable. For an editable single exposure, add `--first 547 --last 547` and choose a fresh output directory. The two PNGs in `plates/bridge-marine` and `plates/bridge-studio` then show the same camera and geometry under the two lighting setups.

| Film frames | What the renderer uses |
| --- | --- |
| 462–535 | Original marine set and measured wide camera |
| 536–543 | Marine light, continuous contact camera |
| 544–556 | Co-projected marine and studio exposures, blended in display-linear light over the 543–557 interval |
| 557–561 | Studio light, continued contact camera |
| 562–676 | Studio set and the approved macro settling camera |

`--first 462 --last 676` produces the longer uncaptioned negative. The graphic credit, sound and full-film conform belong to the editorial step. The public example supplies the reference recording's shots and editorial guides. The companion includes only the production input files needed for this revision. [Public example](../../README.md) · [Camera bridge](source/v31/edit/contact_bridge.py) · [Exposure mix](source/v31/edit/grade_bridge.py)

## Source and verification

Public scripts, water-entry state and the CC0 marine HDR come from the pinned Titanic reproduction kit. The supplemental CAD optics, physical continuation and camera plans are Real2Worlds2Real production assets. The extra package includes the exact end-of-entry surface used by the wide shot and the optical boundary used by the macro bench. [Project attribution and source notes](../../README.md) · [Released Titanic production kit](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1)

The contact bridge preserves the same rigid-body positions and quaternions in both sets through a fixed change of world coordinates. In the reference run their projections differed by less than 0.000001 pixel. The measured necklace bounds had at least 78 pixels of side clearance at the production resolution. An independent solve on the production Isaac Sim 5.1 build reproduced the recorded motion file byte for byte. The graded transition from the original 26 frames of available lighting plates also reproduced every decoded frame of the archived transition. The physical-time cache and the PNGs allow the motion, cut and lighting to be inspected separately.
