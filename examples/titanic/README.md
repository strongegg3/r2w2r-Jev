# Titanic with Astra

A liner makes way at sunset. On the bow, Rose hands the Heart of the Ocean to a Dexmate robot. The camera follows the pendant as it breaks the surface, pulls the chain underwater and reaches the seabed.

## Final film · v31

[<img src="continuous/cover.jpg" width="265" alt="Rose and Jack at the bow at sunset">](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v31/Titanic_Continuous_Silent.mp4)

[Watch the 28-second film (MP4, silent)](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v31/Titanic_Continuous_Silent.mp4) · [Reproduce the film and revised shots](continuous/README.md) · [Download the v31 assets](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v31/Titanic_Continuous_Assets.zip)

The camera follows the pendant through first seabed contact in a single move. With Python 3.10+ and FFmpeg/ffprobe 6.1+, run this from the repository root to rebuild the 677-frame silent picture. The launcher checks each decoded frame and timestamp.

```sh
python examples/titanic/run.py continuous film
```

[Run the companion Isaac physics tasks for the bow embrace, the necklace handoff and the ship wake](isaac-tasks/README.md)

## Build the base scenes · v27.1

The original release supplies the base scenes used by v31. Its `scenes`, `assets`, `film` and `verify` commands remain available. [Original v27.1 film, scene assets and credits](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1)

Install **Python 3.10+** and **Blender 4.5 LTS**. Put `blender` on your PATH, or pass `--blender "/path/to/blender"`. In a checkout of Real2Worlds2Real, run

```sh
python examples/titanic/run.py
```

The first run downloads the pinned kit, checks its SHA-256 and installs the assets beside the source. It then constructs the necklace, renders the bow embrace, rebuilds the robot-release and underwater USD stages from recorded poses, and runs a new CPU gas simulation on the moving ship. Open **`outputs/titanic-scenes/scenes.json`** for the six scene paths. Open `ship/Ship_Exhaust.blend` in that output and scrub frames 1–96 to see three distinct plumes rise. The output also includes `bow.png`, `ship/preview.png` and the solver logs. Use a new output directory for each experiment. [Scene builder](source/tools/showcase.py) · [Gas solver](source/smoke/solve.py)

```sh
# Run the production exhaust grid instead of the quick CPU grid.
python examples/titanic/run.py scenes --quality production --output outputs/titanic-production

# Assemble the complete film from the six graded shots; requires FFmpeg and ffprobe 6.1+.
python examples/titanic/run.py film --output outputs/Titanic-silent.mp4

# Verify the installed production files against the release manifest.
python examples/titanic/run.py verify
```

For offline use, pass `--kit /path/to/Real2Worlds2Real_Titanic_Reproduction_Kit_Smoke.zip`. The ZIP is also a standalone project with English and Chinese guides. Extract it and run `python tools/showcase.py` there. For the film with your own cleared soundtrack, append `--audio my-mix.wav` to the film command. The public download contains the complete locked picture, 1080 × 1350 at 24 fps.

## What happens in each shot

| Film time | How it was made | What you can reproduce |
| --- | --- | --- |
| 0.00–4.00 s · liner | Isaac Sim 5.1 / PhysX moves the hull under thrust, drag and restoring forces. The bow-wave crest follows that trajectory. The distant ocean, wake and original film exhaust use procedural fields. | Inspect the hull's 34.04 m travel and the wake registration. The additional three-inlet Mantaflow experiment supplies a fresh gas solve, a middle-funnel-off control and an Isaac Sim viewing route. [Propulsion](source/project/v7/liner_sim.py) · [Wake](source/project/v8/ship/repair_wake.py) · [Exhaust check](source/smoke/check_exhaust.py) |
| 4.00–7.50 s · bow embrace | The two characters are posed and animated in Blender. The camera and rail occlusions were composed for the shot. | Rotate the editable scene and render a different frame. [Bow scene preview](source/scenes/preview.py) |
| 7.50–14.54 s · handoff and release | Animated grasp targets and assisted constraints transfer the chain. A driven Dexmate/Sharpa articulation releases the necklace in PhysX. | Scrub the handoff or re-create the release replay with its 85 necklace bodies and 107 robot link origins. [Handoff physics](source/project/v7/handoff_physics.py) · [Release replay](source/scenes/rebuild_release.py) |
| 14.54–25.71 s · impact, descent and contact | GPU PhysX particle water supplies the entry field. Bubbles are reconstructed and advected. Subsequent rigid-body solves apply buoyancy, drag and bed contact before the optical render. | Orbit the splash and chain. Frame 354 shows entry and frame 546 shows the pendant approaching the bed. Inspect or rerun the separate solver stages. [Particle entry](source/project/v6/physics/continue_water.py) · [Water replay](source/project/water_replay.py) · [Bed contact](source/project/v11/water/settle.py) |
| 25.71–28.21 s · end card | The final graded seabed shot carries the wordmark and URL. | Assemble all six shots and compare all 677 decoded frames with the picture-lock hashes. [Edit and verification](source/edit/assemble.py) |

The full kit contains the editable Blender sets, USD stages, separate shots, motion and fluid inputs, camera records, production measurements and asset credits. The production water run reported a peak joint-anchor error of **3.886 mm** against a **2 mm** target. The default build uses its saved motion and optical surfaces. A fresh production particle-water run requires Isaac Sim 5.1 and an NVIDIA GPU. The recorded actors, motion and reference observations document a film reconstruction; the project does not measure the physical movie prop underwater.

## Checks you can repeat

To move a camera and render fresh frames from the public Vega/Sharpa model and the production water data, follow the [four-shot rendering recipe](RENDERING.md). It includes the robot geometry conversion and actual CPU renders.

- The robot-release builder compares all 85 ornament poses and 107 link origins against the recording at each of 73 shot frames. The water builder checks 329 frames. In the clean build its maximum position difference was zero at the reported precision, and the maximum camera projection difference was 0.0002 pixels.
- The gas experiment has three sources and four solid funnel bodies. Turn off the middle source in the matched control and the mean integrated density above that opening drops from 48.128 to zero in relative density-volume units. [Control script](source/smoke/compare_sources.py) · [Four-second gas preview](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v27.1/Funnel_Exhaust.mp4)
- The film command verifies all 677 decoded frame hashes and timestamps. Its decoded sequence SHA-256 is `a91ee20c875524518c41f95f5c27ace0aa5a10d8c44612c8d8aa56aa13923016`.

Blender Cycles rendered the film imagery. The added gas simulation is available as a separate scene and four-second preview alongside the original picture. The kit's `ASSETS.md` identifies the MakeHuman and Poly Haven sources, optional robot assets, fonts, and audio inputs. [Reconstruction workflow](../../end_to_end/docs/reconstruction.md) · [Project homepage](https://real2worlds2real.github.io/)

For a new close-up of the manufacturer's robot exterior, the full Vega 1P / Sharpa assembly is available in the main project's robot inventory. The default replay draws the measured joint locations and fingertip positions. The optional visual converter reads the pinned assembly and preserves the link meshes and material assignments. [Pinned robot assembly and attribution](https://github.com/real2worlds2real/real2worlds2real/tree/576cbd561ad1853ee90b9a4c331d3029ee499687/real2sim/assets/robots/assemblies/vega_1p_sharpa) · [Blender visual converter](source/project/v6/asset/prepare_visual.py)
