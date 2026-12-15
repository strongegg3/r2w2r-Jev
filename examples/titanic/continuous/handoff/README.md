# Rose hands the necklace to Dexmate

Rebuild the two shots at 7.50–14.54 seconds in the 24 fps portrait film. The default command renders the handoff close-up at 9.67 seconds and the release at 13.67 seconds on CPU. It also creates an editable Blender scene for all 96 handoff frames.

From the repository root, install the base kit with `python examples/titanic/run.py assets`, extract the matching continuous-shot supplement, and run the command below. Use Python 3.10+ and Blender 4.5.15 LTS for the closest match. Blender supplies NumPy and OpenUSD. Pass `--blender /path/to/blender` if needed.

```sh
python examples/titanic/continuous/handoff/reproduce.py \
  --project examples/titanic/source/project \
  --assets /path/to/supplement/project \
  --output outputs/titanic-handoff-preview
```

Open `Handoff.blend` and scrub frames 1–96. PNG names use zero-based indices. Handoff frame 0 is film frame 180. Air frame 0 is film frame 276. The two preview files are `handoff/frame_0052.png` and `air/frame_0052.png`.

For all 169 ungraded exposures, run the same command with a fresh output directory and `--quality production`. It renders 1080 × 1350 pixels in Cycles with 40 samples for the handoff and 42 for the air shot. Production defaults to OptiX. Use `--device cpu` for the same frame count on CPU. To inspect particular frames at either quality, use comma-separated indices such as `--handoff-frames 42,46,52,55 --air-frames 0,52,60`.

## Geometry and motion

- **Handoff, frames 180–275.** Rose's performance, including her release of the chain, is authored animation. Contact-assisted PhysX motion supplies the initial handoff trajectory. The delivered take has geometric corrections on all 85 necklace bodies, articulated Sharpa fingers and Rose's fingertip. The stage contains the shot camera, lights, animated fingers and baked poses of all 85 necklace bodies. During local frames 46–95 the Sharpa thumb and index pads hold setting 041. The shot's rendered surfaces passed the 96-frame rigid-shell/chain intersection check. The largest sampled overlap between a neighboring setting and a soft pad is 0.7073 mm. [Handoff solver](../../source/project/v7/handoff_physics.py) · [Contact measurements](contact-audit.json)
- **Air, frames 276–348.** The public kit supplies the driven robot articulation, camera clock and 480 Hz PhysX release of the necklace. The supplement supplies the final world transforms of 32 hand links at the 73 shutter times. The renderer writes those values into a temporary copy of the robot cache. The original release time, 85-body necklace trajectory and camera poses are preserved. The corrected fingers are visible through film frame 334. The production edit reused its existing plates for frames 335–348, after those fingers left the frame. This example renders all 73 exposures directly. [Physical release solver](../../source/project/v6/physics/sharpa_air.py) · [Air renderer](../../source/project/v9/air/render.py)

The geometry-free sockets in `Handoff_Actors.blend` retain their animation and material slots. At runtime the launcher reads the public robot assembly at revision `576cbd561ad1853ee90b9a4c331d3029ee499687` from the repository's Git objects, runs the kit's visual converter, and verifies the vertex coordinates, face topology and material indices for all 91 reconstructed meshes. For a shallow clone or an offline source distribution, pass `--assembly path/to/vega_1p_sharpa.usd` with its sibling `configuration/` directory, or `--visual path/to/sharpa_visual.usdc` produced by the same converter. [Robot source and attribution](https://github.com/real2worlds2real/real2worlds2real/blob/576cbd561ad1853ee90b9a4c331d3029ee499687/real2sim/assets/robots/assemblies/vega_1p_sharpa/ATTRIBUTION.md) · [Public converter](../../source/project/v6/asset/prepare_visual.py)

In a shallow clone, run `git fetch --depth=1 origin 576cbd561ad1853ee90b9a4c331d3029ee499687` before the preview. For a source ZIP, obtain the assembly once on a connected machine using these commands, then copy the assembly directory for offline use.

```sh
git clone --filter=blob:none --no-checkout https://github.com/real2worlds2real/real2worlds2real.git upstream-robot
git -C upstream-robot sparse-checkout set real2sim/assets/robots/assemblies/vega_1p_sharpa
git -C upstream-robot checkout --detach 576cbd561ad1853ee90b9a4c331d3029ee499687
```

Append `--assembly upstream-robot/real2sim/assets/robots/assemblies/vega_1p_sharpa/vega_1p_sharpa.usd` to the preview command.

The handoff template comes from the approved production stage with SHA-256 `70544c8225d211db1b9d1cc37b907ec6d648287bb39856e519c253729ba900bd`. Its character and environment inputs have the same credits as the base kit. The archive's `scenes/credits/MakeHuman_sources.json`, `scenes/credits/MakeHuman_CC0.txt` and `scenes.md` identify the models, textures and lighting. The two required supplemental files are listed by checksum. [Supplement inputs](inputs.json)
