# Render the handoff, release, splash and seabed

These four frames were rendered from the public robot model and the recorded dynamics at 216 × 270 pixels, two samples per pixel, on CPU. They show the authored handoff, robot release, impact and settled necklace. The release's six graded video shots include subsequent lighting, character and editorial refinements.

![Four CPU renders using the public models and production caches](render-checks.png)

Run `python examples/titanic/run.py assets` from the repository root, then change to `examples/titanic/source/project`. From a standalone ZIP, change directly to its `project` directory. The following commands use Python, NumPy, SciPy, usd-core and Blender 4.5 LTS.

```sh
git clone --filter=blob:none --no-checkout https://github.com/real2worlds2real/real2worlds2real.git external/real2worlds2real
git -C external/real2worlds2real sparse-checkout init --cone
git -C external/real2worlds2real sparse-checkout set real2sim/assets/robots/assemblies/vega_1p_sharpa real2sim/configs/robots real2sim/src
git -C external/real2worlds2real checkout 576cbd561ad1853ee90b9a4c331d3029ee499687
python -m pip install numpy scipy usd-core
python v6/asset/prepare_visual.py
python v9/water/unpack_surfaces.py
```

The robot converter reads the original assembly's 91 meshes. The surface exporter reconstructs 115 sampled liquid surfaces from the included USD. At the selected impact frame, the recovered surface has 54,921 vertices and 109,139 triangles. The bubble cache retains its separate 480 Hz timebase. Collect images in new output directories when changing the settings.

```sh
blender -b asset/Heart_of_the_Ocean.blend --python-exit-code 1 -P v7/handoff.py -- --cpu --frames 46 --width 216 --height 270 --samples 2 --out runs/transfer
blender -b asset/Heart_of_the_Ocean.blend --python-exit-code 1 -P v9/air/render.py -- --cpu --frames 52 --width 216 --height 270 --samples 2 --out runs/release
blender -b asset/Heart_of_the_Ocean.blend --python-exit-code 1 -P v11/edit/optics.py -- --cpu --look release --frames 370 --width 216 --height 270 --samples 2 --out runs/impact
blender -b asset/Heart_of_the_Ocean.blend --python-exit-code 1 -P v11/water/shoot_bed.py -- --plan v11/water/take.json --cpu --frames 650 --width 216 --height 270 --samples 2 --out runs/bed
```

The first two commands accept shot-local frame numbers. Frame 52 of the release corresponds to film frame 328. The last two commands use film frame numbers directly. To change the original grasp targets or rerun the contact dynamics, follow `project/robot-and-optics.md` in the kit with Isaac Sim 5.1. The handoff and release use separate PhysX solves. At their cut the pendant centers align to 0.58 pixels in camera space and their three-dimensional orientations differ by 72.28°. [Handoff solver](source/project/v7/handoff_physics.py) · [Release solver](source/project/v6/physics/sharpa_air.py) · [Coordinate registration](source/project/v6/physics/register_shot.py)
