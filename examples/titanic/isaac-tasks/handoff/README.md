# Rose hands the necklace to the Sharpa pinch point

The test starts with Rose carrying the released film's 85-body necklace. A second hand approaches the next grip point. Both hands carry the chain for eight frames, then Rose opens her grip. Disable the receiving grip to see what supports the pendant.

The solver runs one 960 Hz CPU PhysX TGS scene in Isaac Sim 5.1. Both hand proxies are dynamic rigid bodies. A force-limited Cartesian PD controller moves their pinch centres, and spherical joints represent the two closed grips. The receiver follows the Sharpa pinch-point trajectory from the original production. Its effective hand mass is 0.24 kg, and the Rose hand proxy uses 0.38 kg. This experiment studies load transfer with those grip proxies. The full Dexmate/Sharpa articulation and its release controller are documented in the [film example](https://github.com/real2worlds2real/real2worlds2real/tree/main/examples/titanic).

## Run both conditions

Run these commands from this source folder. Set `KIT` to the extracted [v27.1 reproduction kit](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1). Use Python with NumPy for input extraction and comparison. For the two solves, use the Python interpreter from Isaac Sim 5.1 with SciPy installed.

```sh
python prepare_inputs.py --kit "$KIT" --out inputs
"$ISAAC_PYTHON" run_handoff.py --input inputs --out runs/receive
"$ISAAC_PYTHON" run_handoff.py --input inputs --out runs/miss --no-catch
python check_transfer.py --receive runs/receive --miss runs/miss --out runs/comparison.json
```

The extractor checks both source hashes. It copies the standalone `project/v7/physics-96/necklace-support.usdc` layer, then reads the initial translation and orientation for each jewel body and both grip trajectories from `project/v7/physics-96/handoff.npz`. The new solver computes the later necklace poses. Each resulting `motion.npz` contains 67 timed poses and velocities for all 85 bodies, both hand positions and applied forces, the grip state, the articulated centre of mass, and joint error samples. Body poses store translation in metres followed by an XYZW quaternion.

## Reference measurements

| Measurement | Receiving grip enabled | Receiving grip disabled |
| --- | ---: | ---: |
| Incoming palm-centre miss before closing at frame 46 | 0.205 mm | 0.205 mm |
| Both grips engaged | Frames 46–53 | 0 frames |
| Pendant drop over 0.5 seconds after Rose opens at frame 54 | 0.0386 m | 1.2283 m |
| Fitted downward acceleration of the entire jewel in free fall | Supported | 9.8104 m/s² |

Positions before the catch matched across the two runs. The largest internal joint gap measured across the saved poses was 0.0123 mm. In the receiving condition the incoming grip point remained within 0.0035 mm of its attached chain link at saved frames after closure. The receiver follows a prescribed target, with a short alignment phase driven by the tracked chain link. This tests an assisted handoff. Finger friction, grasp planning, full-body balance and hand elasticity require different tests.
