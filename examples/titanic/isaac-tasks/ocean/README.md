# Ship, free surface and exhaust

Open `native/Liner.usda` in Isaac Sim 5.1, select `/World/Camera` and scrub frames 1–96 at 24 fps. It references the included `Ship_Wave.usdc`, the original ship artwork, a time-dependent water mesh and three plumes. The visible height field is stored in metres, including the incident sea and the contribution induced by the hull. The camera renders use the measured temporal samples at their natural height.

## What drives the motion

The ship has one active degree of freedom, longitudinal surge. Isaac Sim reads its position and velocity every 1/24 s, advances the hull under thrust, axial drag and the wave load, and supplies the new position to the free-surface calculation. The original ship supplied the 269 m waterline stations, 52 million kg mass, 8.6 m/s initial speed and 2.6 MN thrust. Vertical balance, pitch, roll and breaking are outside this experiment.

The free surface uses linear, finite-depth potential flow. For each spatial Fourier mode, the solver advances

```
eta_tt + g k tanh(kh) eta = -k tanh(kh) p_hat / rho
Fx = -integral p (partial eta / partial x) dA
```

The pressure footprint translates with the hull and represents the wave-making load. The load magnitude, 40 m depth and three incident-wave modes are reconstruction choices. Water density is 1,025 kg/m³ and gravity is 9.81 m/s². The method uses a 1,664 × 1,024 m periodic numerical domain, exact free propagation of each linear mode, midpoint pressure evaluation, and 20 s of lead-in from a small incident sea. The published check region spans 560 × 320 m. The free surface transfers its instantaneous slope-integrated reaction to the next rigid-body step. This model omits viscous free-surface breaking, foam, spray, capillarity and wind evolution. The engineering setting and pressure-distribution approach are discussed by [Li and Ellingsen](https://arxiv.org/abs/1511.02610) and in [A Fourier Galerkin method for ship waves](https://www.sciencedirect.com/science/article/pii/S0029801823001804).

The additional v27 Mantaflow gas solve provides the three-funnel exhaust, born at three independent moving outlets. Its density samples were already exported in hull coordinates. At each frame the old-to-new world registration is the inverse old hull transform followed by the new hull transform (USD row-vector convention). All 96 native and 96 RTX display fields resolve. The new trajectory carries this cached gas visually; gas pressure does not alter the ship and the new trajectory does not recompute the gas. The smoke and sea have their own solvers. The v27 smoke guide includes the matched middle-funnel-off experiment.

## Repeat

Run these commands from this directory, using a new output directory. The lightweight reference takes Python 3.10+ and NumPy. `wave_stage.py` also needs OpenUSD (the `usd-core` Python package). `plot_wake.py` uses Matplotlib.

```sh
python ship_waves.py output/reference
python wave_stage.py output/reference/wave-field.npz output/reference/Ship_Wave.usdc
python plot_wake.py output/reference/wave-field.npz output/reference/wake.png
```

The standalone stage above includes a ship-shaped proxy built from the film's waterline stations. For the production artwork, pass `--ship-geometry /path/to/v27/scenes/Ship/Atlantic_geometry.usdc` when building the stage. The exporter embeds the hull geometry and material bindings and removes the old smoke elements. Use the `python` supplied with Isaac Sim 5.1 to run the online PhysX experiment. Then assemble the complete ship, wave and smoke stage with the [official v27.1 reproduction ZIP](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1).

```sh
python isaac_wave_ship.py output/native
python wave_stage.py output/native/wave-field.npz output/native/Ship_Wave.usdc --ship-geometry /path/to/v27/scenes/Ship/Atlantic_geometry.usdc
python attach_exhaust.py /path/to/Real2Worlds2Real_Titanic_Reproduction_Kit_Smoke.zip output/native/Ship_Wave.usdc output/native/Liner.usda
python wake_rtx.py output/native/wave-field.npz output/native/Liner.usda output/frames --frame 72
```

The last command uses Isaac RTX path tracing. For each exposure it binds the selected VDB to a fresh, static NVIDIA IndeX material in the Kit session. This lets RTX resolve the frame-specific volume on systems that cache animated MDL asset inputs. It renders the full field, then the incident-only water surface under the same ship, as well as a smoke-hidden view when a gas layer is present. The entire gas cache and the sky texture are extracted from the pinned public ZIP. The sky is the same Poly Haven sunset used by the source kit; keep its source and license notes with redistributed copies.

## Results and controls

| Check | Result |
| --- | --- |
| Same-camera gas control, frame 72 | In the sky rectangle (230, 98)–(636, 207), enabling the gas darkened 13,250 of 44,254 pixels by more than 10 mean RGB levels (8-bit). The camera, hull, water and sky were held fixed. |
| Native 96-frame hull travel | 34.002316 m. The v27 shot's independently computed trajectory covered 34.041687 m. |
| Native wave force | The average longitudinal reaction during the shot was +17.864 kN. Positive x opposes the vessel's negative-x heading. |
| Disable the reaction on the PhysX hull | At the end of the 20 s lead-in and 96-frame shot, the coupled hull was 0.1263 m farther along positive x and its speed differed by 0.01019 m/s. |
| Independent surge integrator | Maximum position difference between native PhysX and a kick–drift–kick integration using the same water solver was 0.2415 mm. |
| Remove the hull pressure | In the independent run, the unforced surface agrees with the analytic travelling incident waves to 3.1e-15 m. Outside the centreline strip (absolute cross-track distance greater than 18 m), the peak surface difference caused by the hull was 0.465 m and the RMS difference was 0.0436 m. |
| Halve the time step | Reference 4 m grid, 24 vs 48 Hz, last frame. RMS elevation change was 0.00386 mm. |
| Halve the grid spacing | Reference 24 Hz run, 4 vs 2 m. Last-frame RMS change at common grid vertices was 0.276 mm. |
| USD readback | All 11,421 elevations at each of 96 frames were checked against native output. The source hull coordinates place the first funnel lip within 3e-14 m of the equivalent old-to-new transformed location in the composition. |

The two convergence cases can be regenerated with `--hz 48` or `--dx 2` on the reference command. The NPZ contains the coupled surface, the matched no-hull surface and each hull motion. Motion columns are time (s), hull x (m), x velocity (m/s) and calculated x wave reaction (N). The results are checks of the chosen model and coordinate registration; the real ship's wave heights and resistance were not measured for this example.

[RTX with smoke](native/waves.png) · [Same view without smoke](native/smoke-hidden.png) · [Visibility measurement](native/smoke-visibility.json) · [Physics readback](native/physx-wave-checks.json) · [Smoke registration](native/Liner.json) · [Independent controls](reference/wave-checks.json) · [Spatial and temporal refinement](reference/convergence.json) · [Wake and force plot](native/ship-wave-control.png)

The shot below is native Isaac RTX. At frame 72 the matched smoke-hidden control brightens 13,250 pixels by more than 10 levels in the 44,254-pixel sky region. The camera, ship, water, sky and exposure stay fixed. [Visible ship, waves and exhaust](native/waves.png) · [Same frame with smoke hidden](native/smoke-hidden.png) · [Pixel and volume record](native/smoke-visibility.json)
