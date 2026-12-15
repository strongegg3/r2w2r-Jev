# Credits and asset sources

| Material in the kit | Origin and terms |
|---|---|
| Physics experiments, controls, USD composition, authored hull, reconstructed jewel, recordings and camera | Real2Worlds2Real Titanic project. Repository code is distributed under the included [MIT license](LICENSE). The original assets used to derive these scenes come from the [v27.1 public kit](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1). |
| Body shapes, dress geometry and character textures | MakeHuman Community's HM08 system assets under CC0. The original asset names and source hashes are in the [source inventory](credits/MakeHuman_sources.json) and [asset license text](credits/MakeHuman_CC0.txt). The project reshaped, dressed and posed the digital actors. |
| Dusk environment textures | Color-graded from Poly Haven's [Belfast Sunset (Pure Sky)](https://polyhaven.com/a/belfast_sunset_puresky), distributed under [CC0](https://polyhaven.com/license). |
| Three-funnel density and display fields | Original 96-frame Mantaflow exhaust solve from the [ship smoke experiment](https://github.com/real2worlds2real/real2worlds2real/tree/main/examples/titanic/source/smoke), registered to this kit's ship trajectory. |
| Dynamic chain and handoff input poses | Original project data from the [v27.1 reproduction kit](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v27.1), extracted using two verified source digests in [prepare_inputs.py](handoff/prepare_inputs.py). The receiver is a simulated grip proxy at a Sharpa pinch position. |

The film Titanic inspired the staging. [DyCraft](https://dy-craft.github.io/) is a methodological reference for 3D storyboarding. The character solver and render in this release are implemented by this project. The included MP4 contains original simulated imagery and is silent. Isaac Sim and its RTX and PhysX runtime are installed separately from NVIDIA. [Isaac Sim documentation](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html)
