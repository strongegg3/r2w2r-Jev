# Titanic continuous-camera edition

Rose passes the chain to the Sharpa fingertips. The camera follows the pendant underwater, rounds it as it meets the seabed, and holds while the remaining links settle. This edition runs for 677 frames at 24 fps in a 1080 × 1350 portrait frame.

## Assemble the film

Use Python 3.10+ and FFmpeg and ffprobe 6.1 or newer. From the repository root, assemble the complete public film with one command. The launcher downloads the verified 124 MB supplement.

```sh
python examples/titanic/run.py continuous film
```

For offline use, download the [companion archive](https://github.com/real2worlds2real/real2worlds2real/releases/download/titanic-v31/Titanic_Continuous_Assets.zip) once, then pass its path.

```sh
python examples/titanic/run.py continuous verify --kit Titanic_Continuous_Assets.zip
python examples/titanic/run.py continuous film --kit Titanic_Continuous_Assets.zip --output outputs/Titanic_Continuous_Silent.mp4
```

The second command joins six graded video sections without re-encoding them. It checks every decoded frame and timestamp against the reviewed edit. The public picture has no audio track. The archive includes the poster as `film/cover.jpg`. To use a soundtrack you can distribute, add `--audio your-mix.wav` to the film command. Use a new file for each output.

## Reproduce the shots

Install the original pinned scene assets once. The optional `--kit` argument on this command accepts the previously downloaded **v27.1** archive. Extract the continuous-edition archive into a separate directory for repeated experiments. The directory passed to `--assets` contains `SHA256SUMS`, `film/` and `project/`.

```sh
python examples/titanic/run.py assets
python examples/titanic/run.py continuous handoff --assets /path/to/continuous-assets --output outputs/titanic-handoff
python examples/titanic/run.py continuous underwater --assets /path/to/continuous-assets --output outputs/titanic-underwater
```

| Sequence | Source and method |
| --- | --- |
| Ship, exhaust, waves and bow | The film uses the approved opening photography and authored character animation. The base release provides the scenes. The separate smoke and native Isaac tasks have their own controls and measurements. |
| Handoff and aerial release | The scene contains the Sharpa articulation, Rose's animated hand and 85 rigid jewelry bodies. Geometry-based corrections place the held link between the finger pads and make room for the hanging chain. The release follows the recorded motion. See the [handoff recipe](handoff/README.md). |
| Underwater descent and settling | Isaac Sim/PhysX provides the recorded necklace dynamics. The near-surface particle-water solve transitions to a reduced underwater force model. The film samples that motion with a variable playback clock. See the [physics and camera recipe](underwater/README.md). |
| Camera near the seabed | Frames 536–561 use one continuous 3D camera path. The marine and macro lighting passes photograph the same 85 bodies on registered rays. Their light and background contributions transition over frames 543–557. Blender Cycles rendered the imagery. |

The optical pass changes the camera and light during contact while preserving the simulation clock. When the pendant first touches the bed, the highest chain link is about 16 cm above it. That link first makes contact about 0.57 seconds later in the recorded solve. These are simulation measurements. Absolute settling speed has not been calibrated against an underwater recording of the same prop.

The [baseline scene recipe](../RENDERING.md) covers the original assets and the [Isaac companion](../isaac-tasks/README.md) describes its independent physics runs. The silent film assembly, cached replay, fresh rendering and live solver experiments each have different dependencies. The shot-specific recipes give the required inputs and checks.

## Picture identity

The SHA-256 over the concatenated decoded YUV420p frame hashes is `e326c40c36997f8fc68fdd2f54fd98965a090bd57281807d316e6a69c6c671b9`. The [release manifest](release.json) pins the asset ZIP and its inventory. Maintainers can run [prepare_film.py](prepare_film.py) on the reviewed MP4 to regenerate the silent sections and extract the poster, then use [prepare_assets.py](prepare_assets.py) to package those files with the inputs listed by the two scene manifests.
