# Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation

> **Source-only checkout.** Based on [Real2Worlds2Real at 789c25a](https://github.com/real2worlds2real/real2worlds2real/tree/789c25a7978f16bcf15826f52f3e142a93f0dabb).
> This repository tracks source, configuration, documentation and submodule references.
> Robot meshes, USD assets, images and PDFs are omitted. Some upstream links and
> examples require those files from the linked revision at their original paths.
> Local experiments, environments and credentials are excluded.


Code for the paper
(<a href="https://real2worlds2real.github.io" target="_blank" rel="noopener noreferrer">project page</a> · <a href="https://arxiv.org/abs/2611.31098" target="_blank" rel="noopener noreferrer">arXiv:2611.31098</a>).

Jinzhong Gu<sup>1,&#42;</sup>, <a href="https://jiaka1chen.github.io/" target="_blank" rel="noopener noreferrer">Jiakai Chen</a><sup>3,&#42;</sup>, Xinyi Cao<sup>4,&#42;</sup>, <a href="https://sxy7147.github.io/" target="_blank" rel="noopener noreferrer">Yan Shen</a><sup>1,&#42;</sup>,
<a href="https://suihangke.github.io/" target="_blank" rel="noopener noreferrer">Hangke Sui</a><sup>3,&#42;</sup>, Shutian Zheng<sup>1</sup>, Xiang Xiao<sup>2</sup>, Haoran Lu<sup>1</sup>, Fan Xu<sup>1</sup>,
Lu Shi<sup>2</sup>, Daochen Shi<sup>2</sup>, Ruihua Zhang<sup>2</sup>, <a href="https://zhanwei.site/" target="_blank" rel="noopener noreferrer">Wei Zhan</a><sup>1</sup>,
<a href="https://me.berkeley.edu/people/masayoshi-tomizuka/" target="_blank" rel="noopener noreferrer">Masayoshi Tomizuka</a><sup>1</sup>, <a href="https://warshallrho.github.io/" target="_blank" rel="noopener noreferrer">Ruihai Wu</a><sup>1</sup>

<sup>1</sup>University of California, Berkeley · <sup>2</sup>NVIDIA · <sup>3</sup>University of Illinois Urbana-Champaign · <sup>4</sup>Carnegie Mellon University · <strong>&#42; Equal contribution</strong>

[Citation and source history](CONTRIBUTORS.md)

From observations of a real scene to a policy prepared for the real robot. An agent (ASTRA) does the work through
layered skills and tools it selects as needed, inspects the evidence each step produces and revises its own results.
Simulation success is intermediate evidence; real validation is run and reported by people.

Start a reconstruction with the [agent module workflow](end_to_end/docs/reconstruction.md). One `astra-e2e` run can use calibrated cameras and poses, individual object workers, native physics checks and scene assembly. Choose an object, scene or policy handover as the goal.

## Community

<table>
  <tr>
    <th scope="col" width="50%">微信 · 中文交流</th>
    <th scope="col" width="50%"><a href="https://discord.gg/VKF5FUGkP">Discord · English discussion</a></th>
  </tr>
  <tr>
    <td align="center">
      <a href=".github/assets/wechat-maintainer.jpg"><img src=".github/assets/wechat-maintainer.jpg" alt="Scan to add a project maintainer on WeChat and request a group invitation" width="300"></a>
      <p>微信群已达 200 人，欢迎扫码添加项目主创微信。<br>添加时请备注 <code>Real2Worlds2Real</code>，我们会邀请你加入交流群。</p>
      <p>Our WeChat group has reached 200 members.<br>Scan to add a project maintainer, and mention <code>Real2Worlds2Real</code> in your friend request for a group invitation.</p>
    </td>
    <td align="center"><a href="https://discord.gg/VKF5FUGkP"><img src=".github/assets/discord-invite.jpg" alt="Scan to join the Real2Worlds2Real Discord for English discussion" width="300"></a></td>
  </tr>
</table>

[Questions and bug reports on GitHub](https://github.com/real2worlds2real/real2worlds2real/issues)

## Demos

### Real Robot

<table>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/fb331a54-a5bb-4163-8788-1d12cccdd1ec" controls></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/a7254908-0239-4a49-8969-71dd2717fe54" controls></video></td>
  </tr>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/62120449-aec9-4d36-aa19-8d7adfa50f79" controls></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/891a9233-c2d3-46ed-8ba5-dd44b8067148" controls></video></td>
  </tr>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/ef91cf6c-b585-4544-b1f1-a384eccdac75" controls></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/671c8806-6378-4c84-8216-77cc7312800b" controls></video></td>
  </tr>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/667171b0-b92e-49c4-8795-dcaad1ff87cc" controls></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/72c8d713-eb26-4c10-882c-7affe5f98852" controls></video></td>
  </tr>
</table>

### Simulation

<table>
  <tr>
    <td width="33%"><video src="https://github.com/user-attachments/assets/86f26d17-8d71-42b9-97ce-14b3a6071050" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/2fb208f8-2a69-4426-b12d-c7fde06a3a1e" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/3dccb9c1-250c-4b47-b4fc-1573cb4e1e6b" controls></video></td>
  </tr>
  <tr>
    <td width="33%"><video src="https://github.com/user-attachments/assets/bbde5ee6-dbc1-4ccd-8f17-95589e0d35bb" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/c4fb0301-8a04-4231-8bc2-870f70017040" controls></video></td>
    <td width="33%"><video src="https://github.com/user-attachments/assets/53b0d2ad-8009-41ac-b5c4-c19b52891721" controls></video></td>
  </tr>
</table>

### Titanic with Astra

https://github.com/user-attachments/assets/218690b9-adc9-46f0-992f-e9bffdcf8bd0

A 28-second film with music, combining recorded PhysX dynamics with Blender Cycles rendering.

[Code and reproduction](examples/titanic/README.md) · [Download the film with music](https://github.com/user-attachments/assets/218690b9-adc9-46f0-992f-e9bffdcf8bd0) · [Scene assets](https://github.com/real2worlds2real/real2worlds2real/releases/tag/titanic-v31)

## Public interfaces

| Component | Python package | Command |
|---|---|---|
| [Real2Sim Harness](real2sim/README.md) builds and reviews editable assets in task workspaces. | `real2sim_harness` | `real2sim-harness` |
| [Calibrated Scene Reconstruction](real2sim/docs/scene/twin_pipeline.md) reconstructs metric scenes from capture, places the robot, and checks physics and delivery. | `calibrated_scene_reconstruction` | `calibrated-scene-reconstruction` |
| [Policy station](policy_development/README.md) develops, freezes and evaluates a policy under a task budget. | `astra_station` | `astra-station` |
| [End-to-end workflow](end_to_end/README.md) binds the accepted scene to a station task and prepares the handover. | `astra_e2e` | `astra-e2e` |

Use the [configuration templates](configs/README.md) to start a run. The [reconstructed examples](examples/README.md) include interactive USDZ scenes for screw closure, gear meshing, insertion, cup nesting and pushing.

```text
real-world observations          real2sim/                    policy_development/              real robot
 photos, walk-around video, ──>  twin · cousins · physics ──>  station: methods chosen, run ──>  hand-over package,
 motion video, task in words     delivery record               and compared; one frozen          validation by people
                                                               deliverable, sealed evaluation    (pending until reported)
                                 └──────────────── end_to_end/: the chain checks each hand-over ────────────────┘
```

The two parts do not import each other. Part 1 hands over a small JSON record of an accepted twin
([delivery record](real2sim/docs/DELIVERY.md)); Part 2 starts from it
(`astra-station new-twin-task --delivery <record>`); the chain orders the stages
([how it runs](end_to_end/docs/chain.md)).

## Start

From the checkout root on Linux, create a virtual environment with Python 3.11 or 3.12 and install the three local packages together:

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install ./real2sim ./policy_development ./end_to_end
source env.sh
real2sim-harness --help
calibrated-scene-reconstruction --help
astra-station --help
astra-e2e schemas
```

Use `python3.12` in the first command if that is your installed version. In a new shell, activate the same virtual environment and source `env.sh` before running the [examples](examples/README.md). The [offline installation guide](end_to_end/README.md#install-the-commands) describes how to prepare a wheel directory.

The default Vega 1P with Sharpa hands and the standard Franka Panda are included. Optional grasp synthesis uses a separate hand descriptor and solver. See the [robot inventory and expected layout](real2sim/assets/robots/README.md).

- An agent working here starts from [AGENTS.md](AGENTS.md).
- Each part documents its own environments. Part 1's reconstruction needs a GPU workstation, Blender 4.5 and Isaac
  Sim 5.1; Part 2's controller is standard library only and its stations run where the site file says.

### Local Fruits experiment on the GB10 server

From the checkout root, run `./bin/run-fruits --check` to verify the configured Python,
harness path, local ChatGPT plan status and CLI arguments without starting a model or simulation.
Use `./bin/run-fruits` to start a fresh run with GPT-6-Sol and medium reasoning effort.
The launcher uses the current working tree, including uncommitted edits. Keep it stable during
a run. Commit changes separately to preserve the source version. The run records the commit,
working tree status and tracked diff checksum, with no source snapshot.

Each experiment has a single directory in `runs/`, named `YYYY-MM-DD_fruits_<method>`
using the Shanghai date. Repeats on the same day append `_02`, `_03`, etc. New runs
contain `results/`, private `logs/` and launch metadata. The two historical experiments
are `2026-12-11_fruits_custom` and `2026-12-13_fruits_gpt-6-sol-medium`.
Historical launch scripts refer to frozen sources. The sibling `real2worlds2real-runs` symlink keeps old absolute paths working.
Keep it in place. Both `runs/` and `.runtime/` are excluded from Git. The latter holds server-local
activation, worker environments and support files. For manual use, run `source .runtime/activate.sh`.
The launcher also selects the reconstruction interpreter and authentication libraries, enables
proxy inheritance for the managed backend and records RPC exchanges locally. Avoid publishing
logs or session files. A fresh clone needs this machine setup and a separate ChatGPT login.

## Scope and limits

- The agent does not operate the real robot. Every record keeps real validation pending until a person has run it.
- A twin is evidence about one capture. Scale comes from legal evidence in the capture, never from the task's true
  dimensions; a simulation score never justifies changing geometry, friction or success definitions.
- Task-specific policy-development code (task specifications, simulator backends of hand-authored tasks, real-robot
  workers) is not part of this release. Supply it as your own task directory in the
  [station harness format](policy_development/docs/station_harness.md#what-is-generic-and-what-a-task-supplies). This repository holds the
  task-independent parts and the path from a twin to a station.

## License

The source code and documentation written for this project are released under the [MIT License](LICENSE).

The licence does not cover what this repository carries from others, which keeps its own terms:

- For bundled robot models, Blender Cell Fracture and patches to upstream code, see the [repository notices](THIRD_PARTY.md). Optional tabletop grasp synthesis requires a compatible solver supplied separately under its own terms. See the [grasp setup guide](real2sim/docs/robots/grasping.md).

## Citation

```bibtex
@misc{real2worlds2real,
  title         = {Real2Worlds2Real: Scaling Self-Improving Agentic Real2Sim2Real for Robot Manipulation},
  author        = {Gu, Jinzhong and Chen, Jiakai and Cao, Xinyi and Shen, Yan and Sui, Hangke and Zheng, Shutian and
                   Xiao, Xiang and Lu, Haoran and Xu, Fan and Shi, Lu and Shi, Daochen and Zhang, Ruihua and Zhan, Wei and
                   Tomizuka, Masayoshi and Wu, Ruihai},
  year          = {2026},
  eprint        = {2611.31098},
  archivePrefix = {arXiv}
}
```
