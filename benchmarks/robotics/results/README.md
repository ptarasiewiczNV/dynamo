# Cosmos3 DROID evaluation on PR #237

The PR served `nvidia/Cosmos3-Nano-Policy-DROID` on an RTX A6000 with vLLM and vLLM-Omni 0.34.0. A second RTX A6000 rendered the robosuite 1.5.2 Panda Lift scene using MuJoCo 3.3.7. The client sent a fresh wrist and two exterior camera views plus joint and gripper state after each 32-step chunk. Both the simulator and policy received seeds in the robosuite runner. The unmodified RoboLab client used its own default sampling behavior. The frontend used a development build of the PR bindings. [Pinned revisions and image digest](fixed-observation-parity.json)

## Serving and task outcomes

Each row covers simulator seeds 0, 1 and 2, one client, 300 steps per seed and 30 action chunks. Latency is client-observed time from sending a packed observation to receiving the reply. The coverage column counts replies within the nominal 32 / 15 = 2.133 s of control represented by a full chunk. These synchronous rollouts pause simulation during inference.

| Dynamo + Omni configuration | Worker denoising iterations | Lift successes | Median chunk latency | Replies within 2.133 s |
|---|---:|---:|---:|---:|
| Stock DROID deployment | 4 | 0 / 3 | 4.095 s | 0 / 30 |
| Client requests two steps | 4 | 0 / 3 | 4.109 s | 0 / 30 |
| Deployment sets two steps in `extra_args` | 2 | 0 / 3 | 2.124 s | 18 / 30 |

With the stock deployment, the maximum displacement of any arm joint from its initial position ranged from 0.81 to 1.86 radians. All three cube heights stayed at or below their initial heights. A 96-step joint-hold control measured less than 0.000001 rad of arm drift. The success counts apply to these three Lift trials. [Stock seed 0](lift-dynamo-300-seed0.json) · [Request override](lift-dynamo-requested2-seed0.json) · [Deployment override](lift-dynamo-configured2-seed0.json) · [Solver iteration counts](denoising-evidence.json) · [Joint-hold control](lift-joint-hold-seed0.json)

## Native comparison

Running native vLLM-Omni sequentially on the same GPU with the same model and deployment produced exactly the same 768 float32 values on three fixed synthetic observations. In the native seed-0 Lift rollout, the first six replans had the same image and action hashes as Dynamo. The image had already diverged at step 192, the first replan with different actions. A second run of seed 0 on Dynamo itself first diverged from the original run at step 224. Native and Dynamo both scored zero lifts on seed 0. [Native rollout](lift-native-300-seed0.json) · [Dynamo repeat](lift-dynamo-repeat-seed0.json)

Replaying the exact ten captured observations from the Dynamo repeat against native vLLM-Omni reproduced the handshake and all ten action hashes. Each chunk contained 32 rows of eight finite float32 values. This isolates serving equivalence for all 2,560 action values from the effect of simulator drift. [Fixed-input replay](lift-native-replay.json)

A separate 33-step seed-0 check after a worker restart returned two valid chunks. Its first rendered image matched the 300-step run, but its first action hash differed. This check used a new session and did not replay the original request bytes, so the cause is unresolved. Use captured requests for serving parity comparisons. [33-step result](lift-dynamo-33-seed0.json)

## RoboLab

The stock RoboLab `Cosmos3Client` at revision `dc338388` drove a separate 96-step Lift episode using observations from MuJoCo. It consumed each of the 32 rows once, replanned from fresh camera views at steps 32 and 64, and moved a joint by 0.887 rad. The cube stayed on the table. [Per-control-step trace](lift-robolab-client-seed0.json)

The checked-in `robolab_lift` runner repeated this test in one Python environment on simulator seed 0. It received three 32 × 8 chunks at steps 0, 32 and 64, moved a joint by 0.899 rad, and recorded zero cube rise over 96 steps. [Repeat result](lift-robolab-client-repeat-seed0.json) · [Run instructions](../README.md#run-the-robolab-client-on-mujoco)

RoboLab 0.3.3, Isaac Lab 2.2.0 and Isaac Sim 5.0.0.0 were installed for the native `BananaInBowlTask` run. The runner reached Kit's first-use Omniverse license prompt before creating the environment. This run produced no Isaac episode or task score. The run command is in the [evaluation guide](../README.md).
