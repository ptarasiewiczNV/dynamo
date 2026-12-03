# Benchmark Cosmos3 Edge-DROID through Dynamo

Run independent RoboLab clients against **one Dynamo frontend and one native Cosmos policy server**. Each client owns a WebSocket and controls a separate MuJoCo Panda Lift environment. It sends a wrist view, two exterior views and the robot state, applies the returned joint targets, then observes the resulting scene. [Measured A6000 results](results/edge-droid-a6000/README.md)

## Run the RoboLab client on MuJoCo

From this branch, run the following on a Linux host with Docker Compose v2+, NVIDIA Container Toolkit, Git, `uv`, and an EGL-capable GPU. For a fresh build of the PR runtime, install [Dynamo's Rust build prerequisites](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md) or supply a matching wheel with `DYNAMO_RUNTIME_WHEEL`. Make room in Docker storage for the CUDA image, Cosmos environment and model. The first run downloads these and sets up the client. Subsequent runs reuse cached artifacts.

```bash
POLICY_GPU=0 RENDER_GPU=1 benchmarks/robotics/bench.sh \
  --envs 1 2 4 --steps 320 --seed 0 --output runs/edge-lift
```

Use `RENDER_GPU=0` on a one-GPU host. Rendering then shares the policy GPU. The launcher builds NVIDIA's pinned Cosmos container, starts its Edge-DROID server on the Compose network, and exposes the Dynamo frontend on loopback. It waits for the policy health check and model registration, runs the sweep, and stops its containers. [Native Cosmos server](https://github.com/NVIDIA/cosmos-framework/blob/ef8a399c48c2e04d070e23d62c1287bfaa4b677b/docs/action_policy_droid_server.md) · [Edge-DROID checkpoint](https://huggingface.co/nvidia/Cosmos3-Edge-Policy-DROID/tree/a74e848cdfd222ec1ff80bd82d4b07eeb3c78d14)

The launcher probes `dynamo-frontend-nightly:latest` for direct OpenPI support. If available, it uses the stock image. Otherwise, it runs this checkout's frontend code and Rust binding inside the nightly container. Set `FRONTEND_IMAGE` to a dated tag or digest for repeatable comparisons. With an already running stack, set `BENCH_ENDPOINT` to its full OpenPI WebSocket URL to run only the clients. [Dynamo PR #19998](https://github.com/ai-dynamo/dynamo/pull/19998)

## Workload

`--envs` sets the concurrency sweep. At each level, every environment opens its own session, performs one warmup request, resets, and waits for its peers before the first measured request. Seeds start at `--seed` for every level. Each episode ends at Lift success or `--steps`. Use `--no-warmup` to measure the first request, `--control-hz` to change the simulator control rate, and `--timeout` to bound each level including startup. `--output` must be a new directory.

MuJoCo keeps the serving benchmark small and lets each robot block independently on inference. The stock RoboLab client supplies the same observation packing, session IDs, and action caching used in RoboLab tasks. For task-quality evaluation against the DROID scenes, use RoboLab's Isaac runner with a task such as `BananaInBowlTask`. RoboLab's default multi-env client calls inference serially within one process, so the load test uses a separate client process for each environment. [RoboLab client implementation](https://github.com/NVlabs/RoboLab/blob/dc3383888b7279b4256312268a35a5f9046c44d3/robolab/eval/base_client.py) · [Isaac task instructions](omni.md#run-a-native-robolab-task-on-isaac-sim)

## Read the report

| Metric in `summary.json` | What it measures |
|---|---|
| Chunk latency p50, p95, p99 | Client time for a fresh plan, including preprocessing, transport and inference. Cached actions and warmup are excluded. |
| Chunks within deadline | Fraction of fresh plans returned within the control time covered by a chunk. At 15 Hz, 32 actions cover 2.13 s. Simulation pauses for inference. |
| Chunks/s and control steps/s | Completed plans and executed controls divided by elapsed wall time across the whole level, including rendering and physics. |
| Peak overlapping inference calls | Highest observed number of clients waiting for a fresh plan at the same time. |
| Completed, errors, lifts | Completed episodes, failed environments and successful cube lifts. A failed level exits nonzero and omits performance metrics. |

`envs-N/env-I.json` records each seed, action hash, replan time, cube rise and joint displacement. Inspect the chunk counts alongside tail percentiles. The [previous Nano/vLLM-Omni recipe](omni.md) and its fixed-input replay remain available.
