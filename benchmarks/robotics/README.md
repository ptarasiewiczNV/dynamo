# Closed-loop robot policy evaluation

These runners send simulator observations to the OpenPI WebSocket, apply returned joint targets, then render the next observation from the resulting state. They target `nvidia/Cosmos3-Nano-Policy-DROID`. For a serving change, use the Panda Lift task to capture and replay exact requests or exercise the stock RoboLab client. For a task in RoboLab's DROID environment, use the Isaac Sim runner.

The [measured results](results/README.md) include native-vs-Dynamo action replay, the three-seed Lift evaluation and an A/B test of the denoising-step setting.

## Serve the policy

Start from Dynamo PR #237 at `ef49de498d20c36786ef93514f0074fb0838a04d`. Build the Python bindings from that checkout and install the matching Python components. The frontend and worker both need the Actions model type. The worker also needs vLLM and vLLM-Omni 0.34.0 and the Cosmos framework source. Use separate environments for serving and simulation.

```bash
git clone https://github.com/NVIDIA/cosmos-framework.git
git -C cosmos-framework checkout c14617c2bc93dacbf69674fb964eec93182933d9
export PYTHONPATH="$PWD/cosmos-framework${PYTHONPATH:+:$PYTHONPATH}"
# In the vllm/vllm-omni:v0.34.0 worker environment
python -m pip install iopath==0.1.10 'kubernetes>=32.0.1,<33'
# Point both the worker and frontend at a running etcd.
export ETCD_ENDPOINTS=http://127.0.0.1:2379
export DYN_DISCOVERY_BACKEND=etcd DYN_REQUEST_PLANE=tcp DYN_EVENT_PLANE=zmq
export DYN_SYSTEM_USE_ENDPOINT_HEALTH_STATUS='["generate"]'
checkpoint=$(hf download nvidia/Cosmos3-Nano-Policy-DROID --revision 5e9dd43c3c99d813c512960594bfd7b40678b180)
CUDA_VISIBLE_DEVICES=0 bash examples/backends/vllm/launch/agg_omni_openpi.sh \
  --model "$checkpoint" --served-model-name nvidia/Cosmos3-Nano-Policy-DROID \
  --robot-openpi-idle-timeout 0
```

Set the idle timeout to zero for offline evaluation because simulator startup, asset loading and rendering can exceed the default 30 seconds. With separate containers, ensure both can reach etcd and the frontend can reach the TCP address advertised by the worker. Use an explicit model query when multiple action models share the frontend. The same worker can serve the native OpenPI baseline by stopping Dynamo's worker and running `vllm serve "$checkpoint" --omni --served-model-name nvidia/Cosmos3-Nano-Policy-DROID --deploy-config <vllm_omni>/deploy/cosmos3_policy_droid.yaml --robot-openpi-idle-timeout 0` on the same GPU.

[PR #237](https://github.com/ishandhanani/dynamo/pull/237) · [vLLM-Omni Cosmos3 policy setup](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/cosmos3/Cosmos3-Nano.md)

## Short Panda Lift run

Run from the Dynamo checkout. The simulator uses robosuite's Panda arm, absolute joint-position control at 15 Hz, two fixed cameras and one wrist camera. It maps the returned gripper value to open/close at 0.5. The sparse Lift reward becomes positive when the cube center rises above the table by 4 cm. The default 96 steps allow three 32-step chunks. Camera geometry, the gripper and the task differ from RoboLab DROID.

```bash
uv venv --python 3.12 /tmp/robot-lift
uv pip install --python /tmp/robot-lift/bin/python robosuite==1.5.2 mujoco==3.3.7 numpy==1.26.4 websockets==17.4 msgspec==0.23.0
MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 /tmp/robot-lift/bin/python \
  -m benchmarks.robotics.robosuite_lift --seed 0 --steps 96 --replan 32 \
  --endpoint 'ws://127.0.0.1:8000/v1/realtime/robot/openpi?model=nvidia%2FCosmos3-Nano-Policy-DROID' \
  --output lift-seed0.json
```

Select an available rendering device. Each result records the seed, success, maximum cube rise, step of each policy call, image and action hashes, and WebSocket round-trip latency per chunk. A timeout, malformed reply, or non-finite target aborts the run. For paired trials, repeat the same seed and horizon against the native vLLM-Omni endpoint and the Dynamo frontend. Compare first-observation hashes before attributing action differences to serving.

To isolate serving differences when two simulations diverge, add `--capture observations` to a Lift run. Then replay its exact MessagePack frames against the other server. The replay verifies each request against its recorded hash and exits nonzero if the handshake or an action chunk differs.

```bash
/tmp/robot-lift/bin/python -m benchmarks.robotics.replay_lift \
  --capture observations --reference lift-seed0.json \
  --endpoint ws://127.0.0.1:8091/v1/realtime/robot/openpi \
  --output native-replay.json
```

## Run the RoboLab client on MuJoCo

Use the Lift environment above and a source checkout of RoboLab. This entry point renders three full camera views and passes batched tensors to the upstream `Cosmos3Client` on each control step. The client handles image resizing, WebSocket messages, session IDs, gripper binarization and its 32-step action cache. Only the RoboLab Python client is needed for this run.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/RoboLab.git /tmp/robot-lift-robolab
GIT_LFS_SKIP_SMUDGE=1 git -C /tmp/robot-lift-robolab checkout dc3383888b7279b4256312268a35a5f9046c44d3
uv pip install --python /tmp/robot-lift/bin/python msgpack==1.2.4 pillow==13.0.0
uv pip install --python /tmp/robot-lift/bin/python torch==2.7.0 --index-url https://download.pytorch.org/whl/cpu
PYTHONPATH=/tmp/robot-lift-robolab OMP_NUM_THREADS=2 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=1 \
  timeout 300 /tmp/robot-lift/bin/python -m benchmarks.robotics.robolab_lift \
  --endpoint 'ws://127.0.0.1:8000/v1/realtime/robot/openpi?model=nvidia%2FCosmos3-Nano-Policy-DROID' \
  --seed 0 --steps 96 --output lift-robolab-seed0.json
```

The report records the RoboLab revision, simulator seed, observed replan steps, postprocessed action hashes, maximum joint displacement and Lift outcome. The RoboLab client leaves policy sampling unseeded. Use the fixed-input replay above when comparing individual action values across servers.

## Run a native RoboLab task on Isaac Sim

Clone RoboLab with Git LFS assets available and install its Isaac Sim 5.0 environment following the upstream setup. The simulator needs an RTX-capable device. Use its Python interpreter to run the wrapper from the Dynamo checkout.

```bash
git clone https://github.com/NVlabs/RoboLab.git
git -C RoboLab checkout dc3383888b7279b4256312268a35a5f9046c44d3
(cd RoboLab && uv sync --frozen --extra isaac50 --python 3.11)
RoboLab/.venv/bin/python benchmarks/robotics/robolab_eval.py \
  --robolab RoboLab --task BananaInBowlTask --device cuda:1 \
  --endpoint ws://127.0.0.1:8000/v1/realtime/robot/openpi \
  --model nvidia/Cosmos3-Nano-Policy-DROID --seed 0 --runs 1 --envs 1 \
  --output results/banana-seed0
```

Use a fresh output directory for each run. The wrapper records the exact RoboLab command and revision, checks for one terminal result per requested episode, and writes `summary.json` alongside RoboLab's native `episode_results.jsonl` and trajectories. Use `--video-mode sensor` for camera recordings. RoboLab's seed controls the simulator. The upstream Cosmos client does not send an inference seed. Use repeated episodes to compare policy quality.

[RoboLab setup](https://github.com/NVlabs/RoboLab/tree/dc3383888b7279b4256312268a35a5f9046c44d3) · [Cosmos client](https://github.com/NVlabs/RoboLab/blob/dc3383888b7279b4256312268a35a5f9046c44d3/policies/cosmos3/client.py)

## Functionality gaps to track

- **Protocol parity and task success measure different behaviors.** The PR's parity and soak inputs are seeded synthetic observations. The original parity script accepted identical connection failures or inference error replies. The updated positive inference scenarios require a finite, nonempty floating-point chunk with eight DROID controls. The simulator additionally scores the task after actually applying those controls.
- **Per-request denoising controls.** In Omni 0.34.0, `--denoising-steps 2` sends `sampling_params.num_inference_steps=2`. OpenPI writes that field on the sampling object, while the Cosmos3 robot-action pipeline reads the step count from `extra_args`. Worker logs showed four iterations. To use two, copy the bundled `cosmos3_policy_droid.yaml`, set `stages[0].default_sampling_params.extra_args.num_inference_steps: 2` alongside `format_prompt_as_json`, then pass the modified file to the launcher with `--deploy-config`. Worker logs showed two iterations with that change. [OpenPI serving](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/entrypoints/openpi/serving.py#L278-L303) · [Cosmos3 robot input construction](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/diffusion/models/cosmos3/pipeline_cosmos3.py#L1845-L1847)
- **Control deadlines.** At 15 Hz, a 32-step chunk lasts 2.13 seconds. Four robots consuming chunks continuously need 1.875 chunks/s before allowing for jitter. The PR author measured 0.670 chunks/s at four clients on one RTX PRO 6000. Synchronous simulation waits for inference. A successful episode can therefore include missed real-time deadlines. Compare latency tails, load, and success under the same horizon.
- **Session and deployment coverage.** The route selects a worker per WebSocket connection. Reconnects, worker failure during a chunk, request cancellation during GPU inference, and multi-worker routing need rollout coverage. The PR also lists mixed-version frontends, global frontend WebSocket proxying, cross-robot batching and deadline-aware admission as open work. [Robot action API DEP](https://github.com/ai-dynamo/dynamo/issues/19121)
- **Discovery and readiness.** The file-discovery frontend expired the worker registration after the first rollout. The worker logged missing keepalive files and subsequent clients lost the route. Switching to etcd restored discovery. For the standalone worker, selecting the `generate` endpoint as the health source also changed `/health` from HTTP 503 to 200. This status tracks endpoint readiness. Check an actual action reply to verify the inference path.
- **π0.5 needs a checkpoint-specific adapter.** The upstream RoboLab π client sends DROID slash keys. The v0.34.0 LeRobot π0.5 pipeline uses named image features and a concatenated state vector. One candidate is the conversion of RoboLab's `pi05_droid_jointpos` checkpoint. Its 812 tensor names and shapes match the Omni loader on PyTorch's metadata device. It needs two 224-pixel camera views, eight state values, a 15-step horizon, and its own quantile statistics. For the raw 32-wide output, add the first seven joint deltas to the joints observed at request time, threshold the eighth value for the gripper, and discard the padded channels. Apply the relative-to-absolute transform once. The conversion requires a compatible PaliGemma tokenizer. Actual π0.5 inference and success require separate validation. [Converted checkpoint](https://huggingface.co/DAVIAN-Robotics/pi05_droid_jointpos/tree/66f1ce6e5d199eb7f8f266bc5ed9d67644fbb6f1) · [Omni π0.5 recipe](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/recipes/lerobot/Pi05.md)
