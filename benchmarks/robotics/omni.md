# Closed-loop robot policy evaluation

These runners send simulator observations to the OpenPI WebSocket, apply returned joint targets, then render the next observation from the resulting state. They target `nvidia/Cosmos3-Nano-Policy-DROID`. For a serving change, use the Panda Lift task to capture and replay exact requests or exercise the stock RoboLab client. For a task in RoboLab's DROID environment, use the Isaac Sim runner.

## Serve the policy

This branch adds only the evaluation recipe to Dynamo commit `646becf0a5`. Clone it once, then start each terminal in the checkout. The policy server, Dynamo frontend, and simulator each use a separate environment. [Dynamo PR #19998](https://github.com/ai-dynamo/dynamo/pull/19998)

```bash
git clone --branch eval/robolab-cosmos3-lift https://github.com/ptarasiewiczNV/dynamo.git dynamo-lift
cd dynamo-lift
```

**Terminal 1 — native vLLM-Omni policy.** Download the model into a local directory and start the pinned Omni image on GPU 0. The host needs Docker with NVIDIA GPU support, Git, and the Hugging Face CLI. Use the same host for the frontend and simulator in this example.

```bash
hf download nvidia/Cosmos3-Nano-Policy-DROID --revision 5e9dd43c3c99d813c512960594bfd7b40678b180 --local-dir ../cosmos3-droid
git clone https://github.com/NVIDIA/cosmos-framework.git ../cosmos-framework
git -C ../cosmos-framework checkout c14617c2bc93dacbf69674fb964eec93182933d9
docker run --rm -it --gpus device=0 --shm-size=8g --network host \
  -v "$PWD/../cosmos3-droid:/model:ro" -v "$PWD/../cosmos-framework:/opt/cosmos-framework:ro" \
  -e PYTHONPATH=/opt/cosmos-framework --entrypoint bash \
  vllm/vllm-omni:v0.34.0@sha256:9ebe23bf849e2cc2c0d474db6fbb964ca81ba0cee912b8c21b4bd38b5d1c0791
```

Inside the container, start the native OpenPI WebSocket on port 8091. The zero idle timeout allows the simulator to load assets and render between requests.

```bash
python -m pip install iopath==0.1.10
config=$(python -c 'from pathlib import Path; import vllm_omni; print(Path(vllm_omni.__file__).parent / "deploy/cosmos3_policy_droid.yaml")')
vllm serve /model --omni --served-model-name nvidia/Cosmos3-Nano-Policy-DROID \
  --host 127.0.0.1 --port 8091 --deploy-config "$config" --robot-openpi-idle-timeout 0
```

**Terminal 2 — Dynamo frontend.** Build and install the Python bindings and components from this recipe checkout using the [source build instructions](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md). Activate that environment and start the PR's direct OpenPI backend. The engine URL includes Omni's full WebSocket path. Direct mode registers the engine in-process.

```bash
source .venv/bin/activate
python -m dynamo.frontend --http-host 127.0.0.1 --http-port 8000 \
  --direct --direct-backend openpi --engine-url ws://127.0.0.1:8091/v1/realtime/robot/openpi \
  --model-name nvidia/Cosmos3-Nano-Policy-DROID
```

**Terminal 3 — simulator.** Check that Omni is healthy and Dynamo lists the DROID model before running a rollout.

```bash
curl -fsS http://127.0.0.1:8091/health
curl -fsS http://127.0.0.1:8000/v1/models
```

## Short Panda Lift run

Run from the Dynamo checkout. The simulator uses robosuite's Panda arm, absolute joint-position control at 15 Hz, two fixed cameras and one wrist camera. It maps the returned gripper value to open/close at 0.5. The sparse Lift reward becomes positive when the cube center rises above the table by 4 cm. The default 96 steps allow three 32-step chunks. Camera geometry, the gripper and the task differ from RoboLab DROID.

```bash
uv venv --python 3.12 /tmp/robot-lift
uv pip install --python /tmp/robot-lift/bin/python robosuite==1.5.2 mujoco==3.3.7 numpy==1.26.4 websockets==17.4 openpi-client==0.1.2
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

## Measured results

See the [96-step RoboLab rollout and fixed-input comparison](results/README.md) for measurements on PR #19998.
