<!--
SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Serve an OpenPI policy through NVIDIA Dynamo

Run a client, a Dynamo frontend and a Physical Intelligence OpenPI server in three
processes. The client connects to Dynamo on port 8000. Dynamo opens a WebSocket
to the policy on port 8091 and relays the metadata, observations and actions. The
included CPU policy returns the first seven state values as one action.

## Set up the two environments

Start each terminal in the Dynamo repository root. For the frontend, use a Dynamo
environment with both the Python components and the Rust binding built from this
branch. See [Building from Source](../../docs/fern/pages/developer-guide/advanced-customizations/building-from-source.md).

For the policy and client, create a sibling OpenPI checkout with its own `.venv`.
These commands install the dependencies used by the CPU example. If you already
have a fully synced OpenPI checkout, use its path in the commands below.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/Physical-Intelligence/openpi.git ../openpi
git -C ../openpi checkout 215abfb217dbac7d5f1273282331b9b1866c0479
(
    cd ../openpi
    uv sync --frozen --package openpi-client --no-dev --python 3.11
    uv pip install --python .venv/bin/python --no-deps -e . 'typing-extensions>=4.12'
)
```

## Start the OpenPI server

In the first terminal, run the CPU policy in OpenPI's environment.

```bash
uv run --project ../openpi --no-sync python examples/openpi/server.py
```

To serve OpenPI's trained LIBERO checkpoint instead, use a fully synced OpenPI
environment and run the following command on a GPU host. The same client sends
the image, wrist image, state and prompt used by that policy.

```bash
cd ../openpi
GIT_LFS_SKIP_SMUDGE=1 uv run scripts/serve_policy.py --env LIBERO --port 8091
```

## Start the Dynamo frontend

In the second terminal, activate the Dynamo environment and start the HTTP frontend.
The engine URL includes the policy server's path. Stock OpenPI serves at `/`.
For vLLM-Omni, use `ws://127.0.0.1:8091/v1/realtime/robot/openpi`.

```bash
source .venv/bin/activate
python -m dynamo.frontend --http-host 127.0.0.1 --http-port 8000 \
    --direct --direct-backend openpi --engine-url ws://127.0.0.1:8091/ --model-name libero
```

## Send an observation through Dynamo

In the third terminal, use the OpenPI client to call the **frontend**. The client
reads the server's metadata before sending a MessagePack observation containing
NumPy arrays.

```bash
uv run --project ../openpi --no-sync python examples/openpi/client.py \
    --url 'ws://127.0.0.1:8000/v1/realtime/robot/openpi?model=libero'
```

The CPU policy produces the following output.

```text
Environment 0, server metadata: {'policy': 'demo', 'action_dim': 7}
Actions (1, 7) float32
[0.  0.1 0.2 0.3 0.4 0.5 0.6]
```

The frontend accepts client messages up to 16 MiB. Repeat `--engine-url` to
serve replicas of the same policy. Dynamo selects one replica per client session.
An offline URL stays in the pool. Sessions that select it close with code 1011.

## Batch observations from independent environments

Use a stateless policy that implements `infer_batch` and a server that accepts
a MessagePack list of observations and returns one result per item in order.
The CPU example includes this method. For the batch-capable server, fetch
[OpenPI PR 1103](https://github.com/Physical-Intelligence/openpi/pull/1103)
after cloning OpenPI. Use this checkout in place of the stock revision in the
setup commands, then install the dependencies and start the policy.

```bash
git -C ../openpi fetch origin refs/pull/1103/head
git -C ../openpi checkout e61579d2714cba485a45783521646ee5704db925
```

Start the policy, then add `--openpi-max-batch-size 4` to the Dynamo command.
Run the client with four independent connections.

```bash
uv run --project ../openpi --no-sync python examples/openpi/client.py --envs 4
```

Each environment sends one observation dictionary and receives its own action
chunk. The CPU policy echoes a different state for each environment. Dynamo
shares the policy metadata and one upstream WebSocket across clients assigned
to the same replica. Each configured replica batches independently.
It collects observations for up to 1 ms from the first queued request and sends
a list even for a single observation. It dispatches as soon as it reaches the
requested count or accumulates 16 MiB of observations. Queueing behind an
active inference adds to the collection time.

An upstream protocol error, disconnect, or 60-second inference timeout closes
the sessions sharing that socket with code 1011. A new connection fetches fresh
metadata. Keep the default size of 1 for policies that maintain per-session
state or accept only individual observations.

### Measure concurrent RoboLab clients

With [RoboLab](https://github.com/NVLabs/RoboLab/tree/dc3383888b7279b4256312268a35a5f9046c44d3)
on the Python path, run synchronized waves of synthetic LIBERO observations. The
driver opens one RoboLab WebSocket transport per environment. It checks every
action chunk and reports observations per second and p50/p95 client round-trip
latency after warmup. The CPU demo also checks the returned state for each client.

```bash
PYTHONPATH=../RoboLab python examples/openpi/robolab_load.py --envs 4 --rounds 20
```

Compare runs at the same concurrency with the frontend's maximum batch size
set to 1 and 4. In a simulator evaluation, issue inference calls concurrently
from independent clients. RoboLab's default Pi0-family evaluation loops over
environment IDs serially on one client.
