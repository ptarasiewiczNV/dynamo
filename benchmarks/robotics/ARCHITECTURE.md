# Proposed robotics serving architecture

![Robot clients connect to one Dynamo frontend. It routes each session to one of N policy replicas. Each replica contains a scheduler that batches compatible requests and a dedicated model runner enhanced with AITune.](robotics-serving.svg)

**Scale the scheduler and runner together.** One frontend fans out to N policy replicas. In the initial deployment, each replica has a scheduler process and a dedicated runner process. The scheduler addresses one logical runner endpoint, which can later own a GPU worker group. A session goes to one replica, and action chunks return along the same route.

The current direct OpenPI path already selects a policy server per session. The per-replica scheduler is proposed here. [Current WebSocket path](../../examples/openpi/README.md)

### Scheduler–runner interface

| Runner | Dispatch |
|---|---|
| Stock OpenPI or Cosmos WebSocket server | Send one observation per call. Dynamo orders requests by deadline. |
| Batch-capable policy runner | Send compatible observations together via `ExecuteBatch`. The runner builds the tensors and returns one chunk per request ID. |
| Engine with its own scheduler, such as vLLM-Omni | Submit observations asynchronously. The engine forms GPU batches. |

Use the existing WebSocket for compatibility. For native runners, use a typed gRPC interface to advertise batching, session state, and real-time chunking (RTC) support. Return measured batch size and inference time so the scheduler can estimate when the next result will be ready.

### Tensor payloads and Dynamo dependencies

**Today.** In direct OpenPI mode the frontend wraps each binary WebSocket message in an `ActionFrame` holding `Bytes`. The in-process direct adapter forwards those bytes to the upstream WebSocket. The policy server decodes the MessagePack observation, including its NumPy arrays. This path has a 16 MiB client message limit. A remote Dynamo endpoint introduces a new serialization and transport boundary. Its request codec defaults to MessagePack with JSON fallback for legacy endpoints. [Frame type](../../lib/frontend/protocols/src/types.rs) · [Direct adapter](../../lib/backends/openpi/src/engine.rs) · [Runtime codec](../../lib/runtime/src/pipeline/network.rs)

**Proposed dependency boundary.** Host a thin Dynamo endpoint adapter *inside the scheduler process*. The adapter uses `dynamo-runtime` (or its Python binding) for discovery, request/response transport, and cancellation. The scheduling library takes ordinary request IDs, deadlines, compatibility keys, payload byte counts and opaque buffer references. It can run against a fake clock and runner without loading Dynamo. Model servers continue to expose their own WebSocket or gRPC interface. [Example Dynamo endpoint](../../examples/custom_backend/hello_world/hello_world.py)

**Start with host bytes.** Carry a small scheduling header beside the original binary observation. RTC-aware clients supply the handoff budget explicitly. Keep image decoding, tensor collation and host-to-device upload in the runner. Three raw 640 × 480 RGB8 cameras take 2.64 MiB per observation before framing, so bound queued bytes as well as requests. Measure bytes and serialization time on both hops. If copies dominate, a co-located native runner can accept a shared-memory reference. GPU-resident producers can use registered NIXL transfers on supported deployments. Define dtype, shape, layout, byte length and buffer lifetime for tensor references. Release a buffer after its last consumer finishes, including cancellation. Dynamo already uses a descriptor and explicit release for multimodal embeddings. [NIXL Connect](../../docs/fern/pages/reference/nixl-connect/overview.mdx) · [Embedding transfer](../../components/src/dynamo/common/multimodal/embedding_transfer.py)

### Queues and backpressure

The frontend limits outstanding observations per session. The replica scheduler owns the bounded queue for native batching and can reject a request that would miss its handoff. The runner reports available execution slots. When an engine owns batching, its internal queue owns the batch wait and Dynamo limits submissions. [Comparison with vLLM V1 and overload behavior](VLLM_COMPARISON.md)

### Real-time chunking

At 50 Hz, five committed actions give the server 100 ms before handoff. The robot sends those actions and their tick range with its observation. The scheduler budgets time for queueing, inference, and return. An RTC-capable runner conditions the new chunk on the committed actions. The robot checks the returned episode and tick range before applying it.

[Benchmark and supporting research](README.md#robotics-and-physical-ai-serving-in-dynamo)
