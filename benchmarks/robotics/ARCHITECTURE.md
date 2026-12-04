# Proposed robotics serving architecture

One frontend routes to **N policy replicas**. Scale each scheduler with its dedicated runner. They run in separate processes, and one runner endpoint can serve several GPUs. Today the Dynamo frontend relays OpenPI frames directly to the policy server. The diagram adds the proposed scheduler. [Current relay](../../lib/backends/openpi/src/engine.rs)

![Robot clients send tensor observations over WebSocket to a Dynamo frontend. It routes over TCP to one of N replicas. Each scheduler has a Dynamo adapter and an independent batching core. A dedicated runner takes gRPC batches or OpenPI WebSocket observations and returns action chunks.](robotics-serving.svg)

## Who owns what?

| Process | Responsibility |
|---|---|
| Robot / simulator | Owns the control clock. For real-time chunking (RTC), send the committed actions, their ticks and the remaining handoff budget. Apply a reply only while its episode and ticks are current. |
| Dynamo frontend | Select a compatible replica by estimated finish time. Keep sessions on their replica when the model holds episode state. Start with one outstanding replan per robot and bound buffered bytes in both directions. |
| Scheduler | Only its endpoint adapter uses `dynamo-runtime` or the Python binding for discovery, transport and cancellation. The core owns the native batching queue, limits request count and bytes, and groups compatible observations by deadline. |
| Model runner | Decode observations, stack tensors and run the forward pass on the GPU with AITune. Keep model state and any KV cache here. RTC-capable models condition on the committed actions. |

## What crosses each link?

| Link | Transport and protocol | Request → reply |
|---|---|---|
| Robot ↔ frontend | OpenPI WebSocket over TCP, binary MessagePack | Camera and state arrays → action chunk. Negotiate RTC fields and per-request overload replies as extensions. |
| Frontend ↔ scheduler | Dynamo request/response planes over TCP, MessagePack payload | Scheduling header (ID, remaining budget, compatibility key, byte count) plus the original observation bytes → chunk or status. The core reads only the header. |
| Scheduler ↔ native runner | gRPC over HTTP/2, Protobuf | `ExecuteBatch` sends IDs and observations → one chunk per ID plus timing. Start with one batch in flight. |
| Scheduler ↔ OpenPI-compatible runner | WebSocket over TCP, binary MessagePack | One observation → one chunk per call (OpenPI / Cosmos). For an internally batching engine such as vLLM-Omni, cap concurrent submissions and let the engine form batches. |

**Backpressure.** Return `busy` when the queue is full or `deadline_exceeded` when running work, queue wait, inference and delivery would miss the handoff. Release the runner slot on completion or confirmed abort.

[vLLM comparison and queueing example](VLLM_COMPARISON.md) · [Benchmark and serving research](README.md#robotics-and-physical-ai-serving-in-dynamo) · [Dynamo payload codec](../../lib/runtime/src/pipeline/network.rs)
