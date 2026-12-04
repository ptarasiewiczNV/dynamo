# Proposed robotics serving architecture

![An environment connects to a Dynamo frontend, which routes to one of N policy replicas. Each replica pairs a scheduler with a model runner.](robotics-serving.svg)

One frontend routes to **N policy replicas**. Each replica scales as a pair of processes, one scheduler and one runner. A runner can use several GPUs. Observations travel left to right and action chunks return along the same path. Today the OpenPI relay connects the frontend directly to the policy server. [Current relay](../../lib/backends/openpi/src/engine.rs)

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
