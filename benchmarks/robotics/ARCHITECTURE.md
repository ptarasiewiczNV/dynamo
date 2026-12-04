# Proposed robotics serving architecture

![A robot or simulator connects directly to the Dynamo frontend over OpenPI WebSocket. An optional WIXL route over 5G reaches the same frontend through an edge adapter. Each of N policy replicas pairs one scheduler with one model runner.](robotics-serving.svg)

The proposed frontend calls each scheduler directly over gRPC. The scheduler runs as a standalone service and scales with its dedicated model runner, which may span several GPUs. Today the OpenPI relay connects the frontend directly to the policy server. [Current relay](../../lib/backends/openpi/src/engine.rs)

## Process responsibilities

| Process | Responsibility |
|---|---|
| Robot / simulator | Own the control clock. For real-time chunking (RTC), send the committed actions, their ticks and the remaining handoff budget. Apply a chunk only while its episode and ticks are current. |
| Dynamo frontend | A frontend adapter finds replicas, reads their capabilities and load, and routes by estimated finish time. Keep updates and stateful episodes on the same replica. Cap buffered bytes per robot in both directions. |
| Scheduler | Expose a versioned Protobuf service that any gRPC client can call. Keep the scheduling core independent of Dynamo and gRPC. Bound the queue by request count and bytes, and batch compatible observations by deadline. |
| Model runner | Prepare tensors and execute any model forward, enhanced with AITune. Own model state and any KV cache. RTC-capable policies condition on committed actions. |

## Transport by link

| Link | Transport idea | Request → reply |
|---|---|---|
| Robot ↔ frontend | OpenPI WebSocket with MessagePack | Camera frames and robot state → action chunk |
| Robot ↔ edge adapter (5G) | WIXL (optional) | Encoded camera frames and robot state → action chunk |
| Frontend ↔ scheduler | Direct gRPC | One observation and its deadline → action chunk or status |
| Scheduler ↔ native runner | gRPC or, on the same host, ZeroMQ | A batch of observations → one action chunk per observation |
| Scheduler ↔ existing runner | OpenPI-compatible WebSocket | One observation → one action chunk. Engines such as vLLM-Omni can batch these calls internally. |

**When a newer observation arrives.** For clients with request IDs and policies that can skip observations, allow one running prediction and one pending per robot. Replace a queued observation when the newer one is valid for the same episode and can still meet the handoff. Once a prediction starts, finish it by default. Keep the newest usable observation for the next run and recheck its action ticks before dispatch. Legacy clients keep one request/reply at a time.

**Backpressure.** Return `busy` for a full queue or `deadline_exceeded` when the predicted wait, execution and return would miss handoff. Start with one native batch in flight. Release its slot on completion or confirmed abort.
