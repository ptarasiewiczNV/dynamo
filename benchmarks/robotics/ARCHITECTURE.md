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

| Link | Protocol and payload |
|---|---|
| Robot ↔ frontend (OpenPI) | Persistent WebSocket over TCP. Binary MessagePack carries camera and state arrays upstream and action chunks downstream. Negotiate RTC fields and overload replies with capable clients. |
| Robot ↔ edge (5G) | **WIXL is a candidate for the wireless link.** Encode camera frames on the robot. An edge adapter would assemble timestamped frames and robot state into observations for the frontend and return action chunks to the robot. |
| Frontend ↔ scheduler | Direct gRPC over HTTP/2. A proposed unary `Predict` call carries one observation as opaque bytes plus request, episode and sequence IDs, a compatibility key and the remaining handoff budget. RTC requests also supply committed actions and their ticks. Each call returns an action chunk or a status. `GetStatus` reports model capabilities and queue load for routing. |
| Scheduler ↔ native runner | Define `ExecuteBatch` independently of transport. Send request IDs and inline observations or buffer descriptors. Return one chunk per ID plus timing. gRPC/Protobuf supplies typed calls, deadlines and cancellation. With ZeroMQ IPC, the adapter must implement those semantics. |
| Scheduler ↔ existing runner | Keep the OpenPI WebSocket for OpenPI and compatible Cosmos servers. Send one observation per call. For engines such as vLLM-Omni that batch internally, cap submissions and let the engine form GPU batches. |

Start with configured replica addresses. The Dynamo frontend adapter maps each replica to a gRPC channel, propagates deadlines and cancellation, and translates replies for the robot.

**When a newer observation arrives.** For clients with request IDs and policies that can skip observations, allow one running prediction and one pending per robot. Replace a queued observation when the newer one is valid for the same episode and can still meet the handoff. Once a prediction starts, finish it by default. Keep the newest usable observation for the next run and recheck its action ticks before dispatch. Legacy clients keep one request/reply at a time.

**Backpressure.** Return `busy` for a full queue or `deadline_exceeded` when the predicted wait, execution and return would miss handoff. Start with one native batch in flight. Release its slot on completion or confirmed abort.
