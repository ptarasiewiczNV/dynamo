# Proposed robotics serving architecture

![A robot or simulator connects to a Dynamo frontend, which routes to one of N replicas. Each replica contains one scheduler and one model runner.](robotics-serving.svg)

Observations travel left to right. Action chunks return along the same path. Scale each scheduler with its dedicated runner. A runner can use several GPUs. Today the OpenPI relay connects the frontend directly to the policy server. [Current relay](../../lib/backends/openpi/src/engine.rs)

## Process responsibilities

| Process | Responsibility |
|---|---|
| Robot / simulator | Own the control clock. For real-time chunking (RTC), send the committed actions, their ticks and the remaining handoff budget. Apply a chunk only while its episode and ticks are current. |
| Dynamo frontend | Route to a compatible replica by estimated finish time. Send updates to the scheduler handling the active request. Preserve affinity for models with episode state. Cap incoming observation bytes and outgoing reply bytes per robot. |
| Scheduler | Bound the queue by request count and bytes. Batch compatible observations by deadline. Only the endpoint adapter depends on Dynamo for discovery, transport and cancellation. |
| Model runner | Prepare tensors and execute any model forward, enhanced with AITune. Own model state and any KV cache. RTC-capable policies condition on committed actions. |

## Transport by link

| Link | Protocol and payload |
|---|---|
| Robot ↔ frontend | Start with persistent OpenPI WebSocket over TCP. Binary MessagePack carries camera and state arrays upstream and action chunks downstream. Negotiate RTC fields and overload replies with capable clients. |
| Frontend ↔ scheduler | Use Dynamo request/response planes over TCP with MessagePack. Forward the observation bytes unchanged. The batching core reads the header with the request ID, byte count, compatibility key and remaining budget. |
| Scheduler ↔ native runner | Define `ExecuteBatch` independently of transport. Send request IDs and inline observations or buffer descriptors. Return one chunk per ID plus timing. gRPC/Protobuf supplies typed calls, deadlines and cancellation. With ZeroMQ IPC, the adapter must implement those semantics. |
| Scheduler ↔ existing runner | Keep the OpenPI WebSocket for OpenPI and compatible Cosmos servers. Send one observation per call. For engines such as vLLM-Omni that batch internally, cap submissions and let the engine form GPU batches. |

**When a newer observation arrives.** For clients with request IDs and policies that can skip observations, allow one running prediction and one pending per robot. Replace a queued observation when the newer one is valid for the same episode and can still meet the handoff. Once a prediction starts, finish it by default. Keep the newest usable observation for the next run and recheck its action ticks before dispatch. Legacy clients keep one request/reply at a time.

**Backpressure.** Return `busy` for a full queue or `deadline_exceeded` when the predicted wait, execution and return would miss handoff. Start with one native batch in flight. Release its slot on completion or confirmed abort.

## Where transport affects latency

- **Same host.** For 2.64 MiB requests and 1 KiB replies, local p95 round trips were 2.4 ms for ZeroMQ IPC, 4.5 ms for gRPC/TCP and 4.8 ms for WebSocket/TCP. WebSocket took 0.075 ms at 1 KiB. Two Python processes exchanged prebuilt bytes over warm, unencrypted connections, one call at a time (600 timed calls per case). Test shared host buffers next to avoid copying camera data across this hop.
- **Robot over 5G.** Three raw 640 × 480 RGB frames take 1.11 s to upload at 20 Mb/s of usable bandwidth. For wireless serving, encode on the robot and assemble timestamped observations at the edge. Compare WIXL with persistent binary WebSocket using the same codec, bitrate and edge location. Measure p99 time from capture to first applied action and the fraction of missed handoffs.
- **Edge decoder ↔ remote GPU runner.** If the decoder already produces GPU tensors, evaluate NIXL for the bulk transfer. Send the registered-buffer descriptor with the request and release the buffer after consumption. Its UCX backend supports TCP and RDMA on suitable fabrics. [Dynamo NIXL Connect](../../docs/fern/pages/reference/nixl-connect/overview.mdx) · [UCX backend](https://docs.nvidia.com/nixl/user-guide/backend-selection/ucx/)

[vLLM comparison and queueing example](VLLM_COMPARISON.md) · [Benchmark and serving research](README.md#robotics-and-physical-ai-serving-in-dynamo)
