# Proposed robotics serving architecture

![Four processes exchange observations and action chunks. The Dynamo frontend selects a replica, the fleet scheduler dispatches work, and the model runner uses AITune for inference.](robotics-serving.svg)

The frontend chooses **where** an observation goes. The fleet scheduler chooses **when** to dispatch it. The model runner owns preprocessing, GPU execution, and action decoding. AITune accelerates inference inside the runner.

### Scheduler–runner interface

| Runner | Dispatch |
|---|---|
| Stock OpenPI or Cosmos WebSocket server | Send one observation per call. Dynamo orders requests by deadline. |
| Batch-capable policy runner | Send compatible observations together via `ExecuteBatch`. The runner builds the tensors and returns one chunk per request ID. |
| Engine with its own scheduler, such as vLLM-Omni | Submit observations asynchronously. The engine forms GPU batches. |

Use the existing WebSocket for compatibility. For native runners, use a typed gRPC interface to advertise batching, session state, and real-time chunking (RTC) support. Return measured batch size and inference time so the scheduler can estimate when the next result will be ready.

### Real-time chunking

At 50 Hz, five committed actions give the server 100 ms before handoff. The robot sends those actions and their tick range with its observation. The scheduler budgets time for queueing, inference, and return. An RTC-capable runner conditions the new chunk on the committed actions. The robot checks the returned episode and tick range before applying it.

[Benchmark and supporting research](README.md#robotics-and-physical-ai-serving-in-dynamo)
