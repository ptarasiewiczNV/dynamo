# Proposed robotics serving architecture

```mermaid
flowchart TB
    C["1. Robot client / environment<br/>Captures observations and executes actions"]
    F["2. Dynamo frontend<br/>Routes the session to a replica"]
    S["3. Fleet scheduler<br/>Checks deadlines and selects requests"]
    R["4. Model runner<br/>Any model forward, enhanced with AITune"]

    C <-->|"OpenPI WebSocket · MessagePack"| F
    F <-->|"Dynamo request and response planes · TCP"| S
    S <-->|"Native runner: gRPC · Protobuf<br/>OpenPI-compatible server: WebSocket · MessagePack"| R
```

Observations travel down the diagram and action chunks return up it. This design uses TCP between the frontend and scheduler. The runner adapter owns model-specific preprocessing and action decoding. [View as an image](robotics-serving.svg)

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
