# What Dynamo robotics can borrow from vLLM V1

**Give each replica one scheduling authority and one logical execution target.** In vLLM, the EngineCore owns the scheduler and calls an executor. The executor can drive a local worker or a group of workers. For the [Dynamo proposal](ARCHITECTURE.md), the first target is a runner process serving one GPU. Keeping the interface at the replica level leaves room for a sharded policy behind the same endpoint. [vLLM v0.34.0 architecture](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/design/arch_overview.md) · [Single-process executor](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/executor/uniproc_executor.py)

| Decision | vLLM V1 online serving | Proposed Dynamo robotics serving |
|---|---|---|
| Select a replica | The HTTP API server handles inputs and streams outputs. With internal data-parallel routing, API servers reach EngineCores over ZMQ. Routing uses engine load reports plus the API client's own in-flight count to account for recent dispatches. | The WebSocket frontend routes a session to a compatible scheduler over Dynamo TCP. Track work just assigned as well as reported queue delay. Preserve affinity when a runner holds episode state. |
| Form a batch | One EngineCore per data-parallel rank owns waiting and running requests. Each scheduling iteration assigns token work subject to sequence, token and KV capacity. | One scheduler per policy replica groups compatible observations under a measured time budget. Start with complete action chunks. A denoising step is a useful scheduling boundary only if the backend supports resuming it. |
| Execute and complete | The executor dispatches a typed scheduling decision. Each GPU worker hosts a model runner that prepares device inputs and calls the model. The core consumes the result, updates requests, and returns outputs to the API server. | Dispatch request IDs, observations and RTC prefixes to one endpoint. Its adapter owns transforms, device tensors and AITune execution. Return one indexed chunk per robot plus timing and freed capacity. |

With two data-parallel ranks and tensor parallelism of two, vLLM has **two independent schedulers and four GPU workers**. Each pair of GPUs cooperates on the same scheduled batch. Multiple API processes can feed either rank. This is why a 1:1 scheduler-to-endpoint contract can also serve a multi-GPU model. [Data-parallel deployment](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/serving/data_parallel_deployment.md) · [Replica selection](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core_client.py#L1666-L1708) · [EngineCore scheduling loop](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py#L662-L688)

## Where work waits

vLLM v0.34.0 has three distinct controls:

- **API admission.** Optional `--max-num-queued-reqs` counts waiting **and running** requests across the ranks an API server routes to. `--max-num-queued-tokens` limits estimated prefill backlog. Both default to unset. When enabled, they allow the API to reject overload with HTTP 503. Counts can be approximate across API processes. [Admission checks](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/async_llm.py#L308-L370) · [Configuration](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/config/scheduler.py#L91-L126)
- **Replica scheduling.** Accepted requests wait at the EngineCore. `--max-num-seqs` and `--max-num-batched-tokens` constrain execution per iteration. A batch-size limit alone leaves incoming requests free to accumulate. [Scheduler queues](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/core/sched/scheduler.py#L209-L231)
- **Executor backpressure.** When execution is pipelined, EngineCore bounds the batches in flight. Once the pipeline fills, the core consumes a completion before submitting more work. This protects the downstream worker independently of frontend admission. [Batch queue](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/v1/engine/core.py#L700-L764)

## Where Dynamo should apply backpressure

```mermaid
sequenceDiagram
    participant C as Robot client
    participant F as Frontend
    participant S as Replica scheduler
    participant R as Native runner
    C->>F: Observation, episode, remaining handoff budget
    F->>S: Submit or update the pending observation
    alt Queue full or predicted handoff miss
        S-->>F: Busy or deadline exceeded
        F-->>C: Return status for this observation
    else Admitted
        S->>S: Queue compatible observations by deadline
        S->>R: Dispatch batch when execution slot is free
        R-->>S: Chunks, IDs, timings, slot released
        S-->>F: Result for each request
        F-->>C: Action chunk and valid ticks
    end
```

| Owner | Proposed bound and overload behavior |
|---|---|
| Robot and frontend | The robot keeps executing committed actions. Route newer observations for its active request to the same scheduler. Bound image bytes and outbound buffering per connection so a slow client cannot hold a runner slot. The existing relay already uses a capacity-one input channel for transport flow control. Application admission also needs the robot's handoff budget. [Current relay](../../lib/frontend/llm/src/http/service/robot_openpi.rs) |
| Replica scheduler | Own the native batching queue. Enforce request and byte limits at enqueue. Reserve capacity locally because two frontends can observe the same free slot. Before admission and dispatch, check queued work, residual running work, batch duration, and return allowance against handoff time. Keep at most one pending prediction per robot. If the policy allows skipping observations, replace queued work with a newer feasible observation from the same episode. Recheck the committed prefix and deadline before dispatch. |
| Runner | Start with one batch in flight per native runner. Finish a running batch by default. Consider cancelling one member only if its result is obsolete, the runner can stop it independently and switching leaves time for a useful reply. Return capacity on completion or confirmed abort. If vLLM-Omni or another backend owns batching, submit individual requests subject to an in-flight cap and let its queue form batches. For opaque WebSocket servers, conservatively start with one outstanding call per runner. [vLLM-Omni policy interface](https://docs.vllm.ai/projects/vllm-omni/en/latest/serving/openpi_api/) |
| Reply to the robot | Negotiate request IDs and per-observation `superseded`, `busy` and `deadline_exceeded` statuses for RTC clients. A replacement closes the old queued request as `superseded`. A full replica can trigger a different placement only if affinity, request acceptance, and the remaining deadline allow it. Expire a missed observation and request a fresh one. On disconnect or reset, cancel queued work and discard late results from the old episode. |

For example, a robot with 100 ms before handoff needs 65 ms for a candidate batch and 15 ms for return and application. It has **20 ms left for all waiting**, including any batch already executing. If that batch has 30 ms left, the replica should decline immediately, even with zero requests in its waiting queue.

Measure oldest queue age, predicted and actual wait, in-flight batches, refusals by reason, and capture-to-first-applied-action latency. Check per-robot underruns under synchronized bursts. These measurements show whether scaling replicas or reducing batch wait improves the physical handoff.
