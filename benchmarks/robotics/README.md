# Closed-loop robot policy evaluation

## Run the RoboLab client on MuJoCo

The current Panda Lift recipe uses the direct OpenPI frontend from upstream Dynamo PR #19998 and a standalone vLLM-Omni Cosmos3 server. Use the updated branch for the serving commands, simulator setup, and measured rollout.

[Run the current recipe](https://github.com/ptarasiewiczNV/dynamo/blob/eval/robolab-cosmos3-lift/benchmarks/robotics/README.md) · [Results on PR #19998](https://github.com/ptarasiewiczNV/dynamo/tree/eval/robolab-cosmos3-lift/benchmarks/robotics/results)

The earlier worker-based experiment is preserved at [commit ea59665716](https://github.com/ptarasiewiczNV/dynamo/blob/ea5966571656b5b194a634761ef247a9a8f8275c/benchmarks/robotics/README.md).
