# Panda Lift on Dynamo PR #19998

The stock RoboLab `Cosmos3Client` drove a MuJoCo Panda arm for 96 steps. Dynamo's direct OpenPI frontend relayed observations to a standalone vLLM-Omni server running `nvidia/Cosmos3-Nano-Policy-DROID`. One RTX A6000 served the model and a second RTX A6000 rendered the scene. The run used Dynamo frontend source `646becf0a5`, vLLM-Omni 0.34.0, robosuite 1.5.2, MuJoCo 3.3.7 and RoboLab `dc338388`. The [Nano recipe](../omni.md) pins the checkpoint, framework and container image.

On simulator seed 0, the client fetched three 32 × 8 action chunks at steps 0, 32 and 64. The largest displacement of any arm joint from its start was 1.127 rad. The cube rose 0.000 m and the episode ended without a lift. The client left policy sampling unseeded. [RoboLab rollout](lift-robolab-seed0.json)

In a second 96-step episode, the capture runner sent a seed with each request and saved the exact observation bytes. Replaying all three requests directly against the same running Omni server reproduced its metadata and all 768 float32 action values returned through Dynamo. This checks serving parity on those observations. [Capture run](lift-capture-seed0.json) · [Native replay](lift-native-replay.json)
