<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# Nemotron 4 speech on Dynamo

**Status as of December 14, 2026.** The checks covered how Dynamo moves audio and text. None of the recorded runs loaded Nemotron 4 weights. End-to-end inference remains unverified for AudioLM, text-to-speech (TTS) and turn taking (TTM).

## What we tested for Nemotron 4

| Workload | Test | Result |
| --- | --- | --- |
| AudioLM | Prepare complete WAV clips as audio-only chat messages. Check frontend helpers and the Rust vLLM transport separately. | The Python helper preserved both `audio_url` clips byte for byte. The Rust transport forwarded audio to a mock gRPC server and rejected a model without multimodal support. We did not test incremental audio input or verify a model answer. |
| TTS | Send complete text through the Dynamo frontend and a temporary Python adapter to a mock speech server. | Three isolated runs returned the expected PCM and WAV bytes in chunks. A control using token input registration failed to expose the speech route. This test bypassed the vLLM sidecar and Omni worker. |
| TTM | No recorded test. | The model's serving interface and turn decisions still need verification. |

## Current Dynamo and the direct prototype

[Current Dynamo](https://github.com/ai-dynamo/dynamo/tree/873a12334ce22b15590404cb566b72b8f82607af) includes the vLLM sidecar and Python workers. The [direct OpenAI prototype](https://github.com/ai-dynamo/dynamo/issues/20831) connects the frontend to an existing server. It validates HTTP requests and converts responses. A [separate WebSocket relay](https://github.com/ptarasiewiczNV/dynamo/pull/7) forwards messages to one configured server using that server's protocol.

| Input → output | Current Dynamo | Direct prototype |
| --- | --- | --- |
| Complete audio → text | Multimodal chat through a compatible vLLM worker or sidecar. Use `audio_url` for the tested request shape. | `POST /v1/chat/completions` with JSON or streaming text output. No multipart `/v1/audio/transcriptions` route. |
| Incremental audio → text | `dynamo.vllm.realtime` handles supported models and Dynamo session events. | Relay `/v1/realtime` if the server accepts streaming audio. An HTTP chat response streamed over SSE still takes a complete input. |
| Complete text → audio | `dynamo.vllm.omni` has a speech handler for supported models. The token-based vLLM sidecar alone does not provide this route. | `POST /v1/audio/speech` for binary audio. For streamed PCM, request `"stream": true` and `"stream_format": "audio"`. |
| Incremental text → audio | The Omni HTTP speech handler takes the full text up front. | Relay `/v1/audio/speech/stream` if the server supports incremental text. |
| Turn taking | No verified TTM integration. | A server can own turn detection inside a realtime session. The relay does not invoke a separate TTM model or coordinate the speech pipeline. |

## What worked on GPUs with other models

These [HTTP](https://github.com/ai-dynamo/dynamo/pull/20845) and [WebSocket](https://github.com/ptarasiewiczNV/dynamo/pull/7) prototype checks used vLLM and vLLM-Omni 0.34.0.

- **Qwen3-ASR** handled a complete audio chat request while a realtime session used the same server. One longer clip produced repeated text both natively and through Dynamo. **Voxtral** transcribed that clip correctly through the relay.
- **Qwen3-TTS** returned WAV and PCM over HTTP. Over WebSocket it returned PCM before the client sent the last text fragment. Transcribing the audio recovered both sentences.

## Next checkpoint checks

1. **AudioLM** — Send two different spoken questions without text hints to the native server and then through Dynamo. Check that the answers match each question. Test chunked input separately if the server exposes a realtime endpoint.
2. **TTS** — Synthesize the same sentence natively and through Dynamo. Decode the audio and check the words. For incremental input, verify that audio arrives before the last text fragment.
3. **TTM** — Identify who runs turn detection. Compare a pause mid-sentence with a completed turn and verify when the system decides to respond.
