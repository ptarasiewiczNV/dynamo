// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bridge the frontend's typed text routers to an Omni engine.

use dynamo_frontend_protocols::openai::{
    audios::{NvAudioSpeechResponse, NvCreateAudioSpeechRequest},
    chat_completions::{NvCreateChatCompletionRequest, NvCreateChatCompletionStreamResponse},
    completions::{NvCreateCompletionRequest, NvCreateCompletionResponse},
};
use serde::{Serialize, de::DeserializeOwned};

use super::*;
use crate::GenerateContext;
use crate::error::{invalid_argument, stream_incomplete};
use crate::experimental::omni::{OmniChunk, OmniEngine, OmniFrame, OmniRequest, Operation};
use dynamo_frontend_protocols::openai::audios::AudioData;
use dynamo_runtime::protocols::maybe_error::MaybeError;
use futures::StreamExt;
const SUPPORTED: ModelType = ModelType::Chat
    .union(ModelType::Completions)
    .union(ModelType::Audios);

pub(super) fn validate(config: &WorkerConfig) -> Result<(), DynamoError> {
    if config.disaggregation_mode != DisaggregationMode::Aggregated
        || config.model_input != ModelInput::Text
    {
        return Err(invalid_argument(
            "direct Omni engines require aggregated mode and text input",
        ));
    }
    if config.route_to_encoder {
        return Err(invalid_argument(
            "direct Omni engines cannot route to an encoder",
        ));
    }
    let endpoints = resolve_model_type(config)?;
    if !SUPPORTED.contains(endpoints) {
        return Err(invalid_argument(format!(
            "unsupported direct Omni endpoints: {}",
            endpoints - SUPPORTED
        )));
    }
    Ok(())
}

#[derive(Default)]
pub(super) struct OmniDispatch {
    pub(super) engines: parking_lot::RwLock<HashMap<u64, Arc<dyn OmniEngine>>>,
}

pub(super) trait Request: Data + Serialize {
    const OPERATION: Operation;
    type Response: Data + DeserializeOwned;
    fn decode(chunk: OmniChunk) -> Result<Self::Response, DynamoError>;
}

fn decode_json<T: DeserializeOwned>(chunk: OmniChunk) -> Result<T, DynamoError> {
    let OmniChunk::Json(value) = chunk else {
        return Err(stream_incomplete("expected JSON from the Omni engine"));
    };
    serde_json::from_value(value).map_err(|_| stream_incomplete("invalid Omni response"))
}

impl Request for NvCreateChatCompletionRequest {
    const OPERATION: Operation = Operation::Chat;
    type Response = NvCreateChatCompletionStreamResponse;
    fn decode(chunk: OmniChunk) -> Result<Self::Response, DynamoError> {
        decode_json(chunk)
    }
}

impl Request for NvCreateCompletionRequest {
    const OPERATION: Operation = Operation::Completion;
    type Response = NvCreateCompletionResponse;
    fn decode(chunk: OmniChunk) -> Result<Self::Response, DynamoError> {
        decode_json(chunk)
    }
}

impl Request for NvCreateAudioSpeechRequest {
    const OPERATION: Operation = Operation::Speech;
    type Response = NvAudioSpeechResponse;
    fn decode(chunk: OmniChunk) -> Result<Self::Response, DynamoError> {
        let OmniChunk::Audio { format, bytes } = chunk else {
            return Err(stream_incomplete("expected audio from the Omni engine"));
        };
        let mut response = NvAudioSpeechResponse::empty();
        response.data.push(AudioData {
            output_format: format,
            bytes: Some(bytes),
            url: None,
            b64_json: None,
        });
        Ok(response)
    }
}

impl OmniDispatch {
    pub(super) fn register(self: &Arc<Self>, drt: &DistributedRuntime) -> Result<(), Error> {
        drt.register_direct_dispatch::<NvCreateChatCompletionRequest, _>(self.clone())?;
        drt.register_direct_dispatch::<NvCreateCompletionRequest, _>(self.clone())?;
        drt.register_direct_dispatch::<NvCreateAudioSpeechRequest, _>(self.clone())?;
        drt.register_direct_dispatch::<OmniFrame, Annotated<OmniFrame>>(self.clone())
    }
}

#[async_trait]
impl<T: Request> StreamingDispatch<T, Annotated<T::Response>> for OmniDispatch {
    async fn generate(
        &self,
        request: SingleIn<AddressedRequest<T>>,
    ) -> Result<ManyOut<Annotated<T::Response>>, Error> {
        let (addressed, context) = request.into_parts();
        let timeout = addressed.establish_timeout();
        let (request, _, instance) = addressed.into_parts();
        let (id, engine) = routed_engine(&self.engines, instance)?;
        let ctx = context.context();
        let setup = async {
            let body = serde_json::to_value(request)
                .map_err(|_| invalid_argument("cannot encode Omni request"))?;
            let mut chunks = engine
                .generate(
                    OmniRequest {
                        operation: T::OPERATION,
                        body,
                    },
                    GenerateContext::new(ctx.clone(), None),
                )
                .await?;
            let stream = async_stream::stream! {
                while let Some(chunk) = chunks.next().await {
                    match chunk.and_then(T::decode) {
                        Ok(data) => yield Annotated::from_data(data),
                        Err(error) => {
                            yield Annotated::from_err(error);
                            break;
                        }
                    }
                }
            };
            Ok::<ManyOut<Annotated<T::Response>>, Error>(ResponseStream::new(
                Box::pin(stream),
                ctx.clone(),
            ))
        };
        tokio::select! {
            biased;
            _ = ctx.stopped() => Ok(ResponseStream::new(Box::pin(futures::stream::empty()), ctx.clone())),
            result = establish(id, timeout, ctx.clone(), setup, engine_open_error) => result,
        }
    }

    async fn generate_bidirectional(
        &self,
        _: Instance,
        _: String,
        _: ManyIn<T>,
    ) -> Result<ManyOut<Annotated<T::Response>>, Error> {
        Err(invalid_argument("expected a single Omni request").into())
    }
}

#[async_trait]
impl StreamingDispatch<OmniFrame, Annotated<OmniFrame>> for OmniDispatch {
    async fn generate(
        &self,
        _: SingleIn<AddressedRequest<OmniFrame>>,
    ) -> Result<ManyOut<Annotated<OmniFrame>>, Error> {
        Err(invalid_argument("expected a bidirectional Omni session").into())
    }

    async fn generate_bidirectional(
        &self,
        instance: Instance,
        _: String,
        input: ManyIn<OmniFrame>,
    ) -> Result<ManyOut<Annotated<OmniFrame>>, Error> {
        let (_, engine) = routed_engine(&self.engines, Some(instance))?;
        let ctx = input.context();
        let frames = input
            .into_parts()
            .0
            .take()
            .ok_or_else(|| invalid_argument("session has no input"))?;
        let output = engine
            .generate_bidirectional(frames.boxed())
            .await
            .map_err(engine_open_error)?;
        let stream = output.map(|frame| match frame {
            Ok(data) => Annotated::from_data(data),
            Err(error) => Annotated::from_err(error),
        });
        Ok(ResponseStream::new(Box::pin(stream), ctx))
    }
}
