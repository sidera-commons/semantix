use std::{
    collections::BTreeMap,
    sync::Arc,
    time::{Duration, Instant},
};

use crate::{
    DecodeContext, InputAdapter, LoadedModel, ModelDescriptor, ModelExecutor, OutputDecoder,
    Result, RuntimeInput, SemanticError, SemanticValue,
};

/// A model configured with a registered adapter and decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelRegistration {
    /// The portable descriptor to load.
    pub descriptor: ModelDescriptor,
    /// Identifier of the input adapter.
    pub adapter: String,
    /// Identifier of the output decoder.
    pub decoder: String,
}

struct RuntimeModel {
    registration: ModelRegistration,
    loaded: Box<dyn LoadedModel>,
}

/// Execution provenance retained with every semantic output.
#[derive(Clone, Debug, PartialEq)]
pub struct SemanticResult {
    /// Decoded semantic value.
    pub value: SemanticValue,
    /// Executed model identifier.
    pub model_id: String,
    /// Executed model version.
    pub model_version: String,
    /// Backend used to execute the model.
    pub backend: String,
}

/// Per-stage wall-clock timings for one runtime execution.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionTimings {
    /// Time spent adapting application input to tensors.
    pub input_adaptation: Duration,
    /// Time spent executing the loaded model.
    pub model_execution: Duration,
    /// Time spent decoding model outputs.
    pub output_decoding: Duration,
}

impl ExecutionTimings {
    /// Returns the sum of all measured execution stages.
    #[must_use]
    pub fn total(&self) -> Duration {
        self.input_adaptation + self.model_execution + self.output_decoding
    }
}

/// A semantic result together with execution-stage timings.
#[derive(Clone, Debug, PartialEq)]
pub struct ProfiledSemanticResult {
    /// The decoded semantic result.
    pub result: SemanticResult,
    /// Per-stage execution timings.
    pub timings: ExecutionTimings,
}

/// A built semantic-inference runtime.
pub struct SemanticRuntime {
    backend: String,
    adapters: BTreeMap<String, Arc<dyn InputAdapter>>,
    decoders: BTreeMap<String, Arc<dyn OutputDecoder>>,
    models: BTreeMap<String, RuntimeModel>,
}

/// Builder for [`SemanticRuntime`].
pub struct SemanticRuntimeBuilder {
    executor: Arc<dyn ModelExecutor>,
    adapters: BTreeMap<String, Arc<dyn InputAdapter>>,
    decoders: BTreeMap<String, Arc<dyn OutputDecoder>>,
    registrations: Vec<ModelRegistration>,
}

impl SemanticRuntime {
    /// Starts a runtime builder with the selected model executor.
    #[must_use]
    pub fn builder(executor: Arc<dyn ModelExecutor>) -> SemanticRuntimeBuilder {
        SemanticRuntimeBuilder {
            executor,
            adapters: BTreeMap::new(),
            decoders: BTreeMap::new(),
            registrations: Vec::new(),
        }
    }

    /// Adapts, executes, and decodes one input.
    ///
    /// # Errors
    ///
    /// Returns an error when the model is absent or any pipeline stage fails.
    #[allow(clippy::needless_pass_by_value)] // Owns the public pipeline input from the brief.
    pub fn execute(&self, model_id: &str, input: RuntimeInput) -> Result<SemanticResult> {
        Ok(self.execute_profiled(model_id, input)?.result)
    }

    /// Adapts, executes, and decodes one input while recording stage timings.
    ///
    /// # Errors
    ///
    /// Returns an error when the model is absent or any pipeline stage fails.
    #[allow(clippy::needless_pass_by_value)] // Owns the public pipeline input from the brief.
    pub fn execute_profiled(
        &self,
        model_id: &str,
        input: RuntimeInput,
    ) -> Result<ProfiledSemanticResult> {
        let Some(model) = self.models.get(model_id) else {
            #[cfg(feature = "tracing")]
            tracing::debug!(
                target: "semantix::runtime",
                model_id,
                backend = %self.backend,
                stage = "model_lookup",
                "semantic runtime execution failed"
            );
            return execution_failure(
                &self.backend,
                "model_lookup",
                SemanticError::NotFound(format!("model `{model_id}`")),
            );
        };
        #[cfg(feature = "tracing")]
        let span = tracing::debug_span!(
            target: "semantix::runtime",
            "semantix.runtime.execute",
            model_id = %model.registration.descriptor.id,
            model_version = %model.registration.descriptor.version,
            backend = %self.backend,
        );
        #[cfg(feature = "tracing")]
        let _entered = span.enter();
        let Some(adapter) = self.adapters.get(&model.registration.adapter) else {
            return execution_failure(
                &self.backend,
                "adapter_lookup",
                SemanticError::NotFound(format!("adapter `{}`", model.registration.adapter)),
            );
        };
        let Some(decoder) = self.decoders.get(&model.registration.decoder) else {
            return execution_failure(
                &self.backend,
                "decoder_lookup",
                SemanticError::NotFound(format!("decoder `{}`", model.registration.decoder)),
            );
        };
        let started = Instant::now();
        let inputs = observe_execution_stage(
            &self.backend,
            "input_adaptation",
            adapter.adapt(&input, &model.registration.descriptor),
        )?;
        let input_adaptation = started.elapsed();
        let started = Instant::now();
        let outputs = observe_execution_stage(
            &self.backend,
            "model_execution",
            model.loaded.execute(&inputs),
        )?;
        let model_execution = started.elapsed();
        let context = DecodeContext {
            model: &model.registration.descriptor,
            metadata: &model.registration.descriptor.metadata,
            inputs: &inputs,
        };
        let started = Instant::now();
        let value = observe_execution_stage(
            &self.backend,
            "output_decoding",
            decoder.decode(&outputs, &context),
        )?;
        let output_decoding = started.elapsed();
        let timings = ExecutionTimings {
            input_adaptation,
            model_execution,
            output_decoding,
        };
        record_execution(&self.backend, &timings);
        #[cfg(feature = "tracing")]
        tracing::debug!(
            target: "semantix::runtime",
            input_adaptation_seconds = timings.input_adaptation.as_secs_f64(),
            model_execution_seconds = timings.model_execution.as_secs_f64(),
            output_decoding_seconds = timings.output_decoding.as_secs_f64(),
            "semantic runtime execution completed"
        );
        Ok(ProfiledSemanticResult {
            result: SemanticResult {
                value,
                model_id: model.registration.descriptor.id.clone(),
                model_version: model.registration.descriptor.version.clone(),
                backend: self.backend.clone(),
            },
            timings,
        })
    }
}

impl SemanticRuntimeBuilder {
    /// Registers a named input adapter.
    ///
    /// # Errors
    ///
    /// Returns an error when `name` already identifies a registered adapter.
    pub fn register_adapter(
        mut self,
        name: impl Into<String>,
        adapter: Arc<dyn InputAdapter>,
    ) -> Result<Self> {
        let name = name.into();
        if self.adapters.insert(name.clone(), adapter).is_some() {
            return Err(SemanticError::AlreadyRegistered(format!(
                "adapter `{name}`"
            )));
        }
        Ok(self)
    }

    /// Registers a named output decoder.
    ///
    /// # Errors
    ///
    /// Returns an error when `name` already identifies a registered decoder.
    pub fn register_decoder(
        mut self,
        name: impl Into<String>,
        decoder: Arc<dyn OutputDecoder>,
    ) -> Result<Self> {
        let name = name.into();
        if self.decoders.insert(name.clone(), decoder).is_some() {
            return Err(SemanticError::AlreadyRegistered(format!(
                "decoder `{name}`"
            )));
        }
        Ok(self)
    }

    /// Schedules a model for loading when the runtime is built.
    ///
    /// # Errors
    ///
    /// Returns an error when the descriptor's model identifier is already registered.
    pub fn register_model(mut self, registration: ModelRegistration) -> Result<Self> {
        if self
            .registrations
            .iter()
            .any(|entry| entry.descriptor.id == registration.descriptor.id)
        {
            return Err(SemanticError::AlreadyRegistered(format!(
                "model `{}`",
                registration.descriptor.id
            )));
        }
        self.registrations.push(registration);
        Ok(self)
    }

    /// Validates registrations and loads models.
    ///
    /// # Errors
    ///
    /// Returns an error when a referenced component is missing or the executor cannot load a model.
    pub fn build(self) -> Result<SemanticRuntime> {
        let mut models = BTreeMap::new();
        let backend = self.executor.backend_name().to_owned();
        for registration in self.registrations {
            if !self.adapters.contains_key(&registration.adapter) {
                record_model_load_failure(&backend, "adapter_lookup");
                #[cfg(feature = "tracing")]
                tracing::debug!(
                    target: "semantix::runtime",
                    model_id = %registration.descriptor.id,
                    backend = %backend,
                    stage = "adapter_lookup",
                    adapter = %registration.adapter,
                    "semantic runtime model registration failed"
                );
                return Err(SemanticError::NotFound(format!(
                    "adapter `{}`",
                    registration.adapter
                )));
            }
            if !self.decoders.contains_key(&registration.decoder) {
                record_model_load_failure(&backend, "decoder_lookup");
                #[cfg(feature = "tracing")]
                tracing::debug!(
                    target: "semantix::runtime",
                    model_id = %registration.descriptor.id,
                    backend = %backend,
                    stage = "decoder_lookup",
                    decoder = %registration.decoder,
                    "semantic runtime model registration failed"
                );
                return Err(SemanticError::NotFound(format!(
                    "decoder `{}`",
                    registration.decoder
                )));
            }
            #[cfg(feature = "tracing")]
            let span = tracing::debug_span!(
                target: "semantix::runtime",
                "semantix.runtime.model_load",
                model_id = %registration.descriptor.id,
                model_version = %registration.descriptor.version,
                backend = %backend,
            );
            #[cfg(feature = "tracing")]
            let _entered = span.enter();
            let started = Instant::now();
            let loaded = match self.executor.load(&registration.descriptor) {
                Ok(loaded) => loaded,
                Err(error) => {
                    record_model_load_failure(&backend, "model_load");
                    #[cfg(feature = "tracing")]
                    tracing::debug!(
                        target: "semantix::runtime",
                        stage = "model_load",
                        error = %error,
                        "semantic runtime model load failed"
                    );
                    return Err(error);
                }
            };
            let model_load = started.elapsed();
            record_model_load(&backend, model_load);
            #[cfg(feature = "tracing")]
            tracing::debug!(
                target: "semantix::runtime",
                model_load_seconds = model_load.as_secs_f64(),
                "semantic runtime model loaded"
            );
            models.insert(
                registration.descriptor.id.clone(),
                RuntimeModel {
                    registration,
                    loaded,
                },
            );
        }
        Ok(SemanticRuntime {
            backend,
            adapters: self.adapters,
            decoders: self.decoders,
            models,
        })
    }
}

fn observe_execution_stage<T>(backend: &str, stage: &'static str, result: Result<T>) -> Result<T> {
    result.inspect_err(|error| {
        let _ = error;
        record_execution_failure(backend, stage);
        #[cfg(feature = "tracing")]
        tracing::debug!(
            target: "semantix::runtime",
            stage,
            error = %error,
            "semantic runtime execution failed"
        );
    })
}

fn execution_failure<T>(backend: &str, stage: &'static str, error: SemanticError) -> Result<T> {
    record_execution_failure(backend, stage);
    #[cfg(feature = "tracing")]
    tracing::debug!(
        target: "semantix::runtime",
        stage,
        error = %error,
        "semantic runtime execution failed"
    );
    Err(error)
}

#[cfg(feature = "metrics")]
fn record_execution(backend: &str, timings: &ExecutionTimings) {
    metrics::counter!("semantix_runtime_executions_total", "backend" => backend.to_owned())
        .increment(1);
    metrics::histogram!(
        "semantix_runtime_input_adaptation_seconds",
        "backend" => backend.to_owned()
    )
    .record(timings.input_adaptation.as_secs_f64());
    metrics::histogram!(
        "semantix_runtime_model_execution_seconds",
        "backend" => backend.to_owned()
    )
    .record(timings.model_execution.as_secs_f64());
    metrics::histogram!(
        "semantix_runtime_output_decoding_seconds",
        "backend" => backend.to_owned()
    )
    .record(timings.output_decoding.as_secs_f64());
    metrics::histogram!(
        "semantix_runtime_execution_seconds",
        "backend" => backend.to_owned()
    )
    .record(timings.total().as_secs_f64());
}

#[cfg(not(feature = "metrics"))]
fn record_execution(_: &str, _: &ExecutionTimings) {}

#[cfg(feature = "metrics")]
fn record_execution_failure(backend: &str, stage: &'static str) {
    metrics::counter!(
        "semantix_runtime_execution_failures_total",
        "backend" => backend.to_owned(),
        "stage" => stage,
    )
    .increment(1);
}

#[cfg(not(feature = "metrics"))]
fn record_execution_failure(_: &str, _: &'static str) {}

#[cfg(feature = "metrics")]
fn record_model_load(backend: &str, elapsed: Duration) {
    metrics::counter!("semantix_runtime_model_loads_total", "backend" => backend.to_owned())
        .increment(1);
    metrics::histogram!("semantix_runtime_model_load_seconds", "backend" => backend.to_owned())
        .record(elapsed.as_secs_f64());
}

#[cfg(not(feature = "metrics"))]
fn record_model_load(_: &str, _: Duration) {}

#[cfg(feature = "metrics")]
fn record_model_load_failure(backend: &str, stage: &'static str) {
    metrics::counter!(
        "semantix_runtime_model_load_failures_total",
        "backend" => backend.to_owned(),
        "stage" => stage,
    )
    .increment(1);
}

#[cfg(not(feature = "metrics"))]
fn record_model_load_failure(_: &str, _: &'static str) {}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, path::PathBuf, sync::Arc};

    #[cfg(feature = "metrics")]
    use std::sync::Mutex;

    use crate::{
        ClassificationResult, InputAdapter, LoadedModel, ModelDescriptor, ModelExecutor,
        ModelSource, OutputDecoder, RuntimeInput, SemanticValue, Tensor, TensorData, TensorMap,
    };

    use super::{DecodeContext, ModelRegistration, Result, SemanticRuntime};

    struct IdentityAdapter;
    impl InputAdapter for IdentityAdapter {
        fn adapt(&self, input: &RuntimeInput, _: &ModelDescriptor) -> Result<TensorMap> {
            match input {
                RuntimeInput::Tensors(tensors) => Ok(tensors.clone()),
                _ => unreachable!("test input"),
            }
        }
    }
    struct FixedModel;
    impl LoadedModel for FixedModel {
        fn execute(&self, _: &TensorMap) -> Result<TensorMap> {
            Ok([(
                String::from("scores"),
                Tensor::new(vec![2], TensorData::F32(vec![0.1, 0.9]))?,
            )]
            .into())
        }
    }
    struct TestExecutor;
    impl ModelExecutor for TestExecutor {
        fn backend_name(&self) -> &str {
            static BACKEND: &str = "test";
            BACKEND
        }
        fn load(&self, _: &ModelDescriptor) -> Result<Box<dyn LoadedModel>> {
            Ok(Box::new(FixedModel))
        }
    }
    struct TestDecoder;
    impl OutputDecoder for TestDecoder {
        fn decode(&self, _: &TensorMap, _: &DecodeContext<'_>) -> Result<SemanticValue> {
            Ok(SemanticValue::Classification(ClassificationResult {
                label: "positive".into(),
                score: 0.9,
                index: 1,
            }))
        }
    }

    fn runtime() -> SemanticRuntime {
        let descriptor = ModelDescriptor {
            id: "sentiment".into(),
            version: "1".into(),
            source: ModelSource {
                path: PathBuf::from("model.onnx"),
                format: "onnx".into(),
            },
            inputs: vec![],
            outputs: vec![],
            metadata: BTreeMap::new(),
        };
        SemanticRuntime::builder(Arc::new(TestExecutor))
            .register_adapter("identity", Arc::new(IdentityAdapter))
            .unwrap()
            .register_decoder("test", Arc::new(TestDecoder))
            .unwrap()
            .register_model(ModelRegistration {
                descriptor,
                adapter: "identity".into(),
                decoder: "test".into(),
            })
            .unwrap()
            .build()
            .unwrap()
    }

    #[test]
    fn executes_full_pipeline_and_records_provenance() {
        let runtime = runtime();
        let profiled = runtime
            .execute_profiled("sentiment", RuntimeInput::Tensors(TensorMap::new()))
            .unwrap();
        let result = profiled.result;
        assert_eq!(result.backend, "test");
        assert_eq!(result.model_id, "sentiment");
        assert!(matches!(result.value, SemanticValue::Classification(_)));
        assert_eq!(
            profiled.timings.total(),
            profiled.timings.input_adaptation
                + profiled.timings.model_execution
                + profiled.timings.output_decoding
        );
    }

    #[cfg(feature = "metrics")]
    struct CapturingRecorder {
        names: Mutex<Vec<String>>,
    }

    #[cfg(feature = "metrics")]
    impl CapturingRecorder {
        fn record(&self, key: &metrics::Key) {
            self.names.lock().unwrap().push(key.name().into());
        }
    }

    #[cfg(feature = "metrics")]
    impl metrics::Recorder for CapturingRecorder {
        fn describe_counter(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }

        fn describe_gauge(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }

        fn describe_histogram(
            &self,
            _: metrics::KeyName,
            _: Option<metrics::Unit>,
            _: metrics::SharedString,
        ) {
        }

        fn register_counter(
            &self,
            key: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Counter {
            self.record(key);
            metrics::Counter::noop()
        }

        fn register_gauge(&self, key: &metrics::Key, _: &metrics::Metadata<'_>) -> metrics::Gauge {
            self.record(key);
            metrics::Gauge::noop()
        }

        fn register_histogram(
            &self,
            key: &metrics::Key,
            _: &metrics::Metadata<'_>,
        ) -> metrics::Histogram {
            self.record(key);
            metrics::Histogram::noop()
        }
    }

    #[cfg(feature = "metrics")]
    #[test]
    fn records_definitive_runtime_metrics() {
        let recorder = CapturingRecorder {
            names: Mutex::new(Vec::new()),
        };
        metrics::with_local_recorder(&recorder, || {
            let runtime = runtime();
            runtime
                .execute("sentiment", RuntimeInput::Tensors(TensorMap::new()))
                .unwrap();
        });

        let names = recorder.names.lock().unwrap();
        for expected in [
            "semantix_runtime_model_loads_total",
            "semantix_runtime_model_load_seconds",
            "semantix_runtime_executions_total",
            "semantix_runtime_execution_seconds",
            "semantix_runtime_input_adaptation_seconds",
            "semantix_runtime_model_execution_seconds",
            "semantix_runtime_output_decoding_seconds",
        ] {
            assert!(
                names.iter().any(|name| name == expected),
                "missing {expected}"
            );
        }
    }
}
