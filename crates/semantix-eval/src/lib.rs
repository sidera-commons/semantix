//! Deterministic conformance helpers for Semantix.
#![allow(missing_docs)] // Public report fields mirror stable JSON output.
#![allow(
    clippy::cast_precision_loss,
    clippy::missing_errors_doc,
    clippy::too_many_lines
)]

mod module_cases;
mod module_report;
mod module_runner;
mod retrieval_metrics;

pub use module_cases::ModuleEvaluationFailure;
pub use module_report::ModuleEvaluationReport;
pub use module_runner::evaluate_module;
pub use retrieval_metrics::RetrievalMetrics;

use semantix_core::{Result, RuntimeInput, SemanticRuntime, SemanticValue};

/// One deterministic expected runtime result.
#[derive(Clone, Debug, PartialEq)]
pub struct ConformanceCase {
    /// Case name included in failures.
    pub name: String,
    /// Registered model to invoke.
    pub model_id: String,
    /// Input sent to the runtime.
    pub input: RuntimeInput,
    /// Expected decoded semantic output.
    pub expected: SemanticValue,
}

/// A failing case and its diagnostic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConformanceFailure {
    /// Case name.
    pub name: String,
    /// Failure details.
    pub message: String,
}

/// Executes cases in order and reports every mismatch without nondeterminism.
#[must_use]
pub fn evaluate(runtime: &SemanticRuntime, cases: &[ConformanceCase]) -> Vec<ConformanceFailure> {
    cases
        .iter()
        .filter_map(
            |case| match runtime.execute(&case.model_id, case.input.clone()) {
                Ok(result) if result.value == case.expected => None,
                Ok(result) => Some(ConformanceFailure {
                    name: case.name.clone(),
                    message: format!("expected {:?}, got {:?}", case.expected, result.value),
                }),
                Err(error) => Some(ConformanceFailure {
                    name: case.name.clone(),
                    message: error.to_string(),
                }),
            },
        )
        .collect()
}

/// Executes one case and returns the native runtime error or a mismatch message.
///
/// # Errors
///
/// Returns an error when execution fails or its semantic result differs from the expected value.
pub fn assert_case(runtime: &SemanticRuntime, case: &ConformanceCase) -> Result<()> {
    let result = runtime.execute(&case.model_id, case.input.clone())?;
    if result.value == case.expected {
        Ok(())
    } else {
        Err(semantix_core::SemanticError::InvalidInput(format!(
            "conformance case `{}` expected {:?}, got {:?}",
            case.name, case.expected, result.value
        )))
    }
}
