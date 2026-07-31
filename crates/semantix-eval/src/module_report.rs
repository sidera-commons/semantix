use crate::{ModuleEvaluationFailure, RetrievalMetrics};
use serde::{Deserialize, Serialize};
/// Complete module retrieval evaluation report, suitable for human or JSON output.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModuleEvaluationReport {
    pub metrics: RetrievalMetrics,
    pub failures: Vec<ModuleEvaluationFailure>,
}
