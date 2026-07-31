use semantix_module::ItemId;
use serde::{Deserialize, Serialize};
/// One retrieval-evaluation failure with deterministic case identity.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModuleEvaluationFailure {
    pub case_id: String,
    pub message: String,
    pub actual_top_1: Option<ItemId>,
}
