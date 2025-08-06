use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "mode")]
pub enum AIAction {
    Append {
        path: String,
        content: String,
    },
    Overwrite {
        path: String,
        content: String,
    },
    InsertAt {
        path: String,
        content: String,
        line: usize,
    },
}
