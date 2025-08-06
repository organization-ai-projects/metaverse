use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::fs::{self, OpenOptions};
use std::io::Write;

#[derive(Serialize, Deserialize, Debug, Clone)]
pub enum HistoryEventType {
    ActionApplied,
    RewardEvaluated,
    RollbackPerformed,
    Info,
    Error,
}

#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct HistoryEvent {
    pub timestamp: DateTime<Utc>,
    pub event_type: HistoryEventType,
    pub description: String,
    pub details: Option<serde_json::Value>,
}

pub struct HistoryLogger {
    pub path: String,
}

impl HistoryLogger {
    pub fn new(path: &str) -> Self {
        Self {
            path: path.to_string(),
        }
    }

    pub fn log_event(
        &self,
        event_type: HistoryEventType,
        description: &str,
        details: Option<serde_json::Value>,
    ) {
        let event = HistoryEvent {
            timestamp: Utc::now(),
            event_type,
            description: description.to_string(),
            details,
        };
        if let Ok(json) = serde_json::to_string(&event) {
            let mut file = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
                .expect("Unable to open history log file");
            let _ = writeln!(file, "{}", json);
        }
    }

    pub fn read_all(&self) -> Vec<HistoryEvent> {
        if let Ok(content) = fs::read_to_string(&self.path) {
            content
                .lines()
                .filter_map(|line| serde_json::from_str::<HistoryEvent>(line).ok())
                .collect()
        } else {
            vec![]
        }
    }
}
