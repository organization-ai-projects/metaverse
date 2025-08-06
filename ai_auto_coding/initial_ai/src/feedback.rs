use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Feedback {
    pub action_id: Option<String>,
    pub user: String,
    pub comment: String,
    pub score: Option<f32>,
    pub timestamp: String,
}

impl Feedback {
    pub fn new(user: &str, comment: &str, score: Option<f32>, action_id: Option<String>) -> Self {
        Self {
            action_id,
            user: user.to_string(),
            comment: comment.to_string(),
            score,
            timestamp: chrono::Utc::now().to_rfc3339(),
        }
    }
}

/// Simule un feedback humain (à remplacer par une vraie interface ou API)
pub fn get_human_feedback(_action: &str) -> Option<Feedback> {
    // Pour l'instant, retourne None (pas de feedback humain)
    None
}
