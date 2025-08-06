use crate::ai_action::AIAction;
use crate::brain::brain_trait::Brain;
use crate::brain::universal_brain::UniversalBrain;
use crate::symbolic::SymbolicEngine;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use uuid::Uuid;

#[derive(Debug, Serialize, Deserialize)]
pub struct AgentActionLog {
    pub id: Uuid,
    pub action: AIAction,
    pub confidence: Option<f32>,
    pub result: Option<String>, // "accepted", "refused", "error", etc.
    pub feedback_details: Option<String>, // extra details (error, score, etc.)
    pub timestamp: DateTime<Utc>,
}

pub struct AgentAi {
    pub brain: UniversalBrain,
    pub memory: Vec<AgentActionLog>,
    // other possible fields: state, strategy, etc.
}

impl AgentAi {
    pub fn new(brain: UniversalBrain) -> Self {
        Self {
            brain,
            memory: Vec::new(),
        }
    }

    pub fn propose_actions(&mut self, input: &str) -> Vec<AIAction> {
        // Action generation based on the AI brain (UniversalBrain)
        let symbolic_engine = SymbolicEngine {};
        let input_vec = symbolic_engine.encode_symbolic(input, 4); // 4 = input size, adapt as needed
        let output = match &mut self.brain {
            UniversalBrain::Mamba(mb) => mb.forward(&input_vec),
            // Add other variants if needed
        };
        let out_decoded = match &mut self.brain {
            UniversalBrain::Mamba(mb) => mb.decode_output(&output),
        };
        // Assume out_decoded is a JSON of AI actions
        let actions: Vec<AIAction> = match serde_json::from_str(&out_decoded) {
            Ok(actions) => actions,
            Err(e) => {
                println!("AI actions decoding error: {}", e);
                vec![]
            }
        };
        // Log in memory
        for action in &actions {
            let log = AgentActionLog {
                id: Uuid::now_v7(),
                action: action.clone(),
                confidence: Some(1.0),
                result: None,
                feedback_details: None,
                timestamp: Utc::now(),
            };
            self.memory.push(log);
        }
        actions
    }

    /// Donne un feedback sur une action loggée (par UUID ou index)
    pub fn feedback(&mut self, action_id: Uuid, result: &str, details: Option<&str>) {
        if let Some(log) = self.memory.iter_mut().find(|l| l.id == action_id) {
            log.result = Some(result.to_string());
            log.feedback_details = details.map(|s| s.to_string());
            // No brain modification here (security)
        }
    }

    /// Export des couples (action, feedback) pour fine-tuning (JSONL)
    pub fn export_for_finetune<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let mut lines = Vec::new();
        for log in &self.memory {
            // Only export actions that received feedback
            if let Some(result) = &log.result {
                let export = serde_json::json!({
                    "id": log.id,
                    "action": &log.action,
                    "result": result,
                    "feedback_details": &log.feedback_details,
                    "timestamp": log.timestamp,
                });
                lines.push(serde_json::to_string(&export).map_err(|e| e.to_string())?);
            }
        }
        fs::write(path, lines.join("\n")).map_err(|e| e.to_string())
    }

    /// Sauvegarde la mémoire de l'agent sur disque (JSON)
    pub fn save_memory<P: AsRef<Path>>(&self, path: P) -> Result<(), String> {
        let json = serde_json::to_string_pretty(&self.memory).map_err(|e| e.to_string())?;
        fs::write(path, json).map_err(|e| e.to_string())
    }

    /// Recharge la mémoire de l'agent depuis un fichier JSON
    pub fn load_memory<P: AsRef<Path>>(&mut self, path: P) -> Result<(), String> {
        let data = fs::read_to_string(path).map_err(|e| e.to_string())?;
        self.memory = serde_json::from_str(&data).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Analyse la mémoire et ajuste la stratégie locale de génération d'actions
    /// (ex : évite de reproposer des actions déjà refusées, adapte le style, pondère selon feedback)
    pub fn analyze_memory_and_adjust(&self, actions: &mut Vec<AIAction>) {
        // On collecte les actions refusées ou en erreur
        let refused: Vec<&AgentActionLog> = self
            .memory
            .iter()
            .filter(|log| matches!(log.result.as_deref(), Some("refused") | Some("error")))
            .collect();

        // Filtrer les actions déjà refusées (égalité stricte)
        actions.retain(|a| !refused.iter().any(|log| log.action == *a));

        // Pondération adaptative : si feedback_details contient certains mots-clés, on peut pondérer ou modifier la suggestion
        // (ex : "trop verbeux", "pas assez clair", etc.)
        // Ici, on affiche un avertissement si un pattern est détecté (exemple simple)
        for log in &refused {
            if let Some(details) = &log.feedback_details {
                if details.contains("verbeux") {
                    println!(
                        "[AgentAI] Pattern détecté : actions trop verbeuses refusées récemment."
                    );
                }
                if details.contains("pas assez clair") {
                    println!(
                        "[AgentAI] Pattern détecté : manque de clarté dans les actions refusées."
                    );
                }
                // Ajouter d'autres patterns selon besoin
            }
        }
        // (Optionnel) : ici, on pourrait modifier les actions proposées selon les patterns détectés
    }

    /// Résumé explicatif des patterns d'échec ou de refus pour l'utilisateur
    pub fn summarize_fail_patterns(&self) -> String {
        let mut patterns: HashMap<String, usize> = HashMap::new();
        for log in &self.memory {
            if let Some(result) = &log.result {
                if result == "refused" || result == "error" {
                    if let Some(details) = &log.feedback_details {
                        let key = details.to_lowercase();
                        *patterns.entry(key).or_insert(0) += 1;
                    }
                }
            }
        }
        if patterns.is_empty() {
            "Aucun pattern d'échec détecté récemment.".to_string()
        } else {
            let mut out = String::from("Patterns d'échec détectés :\n");
            for (k, v) in patterns {
                out.push_str(&format!("- {} ({} fois)\n", k, v));
            }
            out
        }
    }
    /// Sauvegarde le cerveau IA (UniversalBrain) sur disque (JSON)
    pub fn save_brain<P: AsRef<std::path::Path>>(&self, path: P) -> Result<(), String> {
        serde_json::to_writer_pretty(
            std::fs::File::create(path).map_err(|e| e.to_string())?,
            &self.brain,
        )
        .map_err(|e| e.to_string())
    }

    /// Recharge le cerveau IA depuis un fichier JSON
    pub fn load_brain<P: AsRef<std::path::Path>>(&mut self, path: P) -> Result<(), String> {
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        self.brain = serde_json::from_reader(file).map_err(|e| e.to_string())?;
        Ok(())
    }

    /// Sauvegarde l'agent complet (cerveau + mémoire)
    pub fn save_agent<P: AsRef<std::path::Path>>(
        &self,
        brain_path: P,
        memory_path: P,
    ) -> Result<(), String> {
        self.save_brain(&brain_path)?;
        self.save_memory(&memory_path)?;
        Ok(())
    }

    /// Recharge l'agent complet (cerveau + mémoire)
    pub fn load_agent<P: AsRef<std::path::Path>>(
        &mut self,
        brain_path: P,
        memory_path: P,
    ) -> Result<(), String> {
        self.load_brain(&brain_path)?;
        self.load_memory(&memory_path)?;
        Ok(())
    }
}
