use crate::environment::environment::Environment;
use crate::rust_analyzer;
use crate::{
    agent_ai::AgentAi,
    ai_action::AIAction,
    feedback,
    history::{HistoryEventType, HistoryLogger},
    project_context::build_ai_context,
    reward, rollback,
    symbolic::ai_project_ops,
};
use std::path::Path;

pub fn run_ia_pipeline(
    agent: &mut AgentAi,
    env_ai: &mut Environment,
    root_dir: &str,
    agent_dir: &str,
) {
    let history_path = format!("{}/history.jsonl", agent_dir);
    let history = HistoryLogger::new(&history_path);
    // 1. Clonage du projet de base pour obtenir le dossier cible
    let src_to_clone = "ai_auto_coding/initial_ai";
    let cloned_dir = match ai_project_ops::clone_project(src_to_clone, root_dir) {
        Ok(path) => {
            history.log_event(
                HistoryEventType::Info,
                "Clonage projet réussi",
                Some(serde_json::json!({"src": src_to_clone, "dst": &path})),
            );
            path
        }
        Err(e) => {
            let msg = format!("Erreur lors du clonage du projet : {}", e);
            history.log_event(HistoryEventType::Error, &msg, None);
            println!("{}", msg);
            return;
        }
    };
    // 2. Génération du contexte projet pour l'IA (liste fichiers + extraits code)
    let project_context = build_ai_context(&cloned_dir, 2048); // 2Ko max par fichier
                                                               // 3. Ajout du prompt utilisateur
    let user_prompt = "dernier acte IA";
    let full_input = format!("{}\n# User prompt:\n{}", project_context, user_prompt);
    // 4. Passage à l'agent (l'IA voit tout le contexte projet + prompt)
    let mut actions = agent.propose_actions(&full_input);
    history.log_event(
        HistoryEventType::Info,
        "Actions IA proposées",
        Some(serde_json::json!(&actions)),
    );
    // 5. Analyse mémoire et ajustement (filtrage, patterns, etc.)
    agent.analyze_memory_and_adjust(&mut actions);
    history.log_event(
        HistoryEventType::Info,
        "Analyse mémoire et ajustement actions",
        Some(serde_json::json!(&actions)),
    );
    // 6. Application des actions IA (sécurité sur le chemin)
    let snapshot_dir = format!("{}/snapshots", agent_dir);
    for action in actions {
        let path = match &action {
            AIAction::Append { path, .. } => path,
            AIAction::Overwrite { path, .. } => path,
            AIAction::InsertAt { path, .. } => path,
        };
        let abs_path = Path::new(path).canonicalize();
        let abs_cloned = Path::new(&cloned_dir).canonicalize();
        // Feedback humain ou semi-automatique (exemple)
        if let Some(fb) = feedback::get_human_feedback(&format!("{}:{:?}", path, action)) {
            history.log_event(
                HistoryEventType::Info,
                "Feedback humain reçu",
                Some(serde_json::json!({"feedback": &fb})),
            );
            println!(
                "[Feedback] {}: {} (score: {:?})",
                fb.user, fb.comment, fb.score
            );
        }
        match (abs_path, abs_cloned) {
            (Ok(abs_path), Ok(abs_cloned)) => {
                if abs_path.starts_with(&abs_cloned) {
                    // Snapshot avant action
                    let snap_path = match rollback::snapshot_project(&cloned_dir, &snapshot_dir) {
                        Ok(p) => p,
                        Err(e) => {
                            let msg = format!("[Rollback] Erreur snapshot: {}", e);
                            history.log_event(HistoryEventType::Error, &msg, None);
                            println!("{}", msg);
                            continue;
                        }
                    };
                    let res = match action {
                        AIAction::Append {
                            ref path,
                            ref content,
                        } => ai_project_ops::append_to_file(path, content),
                        AIAction::Overwrite {
                            ref path,
                            ref content,
                        } => ai_project_ops::overwrite_file(path, content),
                        AIAction::InsertAt {
                            ref path,
                            ref content,
                            line,
                        } => ai_project_ops::insert_in_file(path, content, line),
                    };
                    match res {
                        Ok(_) => {
                            println!("Action IA appliquée sur {}", path);
                            history.log_event(
                                HistoryEventType::ActionApplied,
                                "Action IA appliquée",
                                Some(serde_json::json!({"action": &action, "path": path})),
                            );
                        }
                        Err(e) => {
                            let msg = format!("Erreur IA sur action : {}", e);
                            history.log_event(
                                HistoryEventType::Error,
                                &msg,
                                Some(serde_json::json!({"action": &action})),
                            );
                            println!("{}", msg);
                        }
                    }
                    // Reward: évaluation automatique après chaque action IA
                    let reward = reward::evaluate_reward(&cloned_dir);
                    history.log_event(
                        HistoryEventType::RewardEvaluated,
                        "Reward évalué après action",
                        Some(serde_json::json!({"reward": &reward, "action": &action})),
                    );
                    println!(
                        "[Reward] Score: {:.2} | Tests: {}\n{}",
                        reward.score,
                        if reward.passed_tests { "OK" } else { "FAIL" },
                        reward.details
                    );
                    // Diagnostics rust-analyzer
                    rust_analyzer::check_rust_analyzer(&cloned_dir);
                    // Rollback si tests échouent
                    if !reward.passed_tests {
                        let msg = "[Rollback] Restauration du snapshot précédent (tests échoués)";
                        println!("{}", msg);
                        history.log_event(HistoryEventType::RollbackPerformed, msg, Some(serde_json::json!({"snapshot": &snap_path, "cloned_dir": &cloned_dir})));
                        if let Err(e) = rollback::restore_snapshot(&snap_path, &cloned_dir) {
                            let msg = format!("[Rollback] Erreur restauration snapshot: {}", e);
                            history.log_event(HistoryEventType::Error, &msg, None);
                            println!("{}", msg);
                        }
                    }
                } else {
                    let msg = format!(
                        "Action IA refusée : tentative de sortie du dossier autorisé -> {}",
                        path
                    );
                    history.log_event(
                        HistoryEventType::Error,
                        &msg,
                        Some(serde_json::json!({"action": &action})),
                    );
                    println!("{}", msg);
                }
            }
            _ => {
                let msg = format!("Action IA refusée : chemin invalide -> {}", path);
                history.log_event(
                    HistoryEventType::Error,
                    &msg,
                    Some(serde_json::json!({"action": &action})),
                );
                println!("{}", msg);
            }
        }
    }
    // 5. Affichage du résumé des patterns d'échec/refus
    let summary = agent.summarize_fail_patterns();
    println!("\nRésumé des patterns d'échec IA :\n{}", summary);
    history.log_event(
        HistoryEventType::Info,
        "Résumé des patterns d'échec IA",
        Some(serde_json::json!({"summary": summary})),
    );
    // 6. (Optionnel) : sauvegarde mémoire agent
    if let Err(e) = agent.save_memory("ai_auto_coding/ai/agent_memory.json") {
        let msg = format!("Erreur sauvegarde mémoire agent : {}", e);
        history.log_event(HistoryEventType::Error, &msg, None);
        println!("{}", msg);
    }
    // 7. (Optionnel) : print summary du cerveau
    let crate::brain::universal_brain::UniversalBrain::Mamba(ref mb) = agent.brain;
    mb.print_summary();
}
