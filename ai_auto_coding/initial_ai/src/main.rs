use chrono::Utc;
// use initial_ai::project_context::build_ai_context;
use std::env;
use std::{fs, path::Path};

use initial_ai::{
    agent_ai::AgentAi,
    brain::{mamba_brain::MambaBrain, universal_brain::UniversalBrain},
    environment::environment::Environment,
};

const ROOT_DIR: &str = "ai_auto_coding/";
const AGENT_DIR: &str = "ai_auto_coding/ai/agents/";

fn main() {
    let args: Vec<String> = env::args().collect();
    let force_finetune =
        args.iter().any(|a| a == "--finetune") || env::var("AGENT_FORCE_FINETUNE").is_ok();
    let brain_path = format!("{}agent_brain.json", AGENT_DIR);
    let memory_path = format!("{}agent_memory.json", AGENT_DIR);
    let mut agent: AgentAi;
    let mut env_ai = Environment::new(0.5, 0.5, 0.5, 0.5);
    // Création du dossier agents si besoin
    let _ = fs::create_dir_all(AGENT_DIR);
    if force_finetune {
        println!("[Agent] Fine-tuning forcé (CLI/env). Nouveau cerveau versionné.");
        let (ag, report) = finetune::finetune_agent(&mut env_ai, ROOT_DIR);
        agent = ag;
        println!(
            "[FineTune] Datasets utilisés : coding={} | nlp={} | ast={}",
            report.coding_count, report.nlp_count, report.ast_count
        );
        let ts = Utc::now().format("%Y%m%d_%H%M%S");
        let brain_vpath = format!("{}agent_brain_{}.json", AGENT_DIR, ts);
        let memory_vpath = format!("{}agent_memory_{}.json", AGENT_DIR, ts);
        if let Err(e) = agent.save_agent(&brain_vpath, &memory_vpath) {
            println!("Erreur sauvegarde agent versionné : {}", e);
        }
        if !Path::new(&brain_path).exists() {
            let _ = agent.save_agent(&brain_path, &memory_path);
        }
    } else if Path::new(&brain_path).exists() && Path::new(&memory_path).exists() {
        println!("[Agent] Chargement agent existant (cerveau + mémoire).");
        let mamba = MambaBrain::new(4, 8, 2);
        let uni_brain = UniversalBrain::Mamba(mamba.clone());
        agent = AgentAi::new(uni_brain.clone());
        if let Err(e) = agent.load_agent(&brain_path, &memory_path) {
            println!("Erreur chargement agent : {}", e);
        }
    } else {
        println!("[Agent] Fine-tuning initial (pas d'agent sauvegardé).");
        let (ag, report) = finetune::finetune_agent(&mut env_ai, ROOT_DIR);
        agent = ag;
        println!(
            "[FineTune] Datasets utilisés : coding={} | nlp={} | ast={}",
            report.coding_count, report.nlp_count, report.ast_count
        );
        let _ = agent.save_agent(&brain_path, &memory_path);
    }

    // --- PIPELINE IA MODULARISÉ ---
    orchestrator::run_ia_pipeline(&mut agent, &mut env_ai, ROOT_DIR, AGENT_DIR);
}
