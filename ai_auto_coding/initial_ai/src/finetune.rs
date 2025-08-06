use crate::{
    agent_ai::AgentAi,
    brain::{mamba_brain::MambaBrain, universal_brain::UniversalBrain},
    dataset::{ast_example::AstNode, load_dataset, train_exemple::encode_example, TrainExample},
    environment::environment::Environment,
    fine_tuner::{fine_tune_batch, fine_tune_online},
};
use std::fs;

pub struct FineTuneReport {
    pub coding_count: usize,
    pub nlp_count: usize,
    pub ast_count: usize,
}

pub fn finetune_agent(env: &mut Environment, root_dir: &str) -> (AgentAi, FineTuneReport) {
    let mamba = MambaBrain::new(4, 8, 2);
    let mut uni_brain = UniversalBrain::Mamba(mamba.clone());
    // Coding
    let coding_dir = format!("{}datasets/coding/", root_dir);
    let mut coding_datasets = Vec::new();
    if let Ok(entries) = fs::read_dir(&coding_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(ext) = path.extension() {
                if ext == "ron" {
                    if let Some(path_str) = path.to_str() {
                        let dataset = load_dataset::<TrainExample>(path_str);
                        coding_datasets.push((
                            path.file_name().unwrap().to_string_lossy().to_string(),
                            dataset,
                        ));
                    }
                }
            }
        }
    }
    for (name, dataset) in &coding_datasets {
        println!("\n--- Traitement du dataset coding : {} ---", name);
        if dataset.is_empty() {
            println!("Dataset vide, ignoré.");
            continue;
        }
        let UniversalBrain::Mamba(ref mut mb) = uni_brain;
        for ex in dataset {
            let (input, target) = encode_example(ex, 4, 2);
            mb.learn(&input, &target, 0.01, env);
        }
    }
    // NLP
    let nlp_dir = format!("{}datasets/nlp/", root_dir);
    let mut nlp_datasets = Vec::new();
    if let Ok(entries) = fs::read_dir(&nlp_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(ext) = path.extension() {
                if ext == "ron" {
                    if let Some(path_str) = path.to_str() {
                        let dataset = load_dataset::<TrainExample>(path_str);
                        nlp_datasets.push((
                            path.file_name().unwrap().to_string_lossy().to_string(),
                            dataset,
                        ));
                    }
                }
            }
        }
    }
    for (name, dataset) in &nlp_datasets {
        println!("\n--- Traitement du dataset NLP : {} ---", name);
        if dataset.is_empty() {
            println!("Dataset vide, ignoré.");
            continue;
        }
        fine_tune_batch(
            &mut uni_brain,
            dataset,
            &encode_example,
            50,
            0.01,
            4,
            2,
            env,
        );
        let feedback = TrainExample {
            intent: "traduction".to_string(),
            context: "bonjour".to_string(),
            patch: "hello".to_string(),
        };
        let loss = fine_tune_online(&mut uni_brain, &feedback, &encode_example, 0.01, 4, 2, env);
        println!("Loss après feedback online : {:.6}", loss);
    }
    // AST
    let ast_dir = format!("{}datasets/ast/", root_dir);
    let mut ast_datasets = Vec::new();
    if let Ok(entries) = fs::read_dir(&ast_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(ext) = path.extension() {
                if ext == "ron" {
                    if let Some(path_str) = path.to_str() {
                        let dataset = load_dataset::<AstNode>(path_str);
                        ast_datasets.push((
                            path.file_name().unwrap().to_string_lossy().to_string(),
                            dataset,
                        ));
                    }
                }
            }
        }
    }
    for (name, dataset) in &ast_datasets {
        println!("\n--- Traitement du dataset AST : {} ---", name);
        if dataset.is_empty() {
            println!("Dataset AST vide, ignoré.");
            continue;
        }
        // Fine-tuning AST : on encode chaque AstNode comme un exemple (dummy)
        let UniversalBrain::Mamba(ref mut mb) = uni_brain;
        for node in dataset {
            // TODO: Remplacer par un vrai encodeur AST -> vecteur (ici dummy)
            let input = vec![
                node.node_type.len() as f32,
                node.children.len() as f32,
                0.0,
                0.0,
            ];
            let target = vec![1.0, 0.0];
            mb.learn(&input, &target, 0.01, env);
        }
        println!("  {} noeuds AST fine-tunés", dataset.len());
    }
    (
        AgentAi::new(uni_brain),
        FineTuneReport {
            coding_count: coding_datasets.len(),
            nlp_count: nlp_datasets.len(),
            ast_count: ast_datasets.len(),
        },
    )
}
