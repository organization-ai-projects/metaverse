use std::process::Command;

#[derive(serde::Serialize, Debug, Clone)]
pub struct RewardResult {
    pub score: f32,
    pub passed_tests: bool,
    pub details: String,
}

/// Évalue le projet en lançant les tests unitaires et retourne un score et un détail.
pub fn evaluate_reward(project_dir: &str) -> RewardResult {
    // Exécution des tests unitaires (exemple Rust : cargo test)
    let output = Command::new("cargo")
        .arg("test")
        .current_dir(project_dir)
        .output();
    match output {
        Ok(out) => {
            let passed = out.status.success();
            let details = String::from_utf8_lossy(&out.stdout).to_string();
            RewardResult {
                score: if passed { 1.0 } else { 0.0 },
                passed_tests: passed,
                details,
            }
        }
        Err(e) => RewardResult {
            score: 0.0,
            passed_tests: false,
            details: format!("Erreur lors de l'exécution des tests : {}", e),
        },
    }
}
