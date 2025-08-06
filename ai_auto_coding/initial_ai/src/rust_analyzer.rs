// rust_analyzer.rs
// Outils pour lancer rust-analyzer en CLI sur un dossier donné

use std::process::Command;

/// Lance rust-analyzer sur le dossier donné et affiche les diagnostics
pub fn check_rust_analyzer(project_dir: &str) {
    println!("\n--- Diagnostics rust-analyzer sur {} ---", project_dir);
    // Chemin absolu du binaire à la racine du workspace
    let ra_path = "./rust-analyzer.exe";
    let output = Command::new(ra_path)
        .arg("diagnostics")
        .arg(project_dir)
        .output();
    match output {
        Ok(res) => {
            let out = String::from_utf8_lossy(&res.stdout);
            let err = String::from_utf8_lossy(&res.stderr);
            if !out.trim().is_empty() {
                println!("{}", out);
            }
            if !err.trim().is_empty() {
                println!("[stderr] {}", err);
            }
        }
        Err(e) => {
            println!("Impossible de lancer rust-analyzer : {}", e);
            println!(
                "Vérifiez que rust-analyzer est installé en CLI (cargo install rust-analyzer)"
            );
        }
    }
}
