// diff_projets_ai.rs
// Compare la dernière version validée et la version de travail (ai_v_1)
// Affiche les différences de fichiers et de contenu

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};

/// Récupère la liste des fichiers (chemins relatifs) dans un dossier
fn list_files_recursively<P: AsRef<Path>>(dir: P) -> HashSet<PathBuf> {
    let mut files = HashSet::new();
    let dir = dir.as_ref();
    if dir.is_dir() {
        for entry in walkdir::WalkDir::new(dir) {
            if let Ok(entry) = entry {
                let path = entry.path();
                if path.is_file() {
                    if let Ok(rel) = path.strip_prefix(dir) {
                        files.insert(rel.to_path_buf());
                    }
                }
            }
        }
    }
    files
}

/// Compare deux dossiers et affiche les différences de fichiers et de contenu
pub fn diff_projets_ai(validated_dir: &str, new_dir: &str) {
    let files_validated = list_files_recursively(validated_dir);
    let files_new = list_files_recursively(new_dir);

    let only_in_validated: Vec<_> = files_validated.difference(&files_new).collect();
    let only_in_new: Vec<_> = files_new.difference(&files_validated).collect();
    let in_both: Vec<_> = files_validated.intersection(&files_new).collect();

    println!("Fichiers uniquement dans la version validée:");
    for f in &only_in_validated {
        println!("- {}", f.display());
    }
    println!("Fichiers uniquement dans la version de travail:");
    for f in &only_in_new {
        println!("- {}", f.display());
        let path_new = Path::new(new_dir).join(f);
        if let Ok(content) = fs::read_to_string(&path_new) {
            println!("  Contenu:\n{}", content);
        }
    }
    println!("Fichiers présents dans les deux versions mais avec contenu différent:");
    for f in &in_both {
        let path_validated = Path::new(validated_dir).join(f);
        let path_new = Path::new(new_dir).join(f);
        let content_validated = fs::read_to_string(&path_validated).unwrap_or_default();
        let content_new = fs::read_to_string(&path_new).unwrap_or_default();
        if content_validated != content_new {
            println!("- {}", f.display());
            println!("  Version validée:\n{}", content_validated);
            println!("  Version travail:\n{}", content_new);
        }
    }
    println!("\nPour vérifier la compilation sans ajouter le crate au workspace, vous pouvez utiliser rust-analyzer en mode standalone sur le dossier généré (ex: ai_v_1). Ouvrez simplement le dossier dans VS Code et vérifiez les diagnostics rust-analyzer.");
}

// Pour utiliser :
// diff_projets_ai("ai_auto_coding/ai_v_0", "ai_auto_coding/ai_v_1");
// (adapter le nom de la version validée selon metadata.ron)

// Dépendance : ajoutez walkdir = "2" dans Cargo.toml
