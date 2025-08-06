use std::io::Read;
use walkdir::WalkDir;

/// Construit un contexte structuré pour l'IA : liste des fichiers et extraits de code
pub fn build_ai_context(project_dir: &str, max_file_size: usize) -> String {
    let mut context = String::new();
    context.push_str("# Project file list and code context\n");
    for entry in WalkDir::new(project_dir).into_iter().filter_map(|e| e.ok()) {
        let path = entry.path();
        if path.is_file() {
            let rel_path = path.strip_prefix(project_dir).unwrap_or(path);
            context.push_str(&format!("\n## File: {}\n", rel_path.display()));
            // On lit un extrait ou tout le fichier si petit
            if let Ok(mut file) = std::fs::File::open(path) {
                let mut buf = String::new();
                if file.read_to_string(&mut buf).is_ok() {
                    if buf.len() > max_file_size {
                        context.push_str(&buf[..max_file_size]);
                        context.push_str("\n...\n");
                    } else {
                        context.push_str(&buf);
                    }
                }
            }
        }
    }
    context
}
