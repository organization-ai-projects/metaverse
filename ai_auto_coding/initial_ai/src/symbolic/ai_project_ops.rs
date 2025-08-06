//! Fonctions utilitaires pour permettre à l'IA de modifier/créer des fichiers, dossiers, modules, etc. dans le crate initial_ai.

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

/// Crée un nouveau fichier Rust avec le contenu donné
pub fn create_rust_file(path: &str, code: &str) -> io::Result<()> {
    fs::write(path, code)
}

/// Crée un nouveau dossier
pub fn create_folder(path: &str) -> io::Result<()> {
    fs::create_dir_all(path)
}

/// Ajoute une dépendance dans Cargo.toml
pub fn add_dependency_to_cargo_toml(cargo_path: &str, dep: &str, version: &str) -> io::Result<()> {
    let mut content = fs::read_to_string(cargo_path)?;
    let dep_line = format!("{} = \"{}\"\n", dep, version);
    if !content.contains(dep) {
        if let Some(idx) = content.find("[dependencies]") {
            let insert_pos = idx + "[dependencies]\n".len();
            content.insert_str(insert_pos, &dep_line);
            fs::write(cargo_path, content)?;
        }
    }
    Ok(())
}

/// Crée un crate Rust à partir d'un nom et d'un contenu (lib.rs)
pub fn create_crate_from_ai_output(
    crate_name: &str,
    ai_output: &str,
    root_dir: &str,
) -> io::Result<()> {
    let base = format!("{}/{}", root_dir, crate_name);
    let src_dir = format!("{}/src", base);
    create_folder(&src_dir)?;
    // Cargo.toml minimal
    let cargo_toml = format!("{}/Cargo.toml", base);
    let cargo_content = format!(
        r#"[package]\nname = \"{}\"\nversion = \"0.1.0\"\nedition = \"2021\"\n\n[dependencies]\n"#,
        crate_name
    );
    create_rust_file(&cargo_toml, &cargo_content)?;
    // src/lib.rs avec la sortie brute du brain
    let lib_rs = format!("{}/src/lib.rs", base);
    let lib_content = format!("// Sortie brute du brain IA\n\n{}\n", ai_output);
    create_rust_file(&lib_rs, &lib_content)?;
    Ok(())
}

/// Clone récursivement le projet courant dans un nouveau dossier (avec timestamp)
pub fn clone_project(src_dir: &str, root_dir: &str) -> std::io::Result<String> {
    use fs_extra::dir::{copy, CopyOptions};
    use std::fs;
    // Cherche le prochain numéro de version ai_v_{n}
    let mut version = 1;
    loop {
        let candidate = format!("{}/ai_v_{}", root_dir, version);
        if !fs::metadata(&candidate).is_ok() {
            break;
        }
        version += 1;
    }
    let dest_dir = format!("{}/ai_v_{}", root_dir, version);
    let mut options = CopyOptions::new();
    options.copy_inside = true;
    match copy(src_dir, &dest_dir, &options) {
        Ok(_) => Ok(dest_dir),
        Err(e) => Err(std::io::Error::new(
            std::io::ErrorKind::Other,
            e.to_string(),
        )),
    }
}
/// Ajoute du contenu à la fin d'un fichier (ou le crée si absent)
pub fn append_to_file(path: &str, content: &str) -> io::Result<()> {
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    file.write_all(content.as_bytes())
}

/// Remplace tout le contenu d'un fichier (ou le crée)
pub fn overwrite_file(path: &str, content: &str) -> io::Result<()> {
    fs::write(path, content)
}

/// Insère du contenu à une ligne précise (0 = début, n = après la n-ième ligne)
pub fn insert_in_file(path: &str, content: &str, line: usize) -> io::Result<()> {
    let mut lines = Vec::new();
    if Path::new(path).exists() {
        let file = fs::File::open(path)?;
        let reader = BufReader::new(file);
        for l in reader.lines() {
            lines.push(l?);
        }
    }
    let insert_idx = line.min(lines.len());
    lines.insert(insert_idx, content.to_string());
    let mut file = fs::File::create(path)?;
    for l in lines {
        writeln!(file, "{}", l)?;
    }
    Ok(())
}
