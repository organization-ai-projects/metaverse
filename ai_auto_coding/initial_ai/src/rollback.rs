use chrono::Utc;
use std::fs;
use std::path::Path;

/// Crée un snapshot du dossier projet (copie récursive dans un dossier versionné)
pub fn snapshot_project(project_dir: &str, snapshot_dir: &str) -> std::io::Result<String> {
    let ts = Utc::now().format("%Y%m%d_%H%M%S");
    let snap_path = format!("{}/snapshot_{}", snapshot_dir, ts);
    fs::create_dir_all(&snap_path)?;
    // Recopie récursive (simple, sans hardlink)
    copy_dir_all(project_dir, &snap_path)?;
    Ok(snap_path)
}

/// Restaure un snapshot (remplace le dossier projet par le snapshot)
pub fn restore_snapshot(snapshot_path: &str, project_dir: &str) -> std::io::Result<()> {
    // Supprime le projet courant puis recopie le snapshot
    if Path::new(project_dir).exists() {
        fs::remove_dir_all(project_dir)?;
    }
    copy_dir_all(snapshot_path, project_dir)?;
    Ok(())
}

/// Copie récursive d'un dossier (utilitaire)
fn copy_dir_all(src: &str, dst: &str) -> std::io::Result<()> {
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let src_path = entry.path();
        let dst_path = Path::new(dst).join(entry.file_name());
        if file_type.is_dir() {
            fs::create_dir_all(&dst_path)?;
            copy_dir_all(&src_path.to_string_lossy(), &dst_path.to_string_lossy())?;
        } else {
            fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}
