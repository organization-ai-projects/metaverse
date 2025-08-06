use ron::de::from_str;
use std::fs;

/// Charge un dataset générique depuis un fichier RON
pub fn load_dataset<T: serde::de::DeserializeOwned>(path: &str) -> Vec<T> {
    let data = fs::read_to_string(path).expect("Impossible de lire le fichier dataset");
    match from_str::<Vec<T>>(&data) {
        Ok(ds) => ds,
        Err(e) => {
            println!("Erreur de parsing RON dans le fichier {}: {}", path, e);
            Vec::new()
        }
    }
}
