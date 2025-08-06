// ----------- MEMORY PERSISTENCE ---------------
pub struct PersistentMemory {
    pub folder: String,
}

impl PersistentMemory {
    pub fn persist_patch(&self, patch: &str) {
        let id = chrono::Utc::now().timestamp();
        let path = format!("{}/patch_{}.rs", self.folder, id);
        fs::create_dir_all(&self.folder).ok();
        fs::write(&path, patch).unwrap();
        println!("Patch persisté : {}", path);
    }
    pub fn persist_feedback(&self, ctx: &str, feedback: &str) {
        let path = format!("{}/feedbacks.log", self.folder);
        let log = format!("[{}] CONTEXT: {}\nFEEDBACK: {}\n\n", chrono::Utc::now(), ctx, feedback);
        fs::write(&path, log).unwrap_or(());
    }
}
