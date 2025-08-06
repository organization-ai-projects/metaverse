// ---------- AGENT HYBRIDE -------------
pub struct HybridCodeIA {
    pub brain: MiniMamba,
    pub symbolic: SymbolicEngine,
    pub memory: PersistentMemory,
}

impl HybridCodeIA {
    pub fn tick(&mut self, intent: &str, code_context: &str) -> String {
        let raw_patch = self.brain.propose_patch(intent, code_context);
        let improved_patch = self.symbolic.analyze_and_improve(&raw_patch);
        self.memory.persist_patch(&improved_patch);
        improved_patch
    }
    pub fn feedback(&mut self, context: &str, feedback: &str) {
        self.brain.learn(context, feedback);
        self.memory.persist_feedback(context, feedback);
    }
}