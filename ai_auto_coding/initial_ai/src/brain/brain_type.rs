pub enum BrainType {
    MiniMamba(MiniMamba),
    // Tu pourras rajouter MLP, Transformer, etc.
}
impl NeuralBrain for BrainType {
    fn propose_patch(&mut self, intent: &str, code_context: &str) -> String {
        match self {
            BrainType::MiniMamba(m) => m.propose_patch(intent, code_context),
            // autres archis ici
        }
    }
    fn learn(&mut self, context: &str, feedback: &str) {
        match self {
            BrainType::MiniMamba(m) => m.learn(context, feedback),
            // autres archis ici
        }
    }
}
