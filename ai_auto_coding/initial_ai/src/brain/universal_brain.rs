use crate::brain::brain_trait::Brain;
use crate::brain::mamba_brain::MambaBrain;

use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub enum UniversalBrain {
    Mamba(MambaBrain),
    // MLP(MLPBrain), // à venir
    // Transformer(TransformerBrain), // à venir
}

impl Brain for UniversalBrain {
    fn forward(&mut self, input: &[f32]) -> Vec<f32> {
        match self {
            UniversalBrain::Mamba(m) => m.forward(input),
            // UniversalBrain::MLP(mlp) => mlp.forward(input),
            // UniversalBrain::Transformer(t) => t.forward(input),
        }
    }
    fn learn(
        &mut self,
        input: &[f32],
        target: &[f32],
        learning_rate: f32,
        env: &mut crate::environment::environment::Environment,
    ) {
        match self {
            UniversalBrain::Mamba(m) => m.learn(input, target, learning_rate, env),
            // UniversalBrain::MLP(mlp) => mlp.learn(input, target, learning_rate, env),
            // UniversalBrain::Transformer(t) => t.learn(input, target, learning_rate, env),
        }
    }
    fn clone_box(&self) -> Box<dyn Brain> {
        match self {
            UniversalBrain::Mamba(m) => Box::new(UniversalBrain::Mamba(m.clone())),
            // UniversalBrain::MLP(mlp) => Box::new(UniversalBrain::MLP(mlp.clone())),
            // UniversalBrain::Transformer(t) => Box::new(UniversalBrain::Transformer(t.clone())),
        }
    }
    fn reset(&mut self) {
        match self {
            UniversalBrain::Mamba(m) => m.reset(),
            // UniversalBrain::MLP(mlp) => mlp.reset(),
            // UniversalBrain::Transformer(t) => t.reset(),
        }
    }
    fn save_state(&self, path: &str) {
        match self {
            UniversalBrain::Mamba(m) => m.save_state(path),
            // UniversalBrain::MLP(mlp) => mlp.save_state(path),
            // UniversalBrain::Transformer(t) => t.save_state(path),
        }
    }
    fn load_state(&mut self, path: &str) {
        match self {
            UniversalBrain::Mamba(m) => m.load_state(path),
            // UniversalBrain::MLP(mlp) => mlp.load_state(path),
            // UniversalBrain::Transformer(t) => t.load_state(path),
        }
    }
    fn get_state(&self) -> Vec<f32> {
        match self {
            UniversalBrain::Mamba(m) => m.get_state(),
            // UniversalBrain::MLP(mlp) => mlp.get_state(),
            // UniversalBrain::Transformer(t) => t.get_state(),
        }
    }
    fn name(&self) -> &str {
        match self {
            UniversalBrain::Mamba(m) => m.name(),
            // UniversalBrain::MLP(mlp) => mlp.name(),
            // UniversalBrain::Transformer(t) => t.name(),
        }
    }
    fn summary(&self) -> String {
        match self {
            UniversalBrain::Mamba(m) => m.summary(),
            // UniversalBrain::MLP(mlp) => mlp.summary(),
            // UniversalBrain::Transformer(t) => t.summary(),
        }
    }
    fn encode_input(&self, text: &str, input_size: usize) -> Vec<f32> {
        match self {
            UniversalBrain::Mamba(m) => m.encode_input(text, input_size),
            // UniversalBrain::MLP(mlp) => mlp.encode_input(text, input_size),
            // UniversalBrain::Transformer(t) => t.encode_input(text, input_size),
        }
    }
    fn decode_output(&self, output: &[f32]) -> String {
        match self {
            UniversalBrain::Mamba(m) => m.decode_output(output),
            // UniversalBrain::MLP(mlp) => mlp.decode_output(output),
            // UniversalBrain::Transformer(t) => t.decode_output(output),
        }
    }
    fn symbolic_transform(&self, symbol: &str) -> String {
        match self {
            UniversalBrain::Mamba(m) => m.symbolic_transform(symbol),
            // UniversalBrain::MLP(mlp) => mlp.symbolic_transform(symbol),
            // UniversalBrain::Transformer(t) => t.symbolic_transform(symbol),
        }
    }
}
