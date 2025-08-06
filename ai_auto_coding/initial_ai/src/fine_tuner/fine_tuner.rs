use crate::environment::environment::Environment;
use crate::{brain::brain_trait::Brain, dataset::TrainExample};

pub fn mse_loss(output: &[f32], target: &[f32]) -> f32 {
    output
        .iter()
        .zip(target.iter())
        .map(|(o, t)| (o - t) * (o - t))
        .sum::<f32>()
        / output.len() as f32
}

/// Fine-tune sur un batch de données (prétraining ou re-finetuning)
pub fn fine_tune_batch<B: Brain + Clone>(
    brain: &mut B,
    dataset: &[TrainExample],
    encode: &dyn Fn(&TrainExample, usize, usize) -> (Vec<f32>, Vec<f32>),
    epochs: usize,
    learning_rate: f32,
    input_size: usize,
    output_size: usize,
    env: &mut Environment,
) {
    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        for ex in dataset.iter() {
            let (input, target) = encode(ex, input_size, output_size);
            let output = brain.forward(&input);
            let loss = mse_loss(&output, &target);
            total_loss += loss;
            brain.learn(&input, &target, learning_rate, env);
        }
        println!(
            "Epoch {epoch} | Loss moyenne = {:.6}",
            total_loss / dataset.len() as f32
        );
    }
    let mut best_loss = f32::INFINITY;
    let mut best_brain = brain.clone();
    let mut epochs_no_improve = 0;
    let patience = 10; // nombre d'epochs sans amélioration avant arrêt
    for epoch in 0..epochs {
        let mut total_loss = 0.0;
        let mut min_loss = f32::INFINITY;
        let mut max_loss = f32::NEG_INFINITY;
        for ex in dataset.iter() {
            let (input, target) = encode(ex, input_size, output_size);
            let output = brain.forward(&input);
            let loss = mse_loss(&output, &target);
            total_loss += loss;
            if loss < min_loss {
                min_loss = loss;
            }
            if loss > max_loss {
                max_loss = loss;
            }
            brain.learn(&input, &target, learning_rate, env);
        }
        let avg_loss = total_loss / dataset.len() as f32;
        println!(
            "Epoch {epoch} | Loss moyenne = {:.6} | min = {:.6} | max = {:.6}",
            avg_loss, min_loss, max_loss
        );
        if avg_loss < best_loss {
            best_loss = avg_loss;
            best_brain = brain.clone();
            epochs_no_improve = 0;
        } else {
            epochs_no_improve += 1;
        }
        if epochs_no_improve >= patience {
            println!("Early stopping: la loss n'a pas diminué depuis {patience} epochs. Meilleur modèle conservé.");
            *brain = best_brain;
            break;
        }
        if avg_loss < 1e-6 {
            println!("Avertissement: la loss est très faible, risque de sur-apprentissage.");
        }
        if avg_loss > 1e2 {
            println!("Avertissement: la loss est très élevée, risque de sous-apprentissage.");
        }
    }
}

/// Fine-tune “en temps réel” : un seul exemple (peut être appelé à chaque feedback)
pub fn fine_tune_online<B: Brain>(
    brain: &mut B,
    example: &TrainExample,
    encode: &dyn Fn(&TrainExample, usize, usize) -> (Vec<f32>, Vec<f32>),
    learning_rate: f32,
    input_size: usize,
    output_size: usize,
    env: &mut Environment,
) -> f32 {
    let (input, target) = encode(example, input_size, output_size);
    let output = brain.forward(&input);
    let loss = mse_loss(&output, &target);
    brain.learn(&input, &target, learning_rate, env);
    loss
}
