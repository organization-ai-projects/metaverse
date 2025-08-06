/// Structure représentant un exemple d'entraînement pour l'IA
#[derive(Debug, Clone, serde::Deserialize)]
pub struct TrainExample {
    pub intent: String,
    pub context: String,
    pub patch: String,
}

/// Encode un exemple d'entraînement en vecteurs d'entrée et de sortie
pub fn encode_example(
    ex: &TrainExample,
    input_size: usize,
    output_size: usize,
) -> (Vec<f32>, Vec<f32>) {
    let mut input = vec![0.0; input_size];
    for (i, c) in ex.intent.chars().chain(ex.context.chars()).enumerate() {
        input[i % input_size] += (c as u8) as f32 / 255.0;
    }
    let mut target = vec![0.0; output_size];
    for (i, c) in ex.patch.chars().enumerate() {
        target[i % output_size] += (c as u8) as f32 / 255.0;
    }
    (input, target)
}
