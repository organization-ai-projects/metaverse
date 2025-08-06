use crate::{brain::brain_trait::Brain, dataset::TrainExample};

/// Teste le modèle sur un dataset de validation et affiche la loss moyenne et les prédictions
pub fn test_model<B: Brain>(
    brain: &mut B,
    dataset: &[TrainExample],
    encode: &dyn Fn(&TrainExample, usize, usize) -> (Vec<f32>, Vec<f32>),
    input_size: usize,
    output_size: usize,
) {
    let mut total_loss = 0.0;
    for (i, ex) in dataset.iter().enumerate() {
        let (input, target) = encode(ex, input_size, output_size);
        let output = brain.forward(&input);
        let loss = output
            .iter()
            .zip(target.iter())
            .map(|(o, t)| (o - t) * (o - t))
            .sum::<f32>()
            / output.len() as f32;
        total_loss += loss;
        println!(
            "Exemple {i}: intent='{}' | context='{}'",
            ex.intent, ex.context
        );
        println!("  Sortie attendue: {:?}", target);
        println!("  Sortie prédite : {:?}", output);
        // Affiche la sortie décodée (texte/code)
        let decoded: String = brain
            .decode_output(&output)
            .chars()
            .filter(|c| c.is_ascii_graphic() || c.is_ascii_whitespace())
            .collect();
        println!("  Sortie décodée :\n{}", decoded);
        println!("  Loss: {:.6}\n", loss);
    }
    println!(
        "Loss moyenne sur le dataset de test: {:.6}",
        total_loss / dataset.len() as f32
    );
}
