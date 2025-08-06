pub trait Brain: Send + Sync {
    fn forward(&mut self, input: &[f32]) -> Vec<f32>;
    fn learn(
        &mut self,
        input: &[f32],
        target: &[f32],
        learning_rate: f32,
        env: &mut crate::environment::environment::Environment,
    );
    fn clone_box(&self) -> Box<dyn Brain>;
    /// Réinitialise l'état interne du cerveau
    fn reset(&mut self);
    /// Sauvegarde l'état du cerveau sur disque
    fn save_state(&self, path: &str);
    /// Charge un état sauvegardé depuis le disque
    fn load_state(&mut self, path: &str);
    /// Retourne l'état interne sous forme de vecteur
    fn get_state(&self) -> Vec<f32>;
    /// Retourne le nom ou la version du cerveau
    fn name(&self) -> &str;
    /// Retourne un résumé ou une description du cerveau
    fn summary(&self) -> String;
    /// Encode une entrée symbolique (texte/code) en vecteur pour le modèle
    fn encode_input(&self, text: &str, input_size: usize) -> Vec<f32>;
    /// Décode la sortie du modèle en texte/code (symbolique)
    fn decode_output(&self, output: &[f32]) -> String;
    /// Manipule une représentation symbolique (pour surcouche IA avancée)
    fn symbolic_transform(&self, symbol: &str) -> String;
}
