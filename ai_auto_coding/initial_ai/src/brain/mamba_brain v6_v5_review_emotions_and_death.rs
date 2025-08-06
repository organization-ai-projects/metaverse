use crate::brain::brain_trait::Brain;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone)]
pub struct MambaBrain {
    pub state: Vec<f32>,
    pub teachers: Vec<f32>,              // professeurs multi-têtes (valeurs)
    pub teacher_idxs: Vec<usize>,        // indices des professeurs
    pub mentors: Vec<usize>,             // mentor attitré par neurone
    pub episodic_memory: Vec<Vec<f32>>,  // mémoire épisodique par neurone
    pub input_weights: Vec<Vec<f32>>,    // [hidden][input]
    pub state_weights: Vec<Vec<f32>>,    // [hidden][hidden]
    pub output_weights: Vec<Vec<f32>>,   // [output][hidden]
    pub mycelium_weights: Vec<Vec<f32>>, // [hidden][hidden] communication mycélienne
    pub uncertainty: Vec<f32>,           // incertitude par neurone
    pub activation_types: Vec<u8>, // type de fonction d'activation par neurone (0=fractal, 1=relu, 2=sigmoid)
    pub emotions: Vec<[f32; 3]>,   // [satisfaction, frustration, curiosité] par neurone
    // Compteurs pour la dynamique
    pub mutation_count: usize,
    pub clone_count: usize,
    pub suicide_count: usize,
}

impl MambaBrain {
    pub fn new(input_size: usize, hidden_size: usize, output_size: usize) -> Self {
        use rand::Rng;
        let mut rng = rand::thread_rng();
        Self {
            state: vec![0.0; hidden_size],
            teachers: vec![0.0; 3], // 3 professeurs multi-têtes
            teacher_idxs: vec![0, 1, 2],
            mentors: (0..hidden_size)
                .map(|_| rng.gen_range(0..hidden_size))
                .collect(),
            episodic_memory: vec![vec![]; hidden_size],
            input_weights: (0..hidden_size)
                .map(|_| (0..input_size).map(|_| rng.gen_range(-1.0..1.0)).collect())
                .collect(),
            state_weights: (0..hidden_size)
                .map(|_| (0..hidden_size).map(|_| rng.gen_range(-1.0..1.0)).collect())
                .collect(),
            output_weights: (0..output_size)
                .map(|_| (0..hidden_size).map(|_| rng.gen_range(-1.0..1.0)).collect())
                .collect(),
            mycelium_weights: (0..hidden_size)
                .map(|_| {
                    (0..hidden_size)
                        .map(|_| rng.gen_range(-0.05..0.05))
                        .collect()
                })
                .collect(), // valeurs très faibles pour diffusion
            uncertainty: vec![0.0; hidden_size],
            activation_types: (0..hidden_size).map(|_| 0).collect(), // tous fractal au départ
            emotions: vec![[0.5, 0.0, 0.5]; hidden_size], // satisfaction=0.5, frustration=0, curiosité=0.5
            mutation_count: 0,
            clone_count: 0,
            suicide_count: 0,
        }
    }

    /// Affiche un résumé synthétique de la dynamique neuronale et des émotions
    pub fn print_summary(&self) {
        let n = self.emotions.len() as f32;
        let mean_satisfaction: f32 = self.emotions.iter().map(|e| e[0]).sum::<f32>() / n;
        let mean_frustration: f32 = self.emotions.iter().map(|e| e[1]).sum::<f32>() / n;
        let mean_curiosite: f32 = self.emotions.iter().map(|e| e[2]).sum::<f32>() / n;
        println!("--- Résumé dynamique ---");
        println!(
            "Mutations: {} | Clonages: {} | Suicides: {}",
            self.mutation_count, self.clone_count, self.suicide_count
        );
        println!(
            "Émotions moyennes -> Satisfaction: {:.3} | Frustration: {:.3} | Curiosité: {:.3}",
            mean_satisfaction, mean_frustration, mean_curiosite
        );
    }
}

impl Brain for MambaBrain {
    fn forward(&mut self, input: &[f32]) -> Vec<f32> {
        let hidden_size = self.state.len();
        // input -> hidden
        let mut hidden = vec![0.0; hidden_size];
        for h in 0..hidden_size {
            // Somme classique
            hidden[h] = self.input_weights[h]
                .iter()
                .zip(input.iter())
                .map(|(w, i)| w * i)
                .sum::<f32>()
                + self.state_weights[h]
                    .iter()
                    .zip(self.state.iter())
                    .map(|(w, s)| w * s)
                    .sum::<f32>();
            // Communication mycélienne (diffusion latérale, sans auto-bouclage, atténuée)
            let mut mycelium_sum = 0.0;
            for k in 0..hidden_size {
                if k != h {
                    mycelium_sum += self.mycelium_weights[h][k] * self.state[k];
                }
            }
            hidden[h] += 0.1 * mycelium_sum / (hidden_size as f32 - 1.0); // atténuation + normalisation
                                                                          // Vote local : chaque neurone choisit son professeur (par défaut, mentor ou le plus fiable)
            let mentor_idx = self.mentors[h];
            let teacher_idx = if self.uncertainty[h] > 0.5 {
                // Si incertitude élevée, mutation spontanée
                if rand::random::<f32>() < 0.05 {
                    // Mutation des poids
                    for w in &mut self.input_weights[h] {
                        *w += rand::random::<f32>() * 0.2 - 0.1;
                    }
                }
                mentor_idx
            } else {
                // Sinon, vote pour le professeur le plus fiable
                let min_uncertainty = self
                    .uncertainty
                    .iter()
                    .cloned()
                    .fold(f32::INFINITY, f32::min);
                self.uncertainty
                    .iter()
                    .position(|&u| u == min_uncertainty)
                    .unwrap_or(0)
            };
            // Feedback professeur multi-têtes
            let teacher_val = self.teachers[teacher_idx % self.teachers.len()];
            hidden[h] += 0.1 * teacher_val;
            // Mémoire épisodique : stocke la meilleure activation
            if self.episodic_memory[h].len() < 5 {
                self.episodic_memory[h].push(hidden[h]);
            } else {
                let min_idx = self.episodic_memory[h]
                    .iter()
                    .enumerate()
                    .min_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(i, _)| i)
                    .unwrap();
                if hidden[h] > self.episodic_memory[h][min_idx] {
                    self.episodic_memory[h][min_idx] = hidden[h];
                }
            }
            // Feedback inversé : le professeur reçoit la moyenne des activations des neurones qui l'ont choisi
            hidden[h] = match self.activation_types[h] {
                0 => black_hole(fractal_activation(hidden[h])), // fractal
                1 => relu(hidden[h]),
                2 => sigmoid(hidden[h]),
                _ => black_hole(fractal_activation(hidden[h])),
            };
        }
        // Mise à jour des professeurs multi-têtes (moyenne des activations des neurones qui les ont choisis)
        // Correction Rust : on collecte d'abord les moyennes dans un vecteur temporaire
        let mut new_teachers = vec![0.0; self.teachers.len()];
        let mut counts = vec![0; self.teachers.len()];
        for h in 0..hidden_size {
            let mentor_idx = self.mentors[h];
            let teacher_idx = if self.uncertainty[h] > 0.5 {
                mentor_idx
            } else {
                let min_uncertainty = self
                    .uncertainty
                    .iter()
                    .cloned()
                    .fold(f32::INFINITY, f32::min);
                self.uncertainty
                    .iter()
                    .position(|&u| u == min_uncertainty)
                    .unwrap_or(0)
            };
            let idx = teacher_idx % self.teachers.len();
            new_teachers[idx] += hidden[h];
            counts[idx] += 1;
        }
        for i in 0..self.teachers.len() {
            if counts[i] > 0 {
                self.teachers[i] = new_teachers[i] / counts[i] as f32;
            }
        }
        // Fonction d'activation fractale
        fn fractal_activation(x: f32) -> f32 {
            (x.sin() * x).fract()
        }
        // Fonction trou noir (stabilisation)
        fn black_hole(x: f32) -> f32 {
            x / (1.0 + x.abs())
        }
        // Fonction ReLU
        fn relu(x: f32) -> f32 {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        // Fonction Sigmoid
        fn sigmoid(x: f32) -> f32 {
            1.0 / (1.0 + (-x).exp())
        }
        self.state = hidden.clone();
        // hidden -> output
        let mut output = vec![0.0; self.output_weights.len()];
        for o in 0..output.len() {
            output[o] = self.output_weights[o]
                .iter()
                .zip(hidden.iter())
                .map(|(w, h)| w * h)
                .sum::<f32>();
        }
        output
    }

    fn learn(&mut self, input: &[f32], target: &[f32], learning_rate: f32) {
        // Descente de gradient locale améliorée, sans rétropropagation classique
        let output = self.forward(input);
        let hidden_size = self.state.len();
        let input_size = input.len();
        // Calcul des erreurs de sortie
        let mut errors = vec![0.0; output.len()];
        for o in 0..output.len() {
            errors[o] = target[o] - output[o];
        }
        // Mise à jour des poids de sortie (comme avant)
        for o in 0..output.len() {
            let error = errors[o];
            for h in 0..hidden_size {
                self.output_weights[o][h] += learning_rate * error * self.state[h];
            }
        }
        // Mise à jour locale des poids d'entrée et d'état (Hebbian-like)
        for h in 0..hidden_size {
            // Calcul d'une erreur locale pour chaque neurone caché
            let mut local_error = 0.0;
            for o in 0..output.len() {
                local_error += errors[o] * self.output_weights[o][h];
            }
            // Mise à jour des poids d'entrée
            for i in 0..input_size {
                self.input_weights[h][i] += learning_rate * local_error * input[i];
            }
            // Mise à jour des poids d'état
            for hh in 0..hidden_size {
                self.state_weights[h][hh] += learning_rate * local_error * self.state[hh];
            }
            // Mise à jour de l'incertitude : plus l'erreur est grande, plus l'incertitude augmente
            self.uncertainty[h] = 0.9 * self.uncertainty[h] + 0.1 * local_error.abs();
            // Mise à jour des émotions
            let satisfaction = 1.0 - local_error.abs().min(1.0);
            let frustration = local_error.abs().min(1.0);
            let curiosite = if rand::random::<f32>() < 0.01 {
                1.0
            } else {
                0.5
            };
            self.emotions[h][0] = 0.8 * self.emotions[h][0] + 0.2 * satisfaction;
            self.emotions[h][1] = 0.8 * self.emotions[h][1] + 0.2 * frustration;
            self.emotions[h][2] = 0.8 * self.emotions[h][2] + 0.2 * curiosite;
            // Mutation guidée : seulement si frustration élevée sur plusieurs cycles
            if self.emotions[h][1] > 0.8 && self.emotions[h][1] > self.emotions[h][0] {
                for w in &mut self.input_weights[h] {
                    *w += rand::random::<f32>() * 0.2 - 0.1;
                }
                self.mutation_count += 1;
            }
            // Suicide/clonage moins fréquent : seulement si frustration > 0.95 et satisfaction < 0.1
            if self.emotions[h][1] > 0.95 && self.emotions[h][0] < 0.1 {
                let best_idx = (0..hidden_size)
                    .max_by(|&i, &j| {
                        let mi = self.episodic_memory[i]
                            .iter()
                            .cloned()
                            .fold(f32::MIN, f32::max);
                        let mj = self.episodic_memory[j]
                            .iter()
                            .cloned()
                            .fold(f32::MIN, f32::max);
                        mi.partial_cmp(&mj).unwrap()
                    })
                    .unwrap_or(h);
                self.input_weights[h] = self.input_weights[best_idx].clone();
                self.state_weights[h] = self.state_weights[best_idx].clone();
                self.activation_types[h] = self.activation_types[best_idx];
                self.episodic_memory[h] = self.episodic_memory[best_idx].clone();
                self.uncertainty[h] = self.uncertainty[best_idx];
                self.emotions[h] = self.emotions[best_idx];
                self.suicide_count += 1;
                self.clone_count += 1;
            }
            // Mutation spontanée si incertitude très élevée
            if self.uncertainty[h] > 0.95 && rand::random::<f32>() < 0.02 {
                for w in &mut self.input_weights[h] {
                    *w += rand::random::<f32>() * 0.2 - 0.1;
                }
                self.mutation_count += 1;
            }
            // Régulation : si stagnation (mémoire épisodique inchangée sur 5 cycles), on tente de changer la fonction d'activation
            if self.episodic_memory[h].len() == 5 {
                let mem = &self.episodic_memory[h];
                let stagnant = mem.iter().all(|&v| (v - mem[0]).abs() < 1e-4);
                if stagnant {
                    // On tente de changer la fonction d'activation (par vote majoritaire des mentors)
                    let mut votes = [0; 3];
                    for &m in &self.mentors {
                        let t = self.activation_types[m] as usize;
                        if t < 3 {
                            votes[t] += 1;
                        }
                    }
                    let new_type = votes
                        .iter()
                        .enumerate()
                        .max_by_key(|&(_, v)| v)
                        .map(|(i, _)| i as u8)
                        .unwrap_or(0);
                    if self.activation_types[h] != new_type {
                        self.activation_types[h] = new_type;
                        self.mutation_count += 1;
                    } else {
                        // Si toujours stagnant après changement, on clone le meilleur neurone (mémoire max)
                        let best_idx = (0..hidden_size)
                            .max_by(|&i, &j| {
                                let mi = self.episodic_memory[i]
                                    .iter()
                                    .cloned()
                                    .fold(f32::MIN, f32::max);
                                let mj = self.episodic_memory[j]
                                    .iter()
                                    .cloned()
                                    .fold(f32::MIN, f32::max);
                                mi.partial_cmp(&mj).unwrap()
                            })
                            .unwrap_or(h);
                        self.input_weights[h] = self.input_weights[best_idx].clone();
                        self.state_weights[h] = self.state_weights[best_idx].clone();
                        self.activation_types[h] = self.activation_types[best_idx];
                        self.episodic_memory[h] = self.episodic_memory[best_idx].clone();
                        self.uncertainty[h] = self.uncertainty[best_idx];
                        self.emotions[h] = self.emotions[best_idx];
                        self.clone_count += 1;
                    }
                }
            }
        }
    }

    fn clone_box(&self) -> Box<dyn Brain> {
        Box::new(self.clone())
    }

    fn reset(&mut self) {
        for s in &mut self.state {
            *s = 0.0;
        }
    }

    fn save_state(&self, path: &str) {
        let serialized = ron::ser::to_string(self).unwrap();
        std::fs::write(path, serialized).unwrap();
    }

    fn load_state(&mut self, path: &str) {
        let data = std::fs::read_to_string(path).unwrap();
        let loaded: MambaBrain = ron::de::from_str(&data).unwrap();
        *self = loaded;
    }

    fn get_state(&self) -> Vec<f32> {
        self.state.clone()
    }

    fn name(&self) -> &str {
        "MambaBrain"
    }

    fn summary(&self) -> String {
        format!(
            "MambaBrain: {} états, {} entrées, {} sorties",
            self.state.len(),
            if let Some(iw) = self.input_weights.get(0) {
                iw.len()
            } else {
                0
            },
            self.output_weights.len()
        )
    }

    fn encode_input(&self, text: &str, input_size: usize) -> Vec<f32> {
        use crate::symbolic::symbolic_engine::SymbolicEngine;
        SymbolicEngine.encode_symbolic(text, input_size)
    }

    fn decode_output(&self, output: &[f32]) -> String {
        use crate::symbolic::symbolic_engine::SymbolicEngine;
        SymbolicEngine.decode_symbolic(output)
    }

    fn symbolic_transform(&self, symbol: &str) -> String {
        use crate::symbolic::symbolic_engine::SymbolicEngine;
        SymbolicEngine.symbolic_transform(symbol)
    }
}
