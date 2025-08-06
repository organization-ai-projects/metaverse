use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Environment {
    pub food: f32,        // quantité de nourriture disponible
    pub water: f32,       // quantité d'eau disponible
    pub social: f32,      // opportunités sociales
    pub exploration: f32, // opportunités d'exploration
}

impl Environment {
    pub fn new(food: f32, water: f32, social: f32, exploration: f32) -> Self {
        Self {
            food,
            water,
            social,
            exploration,
        }
    }

    pub fn reset(&mut self) {
        self.food = 0.5;
        self.water = 0.5;
        self.social = 0.5;
        self.exploration = 0.5;
    }
}
