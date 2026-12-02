//! Persistent Personal Profile & Preferences Memory for Mimir (saved to mimir_profile.json).

use serde::{Deserialize, Serialize};
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProfileMemory {
    #[serde(skip)]
    store_path: Option<PathBuf>,
    pub facts: Vec<String>,
}

impl ProfileMemory {
    pub fn load_or_default(path: Option<PathBuf>) -> Self {
        if let Some(ref p) = path {
            if let Ok(raw) = std::fs::read_to_string(p) {
                if let Ok(mut parsed) = serde_json::from_str::<ProfileMemory>(&raw) {
                    parsed.store_path = path;
                    return parsed;
                }
            }
        }
        Self {
            store_path: path,
            facts: Vec::new(),
        }
    }

    fn save(&self) {
        if let Some(ref p) = self.store_path {
            if let Ok(json) = serde_json::to_string_pretty(self) {
                let _ = std::fs::write(p, json);
            }
        }
    }

    pub fn remember(&mut self, fact: &str) -> String {
        let clean = fact.trim().to_string();
        if clean.is_empty() {
            return "Nothing provided to remember.".into();
        }
        let low = clean.to_ascii_lowercase();
        if !self.facts.iter().any(|f| f.to_ascii_lowercase() == low) {
            self.facts.push(clean.clone());
            self.save();
        }
        format!("Noted, brother — I'll remember: {}.", clean)
    }

    pub fn forget(&mut self, keyword: &str) -> String {
        let q = keyword.trim().to_ascii_lowercase();
        let before = self.facts.len();
        self.facts.retain(|f| !f.to_ascii_lowercase().contains(&q));
        if self.facts.len() < before {
            self.save();
            format!("Removed {} matching item(s) from my memory.", before - self.facts.len())
        } else {
            "I didn't find anything matching that in my saved memory.".into()
        }
    }

    pub fn facts_block(&self) -> String {
        if self.facts.is_empty() {
            String::new()
        } else {
            format!(
                "\nSaved Personal Facts About Gourav:\n{}",
                self.facts
                    .iter()
                    .map(|f| format!("- {}", f))
                    .collect::<Vec<_>>()
                    .join("\n")
            )
        }
    }
}
