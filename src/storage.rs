use anyhow::Result;
use chrono::{DateTime, Local};
use csv::{Reader, Writer};
use serde::{Deserialize, Serialize};
use std::fs::OpenOptions;
use std::path::Path;
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredEntry {
    pub id: String,
    pub timestamp: String,
    pub user_text: String,
    pub sentiment: String,
    pub sentiment_score: f32,
    pub emotions: String, // JSON string
    pub ai_response: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredEmbedding {
    pub entry_id: String,
    pub embedding: String, // JSON array as string
}

pub struct CsvStorage {
    entries_path: String,
    embeddings_path: String,
}

impl CsvStorage {
    pub fn new(base_path: &str) -> Result<Self> {
        // Create directory if doesn't exist
        std::fs::create_dir_all(base_path)?;
        
        let entries_path = format!("{}/entries.csv", base_path);
        let embeddings_path = format!("{}/embeddings.csv", base_path);
        
        // Create files with headers if they don't exist
        if !Path::new(&entries_path).exists() {
            let mut wtr = Writer::from_path(&entries_path)?;
            wtr.write_record(&[
                "id",
                "timestamp",
                "user_text",
                "sentiment",
                "sentiment_score",
                "emotions",
                "ai_response",
            ])?;
            wtr.flush()?;
        }
        
        if !Path::new(&embeddings_path).exists() {
            let mut wtr = Writer::from_path(&embeddings_path)?;
            wtr.write_record(&["entry_id", "embedding"])?;
            wtr.flush()?;
        }
        
        Ok(Self {
            entries_path,
            embeddings_path,
        })
    }
    
    pub fn save_entry(&self, entry: &StoredEntry) -> Result<()> {
        let file = OpenOptions::new()
            .write(true)
            .append(true)
            .open(&self.entries_path)?;
        
        let mut wtr = Writer::from_writer(file);
        wtr.serialize(entry)?;
        wtr.flush()?;
        
        Ok(())
    }
    
    pub fn save_embedding(&self, entry_id: &str, embedding: &[f32]) -> Result<()> {
        let embedding_json = serde_json::to_string(embedding)?;
        
        let stored = StoredEmbedding {
            entry_id: entry_id.to_string(),
            embedding: embedding_json,
        };
        
        let file = OpenOptions::new()
            .write(true)
            .append(true)
            .open(&self.embeddings_path)?;
        
        let mut wtr = Writer::from_writer(file);
        wtr.serialize(&stored)?;
        wtr.flush()?;
        
        Ok(())
    }
    
    pub fn load_all_entries(&self) -> Result<Vec<StoredEntry>> {
        let mut entries = Vec::new();
        
        if !Path::new(&self.entries_path).exists() {
            return Ok(entries);
        }
        
        let mut rdr = Reader::from_path(&self.entries_path)?;
        
        for result in rdr.deserialize::<StoredEntry>() {
            match result {
                Ok(entry) => entries.push(entry),
                Err(e) => {
                    eprintln!("Warning: Skipping invalid CSV entry: {}", e);
                    continue;
                }
            }
        }
        
        Ok(entries)
    }
    
    pub fn load_all_embeddings(&self) -> Result<Vec<(String, Vec<f32>)>> {
        let mut embeddings = Vec::new();
        
        if !Path::new(&self.embeddings_path).exists() {
            return Ok(embeddings);
        }
        
        let mut rdr = Reader::from_path(&self.embeddings_path)?;
        
        for result in rdr.deserialize::<StoredEmbedding>() {
            match result {
                Ok(stored) => {
                    match serde_json::from_str::<Vec<f32>>(&stored.embedding) {
                        Ok(embedding) => embeddings.push((stored.entry_id, embedding)),
                        Err(e) => {
                            eprintln!("Warning: Skipping invalid embedding for entry {}: {}", stored.entry_id, e);
                            continue;
                        }
                    }
                }
                Err(e) => {
                    eprintln!("Warning: Skipping invalid CSV embedding entry: {}", e);
                    continue;
                }
            }
        }
        
        Ok(embeddings)
    }
    
    pub fn load_recent_entries(&self, days: i64) -> Result<Vec<StoredEntry>> {
        let all_entries = self.load_all_entries()?;
        let cutoff = Local::now() - chrono::Duration::days(days);
        
        let recent: Vec<StoredEntry> = all_entries
            .into_iter()
            .filter(|entry| {
                if let Ok(timestamp) = DateTime::parse_from_rfc3339(&entry.timestamp) {
                    timestamp.with_timezone(&Local) > cutoff
                } else {
                    false
                }
            })
            .collect();
        
        Ok(recent)
    }
    
    pub fn generate_id() -> String {
        Uuid::new_v4().to_string()
    }
}