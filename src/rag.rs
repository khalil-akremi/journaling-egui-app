use crate::embedder::Embedder;
use crate::storage::{CsvStorage, StoredEntry};
use anyhow::Result;

#[derive(Debug, Clone)]
pub struct RetrievedContext {
    pub similar_entries: Vec<(StoredEntry, f32)>, // (entry, similarity_score)
    pub recent_entries: Vec<StoredEntry>,
    pub context_summary: String,
}

pub struct RAGRetriever {
    embedder: Embedder,
    storage: CsvStorage,
}

impl RAGRetriever {
    pub fn new(embedder: Embedder, storage: CsvStorage) -> Self {
        Self { embedder, storage }
    }
    
    pub fn retrieve_context(
        &mut self,
        current_text: &str,
        top_k: usize,
    ) -> Result<RetrievedContext> {
        // Generate embedding for current text
        let current_embedding = self.embedder.embed(current_text)?;
        
        // Load all entries and embeddings
        let all_entries = self.storage.load_all_entries()?;
        let all_embeddings = self.storage.load_all_embeddings()?;
        
        // Calculate similarities
        let mut similarities: Vec<(StoredEntry, f32)> = Vec::new();
        
        for (entry_id, embedding) in all_embeddings {
            // Find corresponding entry
            if let Some(entry) = all_entries.iter().find(|e| e.id == entry_id) {
                let similarity = self.embedder.cosine_similarity(&current_embedding, &embedding);
                similarities.push((entry.clone(), similarity));
            }
        }
        
        // Sort by similarity (highest first)
        similarities.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        
        // Take top K most similar
        let similar_entries: Vec<(StoredEntry, f32)> = similarities
            .into_iter()
            .take(top_k)
            .collect();
        
        // Get recent entries (last 3 days)
        let recent_entries = self.storage.load_recent_entries(3)?;
        
        // Build context summary
        let context_summary = self.build_context_summary(&similar_entries, &recent_entries);
        
        Ok(RetrievedContext {
            similar_entries,
            recent_entries,
            context_summary,
        })
    }
    
    fn build_context_summary(
        &self,
        similar: &[(StoredEntry, f32)],
        recent: &[StoredEntry],
    ) -> String {
        let mut summary = String::new();
        
        // Add similar past experiences
        if !similar.is_empty() {
            summary.push_str("Relevant past experiences:\n");
            for (i, (entry, score)) in similar.iter().enumerate().take(3) {
                let preview = if entry.user_text.len() > 100 {
                    format!("{}...", &entry.user_text[..100])
                } else {
                    entry.user_text.clone()
                };
                
                summary.push_str(&format!(
                    "{}. {} ({}% similar)\n   Sentiment: {}, Response: {}\n\n",
                    i + 1,
                    preview,
                    (score * 100.0) as i32,
                    entry.sentiment,
                    if entry.ai_response.len() > 80 {
                        format!("{}...", &entry.ai_response[..80])
                    } else {
                        entry.ai_response.clone()
                    }
                ));
            }
        }
        
        // Add recent context
        if !recent.is_empty() {
            summary.push_str("\nRecent entries (last 3 days):\n");
            for entry in recent.iter().take(3) {
                let preview = if entry.user_text.len() > 80 {
                    format!("{}...", &entry.user_text[..80])
                } else {
                    entry.user_text.clone()
                };
                
                summary.push_str(&format!(
                    "- {}: {} (Sentiment: {})\n",
                    entry.timestamp.split('T').next().unwrap_or(""),
                    preview,
                    entry.sentiment
                ));
            }
        }
        
        summary
    }
}