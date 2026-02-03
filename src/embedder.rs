use anyhow::Result;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Value;
use std::path::Path;

pub struct Embedder {
    session: Session,
    tokenizer: Tokenizer,
}

// Simple tokenizer for demo (in production, use proper tokenizer)
pub struct Tokenizer {
    vocab_size: usize,
}

impl Tokenizer {
    pub fn new() -> Self {
        Self { vocab_size: 30522 } // BERT vocab size
    }
    
    // Simplified tokenization (in production, use tokenizers crate)
    pub fn encode(&self, text: &str) -> Vec<i64> {
        // This is a placeholder - you'll need proper tokenization
        // For now, just convert to simple token IDs
        let mut tokens = vec![101]; // [CLS] token
        
        for word in text.split_whitespace().take(128) {
            // Simple hash-based tokenization (replace with real tokenizer)
            let token_id = (word.len() % 1000) as i64;
            tokens.push(token_id);
        }
        
        tokens.push(102); // [SEP] token
        
        // Pad to 128 tokens
        while tokens.len() < 128 {
            tokens.push(0); // PAD token
        }
        
        tokens.truncate(128);
        tokens
    }
}

impl Embedder {
    pub fn new<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        println!("Loading ONNX embedding model...");
        
        // Initialize ONNX Runtime
        let session = Session::builder()?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(4)?
            .commit_from_file(model_path)?;
        
        let tokenizer = Tokenizer::new();
        
        println!("Embedding model loaded successfully!");
        
        Ok(Self { session, tokenizer })
    }
    
    pub fn embed(&mut self, text: &str) -> Result<Vec<f32>> {
        // Tokenize input
        let tokens = self.tokenizer.encode(text);
        let attention_mask: Vec<i64> = tokens.iter()
            .map(|&t| if t != 0 { 1 } else { 0 })
            .collect();
        let token_type_ids = vec![0i64; tokens.len()];
        
        // Create input tensors
        let input_ids = Value::from_array(([1, tokens.len()], tokens))?;
        let attention_mask_tensor = Value::from_array(([1, attention_mask.len()], attention_mask))?;
        let token_type_ids_tensor = Value::from_array(([1, token_type_ids.len()], token_type_ids))?;
        
        // Run inference
        let inputs = ort::inputs![
            "input_ids" => input_ids,
            "attention_mask" => attention_mask_tensor,
            "token_type_ids" => token_type_ids_tensor
        ];
        let outputs = self.session.run(inputs)?;
        
        // Extract embeddings (last_hidden_state)
        let embeddings = outputs[0].try_extract_tensor::<f32>()?;
        let embedding_data: &[f32] = embeddings.1;
        
        // Mean pooling over sequence dimension
        let seq_len = 128;
        let hidden_size = 384; // MiniLM-L6-v2 hidden size
        
        let mut pooled = vec![0.0f32; hidden_size];
        
        for i in 0..seq_len {
            for j in 0..hidden_size {
                pooled[j] += embedding_data[i * hidden_size + j];
            }
        }
        
        // Average
        for val in &mut pooled {
            *val /= seq_len as f32;
        }
        
        // L2 normalization
        let norm: f32 = pooled.iter().map(|x| x * x).sum::<f32>().sqrt();
        if norm > 0.0 {
            for val in &mut pooled {
                *val /= norm;
            }
        }
        
        Ok(pooled)
    }
    
    pub fn cosine_similarity(&self, a: &[f32], b: &[f32]) -> f32 {
        if a.len() != b.len() || a.is_empty() {
            return 0.0;
        }
        
        let dot: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let norm_a: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let norm_b: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        
        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }
        
        dot / (norm_a * norm_b)
    }
}