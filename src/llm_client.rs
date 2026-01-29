use anyhow::{Result, Context};
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize)]
struct OllamaRequest {
    model: String,
    prompt: String,
    stream: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    system: Option<String>,
}

#[derive(Debug, Deserialize)]
struct OllamaResponse {
    #[serde(default)]
    response: String,
    #[allow(dead_code)]
    #[serde(default)]
    done: bool,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
pub struct SentimentAnalysis {
    pub sentiment: String,
    pub sentiment_score: f32,
    pub emotions: Vec<String>,
    pub brief_summary: String,
}

pub struct LLMClient {
    model: String,
    base_url: String,
}

impl LLMClient {
    pub fn new(model: &str) -> Self {
        Self {
            model: model.to_string(),
            base_url: "http://localhost:11434".to_string(),
        }
    }
    
    pub fn analyze_entry(&self, user_text: &str) -> Result<SentimentAnalysis> {
        let system_prompt = "You are an expert at analyzing emotional content. \
            Respond ONLY with valid JSON, no other text.";
        
        let prompt = format!(
            r#"Analyze this journal entry and respond with JSON:

Entry: "{}"

Return JSON in this exact format:
{{
  "sentiment": "positive or negative or neutral",
  "sentiment_score": 0.85,
  "emotions": ["primary_emotion", "secondary_emotion"],
  "brief_summary": "brief description of what they're writing about"
}}

Possible emotions: joy, sadness, anger, fear, surprise, disgust, stress, confusion, nostalgia, hope, guilt, pride

JSON:"#,
            user_text
        );
        
        let response_text = self.call_ollama(&prompt, Some(system_prompt))?;
        
        // Try to extract JSON from response (sometimes LLMs add extra text)
        let json_text = self.extract_json(&response_text)?;
        
        let analysis: SentimentAnalysis = serde_json::from_str(&json_text)
            .context("Failed to parse sentiment analysis JSON")?;
        
        Ok(analysis)
    }
    
    pub fn generate_response(&self, user_text: &str, analysis: &SentimentAnalysis) -> Result<String> {
        let system_prompt = "You are a compassionate and empathetic journaling companion. \
            When someone shares their thoughts and feelings, respond with deep understanding, \
            ask thoughtful questions, and help them reflect on their experiences. \
            Be warm, supportive, and genuine. Keep responses to 2-4 sentences.";
        
        let emotions_text = analysis.emotions.join(", ");
        
        let prompt = format!(
            r#"The user wrote this journal entry:
"{}"

Context:
- Their sentiment is: {} (confidence: {:.0}%)
- Their emotions include: {}
- Topic: {}

Respond with empathy and understanding. Show that you truly hear what they're sharing. 
Ask a thoughtful follow-up question that helps them reflect deeper."#,
            user_text,
            analysis.sentiment,
            analysis.sentiment_score * 100.0,
            emotions_text,
            analysis.brief_summary
        );
        
        self.call_ollama(&prompt, Some(system_prompt))
    }
    
    fn call_ollama(&self, prompt: &str, system: Option<&str>) -> Result<String> {
        let request = OllamaRequest {
            model: self.model.clone(),
            prompt: prompt.to_string(),
            stream: false,
            system: system.map(|s| s.to_string()),
        };
        
        let client = reqwest::blocking::Client::new();
        let response = client
            .post(format!("{}/api/generate", self.base_url))
            .json(&request)
            .send()
            .context("Failed to connect to Ollama. Is it running?")?;
        
        if !response.status().is_success() {
            anyhow::bail!("Ollama returned error: {}", response.status());
        }
        
        let ollama_response: OllamaResponse = response
            .json()
            .context("Failed to parse Ollama response")?;
        
        Ok(ollama_response.response)
    }
    
    fn extract_json(&self, text: &str) -> Result<String> {
        // Try to find JSON object in the response
        if let Some(start) = text.find('{') {
            if let Some(end) = text.rfind('}') {
                return Ok(text[start..=end].to_string());
            }
        }
        
        // If no JSON found, return the whole text and hope for the best
        Ok(text.to_string())
    }
    
    pub fn check_connection(&self) -> Result<bool> {
        let client = reqwest::blocking::Client::new();
        let response = client
            .get(format!("{}/api/tags", self.base_url))
            .send();
        
        Ok(response.is_ok())
    }
    
    pub fn list_models(&self) -> Result<Vec<String>> {
        let client = reqwest::blocking::Client::new();
        let response = client
            .get(format!("{}/api/tags", self.base_url))
            .send()
            .context("Failed to connect to Ollama")?;
        
        #[derive(Deserialize)]
        struct ModelList {
            models: Vec<Model>,
        }
        
        #[derive(Deserialize)]
        struct Model {
            name: String,
        }
        
        let model_list: ModelList = response
            .json()
            .context("Failed to parse model list")?;
        
        Ok(model_list.models.into_iter().map(|m| m.name).collect())
    }
}