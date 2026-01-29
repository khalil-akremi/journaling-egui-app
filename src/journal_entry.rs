use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize, Serializer, Deserializer};
use crate::llm_client::SentimentAnalysis;

fn serialize_datetime<S>(dt: &DateTime<Local>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    serializer.serialize_str(&dt.to_rfc3339())
}

fn deserialize_datetime<'de, D>(deserializer: D) -> Result<DateTime<Local>, D::Error>
where
    D: Deserializer<'de>,
{
    let s = String::deserialize(deserializer)?;
    DateTime::parse_from_rfc3339(&s)
        .map(|dt| dt.with_timezone(&Local))
        .map_err(serde::de::Error::custom)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JournalEntry {
    #[serde(serialize_with = "serialize_datetime", deserialize_with = "deserialize_datetime")]
    pub timestamp: DateTime<Local>,
    pub user_text: String,
    pub analysis: Option<SentimentAnalysis>,
    pub ai_response: Option<String>,
}

impl JournalEntry {
    pub fn new(text: String) -> Self {
        Self {
            timestamp: Local::now(),
            user_text: text,
            analysis: None,
            ai_response: None,
        }
    }
}