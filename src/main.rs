use eframe::egui;

mod embedder;
mod llm_client;
mod journal_entry;
mod storage;
mod rag;

use embedder::Embedder;
use llm_client::LLMClient;
use storage::{CsvStorage, StoredEntry};
use rag::{RAGRetriever, RetrievedContext};
use chrono::Local;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([1000.0, 800.0])
            .with_min_inner_size([800.0, 600.0]),
        ..Default::default()
    };
    
    eframe::run_native(
        "AI Journaling Companion (with RAG)",
        native_options,
        Box::new(|cc| Box::new(JournalApp::new(cc))),
    )
}

struct JournalApp {
    // User input
    user_text: String,
    
    // Components
    llm_client: Option<LLMClient>,
    embedder: Option<Embedder>,
    storage: Option<CsvStorage>,
    rag_retriever: Option<RAGRetriever>,
    
    // Current session
    current_entry: Option<StoredEntry>,
    retrieved_context: Option<RetrievedContext>,
    
    // State
    models_loading: bool,
    models_loaded: bool,
    analyzing: bool,
    
    // Settings
    selected_model: String,
    data_path: String,
    model_path: String,
    
    // Messages
    status_message: Option<String>,
    error_message: Option<String>,
}

impl JournalApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            user_text: String::new(),
            llm_client: None,
            embedder: None,
            storage: None,
            rag_retriever: None,
            current_entry: None,
            retrieved_context: None,
            models_loading: false,
            models_loaded: false,
            analyzing: false,
            selected_model: "llama3.2:3b".to_string(),
            data_path: "./journal_data".to_string(),
            model_path: "./models/all-minilm-l6-v2.onnx".to_string(),
            status_message: None,
            error_message: None,
        }
    }
    
    fn load_models(&mut self) {
        self.models_loading = true;
        self.error_message = None;
        
        // Load embedder
        match Embedder::new(&self.model_path) {
            Ok(embedder) => {
                // Load storage
                match CsvStorage::new(&self.data_path) {
                    Ok(storage) => {
                        // Create RAG retriever
                        let rag_retriever = RAGRetriever::new(
                            Embedder::new(&self.model_path).unwrap(),
                            CsvStorage::new(&self.data_path).unwrap(),
                        );
                        
                        // Initialize LLM
                        let llm = LLMClient::new(&self.selected_model);
                        
                        match llm.check_connection() {
                            Ok(true) => {
                                self.embedder = Some(embedder);
                                self.storage = Some(storage);
                                self.rag_retriever = Some(rag_retriever);
                                self.llm_client = Some(llm);
                                self.models_loaded = true;
                                self.status_message = Some("✅ All systems loaded! RAG enabled.".to_string());
                            }
                            _ => {
                                self.error_message = Some("❌ Ollama not running. Start: ollama serve".to_string());
                            }
                        }
                    }
                    Err(e) => {
                        self.error_message = Some(format!("Failed to initialize storage: {}", e));
                    }
                }
            }
            Err(e) => {
                self.error_message = Some(format!("Failed to load embedder: {}\nMake sure ONNX model is at: {}", e, self.model_path));
            }
        }
        
        self.models_loading = false;
    }
    
    fn analyze_with_rag(&mut self) {
        if self.user_text.trim().is_empty() {
            self.error_message = Some("Please write something first!".to_string());
            return;
        }
        
        if let (Some(llm), Some(rag), Some(storage), Some(embedder)) = 
            (&self.llm_client, &mut self.rag_retriever, &self.storage, &mut self.embedder) {
            
            self.analyzing = true;
            self.error_message = None;
            
            // Step 1: Retrieve context using RAG
            self.status_message = Some("🔍 Searching your journal history...".to_string());
            
            match rag.retrieve_context(&self.user_text, 5) {
                Ok(context) => {
                    self.retrieved_context = Some(context.clone());
                    
                    // Step 2: Analyze with LLM
                    self.status_message = Some("🧠 Analyzing with context awareness...".to_string());
                    
                    match llm.analyze_entry(&self.user_text) {
                        Ok(analysis) => {
                            // Step 3: Generate response with full context
                            self.status_message = Some("💬 Generating personalized response...".to_string());
                            
                            // Build rich context for LLM
                            let full_context = format!(
                                "{}\n\nCurrent entry:\n{}",
                                context.context_summary,
                                self.user_text
                            );
                            
                            match llm.generate_response(&full_context, &analysis) {
                                Ok(response) => {
                                    // Step 4: Save everything
                                    let entry_id = CsvStorage::generate_id();
                                    
                                    let entry = StoredEntry {
                                        id: entry_id.clone(),
                                        timestamp: Local::now().to_rfc3339(),
                                        user_text: self.user_text.clone(),
                                        sentiment: analysis.sentiment.clone(),
                                        sentiment_score: analysis.sentiment_score,
                                        emotions: serde_json::to_string(&analysis.emotions).unwrap_or_default(),
                                        ai_response: response,
                                    };
                                    
                                    // Save entry
                                    if let Err(e) = storage.save_entry(&entry) {
                                        self.error_message = Some(format!("Failed to save entry: {}", e));
                                    }
                                    
                                    // Generate and save embedding
                                    if let Ok(embedding) = embedder.embed(&self.user_text) {
                                        if let Err(e) = storage.save_embedding(&entry_id, &embedding) {
                                            self.error_message = Some(format!("Failed to save embedding: {}", e));
                                        }
                                    }
                                    
                                    self.current_entry = Some(entry);
                                    self.status_message = Some("✅ Analysis complete with full context!".to_string());
                                }
                                Err(e) => {
                                    self.error_message = Some(format!("Failed to generate response: {}", e));
                                }
                            }
                        }
                        Err(e) => {
                            self.error_message = Some(format!("Analysis failed: {}", e));
                        }
                    }
                }
                Err(e) => {
                    self.error_message = Some(format!("RAG retrieval failed: {}", e));
                }
            }
            
            self.analyzing = false;
        }
    }
    
    fn clear_entry(&mut self) {
        self.user_text.clear();
        self.current_entry = None;
        self.retrieved_context = None;
        self.status_message = None;
        self.error_message = None;
    }
}

impl eframe::App for JournalApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("✍️ AI Journaling Companion (RAG-Powered)");
            ui.label("Your personal growth companion with full memory");
            ui.separator();
            
            // Setup section
            if !self.models_loaded {
                ui.label("📦 Setup Required:");
                
                ui.horizontal(|ui| {
                    ui.label("ONNX Model:");
                    ui.text_edit_singleline(&mut self.model_path);
                });
                
                ui.horizontal(|ui| {
                    ui.label("Ollama Model:");
                    ui.text_edit_singleline(&mut self.selected_model);
                });
                
                ui.horizontal(|ui| {
                    if ui.button("🚀 Initialize System").clicked() && !self.models_loading {
                        self.load_models();
                    }
                    if self.models_loading {
                        ui.spinner();
                        ui.label("Loading...");
                    }
                });
                
                ui.separator();
                ui.label("⚠️ Requirements:");
                ui.label("1. ONNX model at specified path");
                ui.label("2. Ollama running (ollama serve)");
                ui.label("3. Model downloaded (ollama pull llama3.2:3b)");
                
            } else {
                ui.horizontal(|ui| {
                    ui.colored_label(egui::Color32::GREEN, "✅ RAG System Ready");
                    ui.label(format!("| Model: {}", self.selected_model));
                });
                ui.separator();
                
                // Journal input
                ui.label("📝 What's on your mind?");
                let text_edit = egui::TextEdit::multiline(&mut self.user_text)
                    .desired_width(f32::INFINITY)
                    .desired_rows(10)
                    .hint_text("Write about your thoughts, feelings, goals, challenges...");
                ui.add(text_edit);
                
                ui.horizontal(|ui| {
                    if ui.add_enabled(!self.analyzing, egui::Button::new("🔍 Analyze with RAG")).clicked() {
                        self.analyze_with_rag();
                    }
                    
                    if self.current_entry.is_some() && ui.button("🗑️ Clear").clicked() {
                        self.clear_entry();
                    }
                    
                    if self.analyzing {
                        ui.spinner();
                        ui.label("Processing...");
                    }
                });
                
                // Retrieved context display
                if let Some(context) = &self.retrieved_context {
                    ui.separator();
                    ui.heading("🔍 Retrieved Context");
                    
                    egui::ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                        ui.label(&context.context_summary);
                    });
                }
                
                // Current analysis
                if let Some(entry) = &self.current_entry {
                    ui.separator();
                    ui.heading("📊 Analysis");
                    
                    ui.horizontal(|ui| {
                        ui.label("Sentiment:");
                        let color = match entry.sentiment.as_str() {
                            "positive" => egui::Color32::GREEN,
                            "negative" => egui::Color32::RED,
                            _ => egui::Color32::GRAY,
                        };
                        ui.colored_label(color, format!("{} ({:.0}%)", 
                            entry.sentiment.to_uppercase(), 
                            entry.sentiment_score * 100.0
                        ));
                    });
                    
                    ui.separator();
                    ui.heading("🤖 AI Response (Context-Aware)");
                    
                    egui::Frame::none()
                        .fill(egui::Color32::from_rgb(40, 50, 60))
                        .inner_margin(15.0)
                        .rounding(8.0)
                        .show(ui, |ui| {
                            ui.label(
                                egui::RichText::new(&entry.ai_response)
                                    .size(15.0)
                                    .color(egui::Color32::from_rgb(220, 220, 230))
                            );
                        });
                }
            }
            
            // Status messages
            if let Some(msg) = &self.status_message {
                ui.separator();
                ui.colored_label(egui::Color32::LIGHT_GREEN, msg);
            }
            
            if let Some(msg) = &self.error_message {
                ui.separator();
                egui::Frame::none()
                    .fill(egui::Color32::from_rgb(60, 30, 30))
                    .inner_margin(8.0)
                    .rounding(5.0)
                    .show(ui, |ui| {
                        ui.colored_label(egui::Color32::LIGHT_RED, msg);
                    });
            }
        });
    }
}