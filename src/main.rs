use eframe::egui;

mod llm_client;
mod journal_entry;

use llm_client::LLMClient;
use journal_entry::JournalEntry;

fn main() -> eframe::Result<()> {
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_inner_size([900.0, 700.0])
            .with_min_inner_size([700.0, 500.0]),
        ..Default::default()
    };
    
    eframe::run_native(
        "AI Journaling Companion",
        native_options,
        Box::new(|cc| Box::new(JournalApp::new(cc))),
    )
}

struct JournalApp {
    // User input
    user_text: String,
    
    // LLM client
    llm_client: Option<LLMClient>,
    
    // Current entry
    current_entry: Option<JournalEntry>,
    
    // State
    llm_connected: bool,
    checking_connection: bool,
    analyzing: bool,
    generating_response: bool,
    
    // Settings
    selected_model: String,
    available_models: Vec<String>,
    
    // Messages
    status_message: Option<String>,
    error_message: Option<String>,
}

impl JournalApp {
    fn new(_cc: &eframe::CreationContext<'_>) -> Self {
        Self {
            user_text: String::new(),
            llm_client: None,
            current_entry: None,
            llm_connected: false,
            checking_connection: false,
            analyzing: false,
            generating_response: false,
            selected_model: "llama3.2:3b".to_string(),
            available_models: vec![
                "llama3.2:1b".to_string(),
                "llama3.2:3b".to_string(),
                "llama3.1:8b".to_string(),
                "phi3:mini".to_string(),
                "gemma2:2b".to_string(),
            ],
            status_message: None,
            error_message: None,
        }
    }
    
    fn connect_to_ollama(&mut self) {
        self.checking_connection = true;
        self.error_message = None;
        
        let llm = LLMClient::new(&self.selected_model);
        
        match llm.check_connection() {
            Ok(true) => {
                // Try to get actual available models
                if let Ok(models) = llm.list_models() {
                    if !models.is_empty() {
                        self.available_models = models;
                        
                        // Set first model as selected if current not available
                        if !self.available_models.contains(&self.selected_model) {
                            self.selected_model = self.available_models[0].clone();
                        }
                    }
                }
                
                self.llm_client = Some(llm);
                self.llm_connected = true;
                self.status_message = Some("✅ Connected to Ollama! Ready to journal.".to_string());
            }
            Ok(false) | Err(_) => {
                self.error_message = Some(
                    "❌ Can't connect to Ollama.\n\
                    Make sure Ollama is running.\n\
                    It should start automatically, or run: ollama serve".to_string()
                );
            }
        }
        
        self.checking_connection = false;
    }
    
    fn analyze_and_respond(&mut self) {
        if self.user_text.trim().is_empty() {
            self.error_message = Some("Please write something first!".to_string());
            return;
        }
        
        if let Some(llm) = &self.llm_client {
            self.analyzing = true;
            self.error_message = None;
            self.status_message = Some("🔍 Analyzing your entry...".to_string());
            
            // Create entry
            let mut entry = JournalEntry::new(self.user_text.clone());
            
            // Step 1: Analyze sentiment and emotions
            match llm.analyze_entry(&self.user_text) {
                Ok(analysis) => {
                    entry.analysis = Some(analysis.clone());
                    self.status_message = Some("✅ Analysis complete! Generating response...".to_string());
                    
                    // Step 2: Generate empathetic response
                    self.generating_response = true;
                    
                    match llm.generate_response(&self.user_text, &analysis) {
                        Ok(response) => {
                            entry.ai_response = Some(response);
                            self.status_message = Some("✅ Ready!".to_string());
                        }
                        Err(e) => {
                            self.error_message = Some(format!("Failed to generate response: {}", e));
                        }
                    }
                    
                    self.generating_response = false;
                }
                Err(e) => {
                    self.error_message = Some(format!("Analysis failed: {}", e));
                }
            }
            
            self.current_entry = Some(entry);
            self.analyzing = false;
        }
    }
    
    fn clear_entry(&mut self) {
        self.user_text.clear();
        self.current_entry = None;
        self.status_message = None;
        self.error_message = None;
    }
}

impl eframe::App for JournalApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.heading("✍️ AI Journaling Companion");
            ui.add_space(5.0);
            ui.label("Write your thoughts, and get empathetic AI responses");
            ui.separator();
            
            // Connection section
            if !self.llm_connected {
                ui.horizontal(|ui| {
                    ui.label("Model:");
                    egui::ComboBox::from_id_source("model_selector")
                        .selected_text(&self.selected_model)
                        .width(150.0)
                        .show_ui(ui, |ui| {
                            for model in &self.available_models {
                                ui.selectable_value(&mut self.selected_model, model.clone(), model);
                            }
                        });
                });
                
                ui.horizontal(|ui| {
                    if ui.button("🔌 Connect to Ollama").clicked() && !self.checking_connection {
                        self.connect_to_ollama();
                    }
                    if self.checking_connection {
                        ui.spinner();
                        ui.label("Connecting...");
                    }
                });
                
                ui.separator();
                
                egui::Frame::none()
                    .fill(egui::Color32::from_rgb(40, 40, 50))
                    .inner_margin(10.0)
                    .rounding(5.0)
                    .show(ui, |ui| {
                        ui.label("📋 Setup Instructions:");
                        ui.label("1. Make sure Ollama is installed");
                        ui.label("2. Ollama should start automatically");
                        ui.label("3. Download a model: ollama pull llama3.2:3b");
                        ui.label("4. Click 'Connect to Ollama' above");
                    });
                
            } else {
                // Connected - show journal interface
                ui.horizontal(|ui| {
                    ui.colored_label(egui::Color32::GREEN, "✅ Connected");
                    ui.separator();
                    ui.label(format!("Model: {}", self.selected_model));
                    
                    if ui.small_button("Change Model").clicked() {
                        self.llm_connected = false;
                        self.llm_client = None;
                    }
                });
                
                ui.separator();
                
                // Journal input area
                ui.label("📝 What's on your mind?");
                let text_edit = egui::TextEdit::multiline(&mut self.user_text)
                    .desired_width(f32::INFINITY)
                    .desired_rows(10)
                    .hint_text("Write about your feelings, thoughts, experiences, or anything you want to explore...");
                ui.add(text_edit);
                
                ui.add_space(5.0);
                
                ui.horizontal(|ui| {
                    let can_analyze = !self.analyzing && !self.generating_response && !self.user_text.trim().is_empty();
                    
                    if ui.add_enabled(can_analyze, egui::Button::new("💬 Analyze & Respond")).clicked() {
                        self.analyze_and_respond();
                    }
                    
                    if self.current_entry.is_some() {
                        if ui.button("🗑️ Clear").clicked() {
                            self.clear_entry();
                        }
                    }
                    
                    if self.analyzing || self.generating_response {
                        ui.spinner();
                        if self.analyzing {
                            ui.label("Analyzing...");
                        } else {
                            ui.label("Generating response...");
                        }
                    }
                });
                
                // Analysis display
                if let Some(entry) = &self.current_entry {
                    ui.separator();
                    
                    if let Some(analysis) = &entry.analysis {
                        ui.heading("📊 Understanding");
                        
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgb(45, 45, 55))
                            .inner_margin(10.0)
                            .rounding(5.0)
                            .show(ui, |ui| {
                                ui.horizontal(|ui| {
                                    ui.label("Sentiment:");
                                    let color = match analysis.sentiment.as_str() {
                                        "positive" => egui::Color32::GREEN,
                                        "negative" => egui::Color32::RED,
                                        _ => egui::Color32::GRAY,
                                    };
                                    ui.colored_label(
                                        color,
                                        format!("{} ({:.0}%)", 
                                            analysis.sentiment.to_uppercase(), 
                                            analysis.sentiment_score * 100.0
                                        )
                                    );
                                });
                                
                                ui.horizontal(|ui| {
                                    ui.label("Emotions:");
                                    for emotion in &analysis.emotions {
                                        ui.label(format!("• {}", emotion));
                                    }
                                });
                                
                                ui.horizontal(|ui| {
                                    ui.label("Topic:");
                                    ui.label(&analysis.brief_summary);
                                });
                            });
                    }
                    
                    // AI Response display
                    if let Some(response) = &entry.ai_response {
                        ui.add_space(10.0);
                        ui.heading("🤖 AI Response");
                        
                        egui::Frame::none()
                            .fill(egui::Color32::from_rgb(40, 50, 60))
                            .inner_margin(15.0)
                            .rounding(8.0)
                            .show(ui, |ui| {
                                ui.label(
                                    egui::RichText::new(response)
                                        .size(15.0)
                                        .color(egui::Color32::from_rgb(220, 220, 230))
                                );
                            });
                        
                        ui.add_space(10.0);
                        ui.label("💡 Continue writing to explore these thoughts further...");
                    }
                }
            }
            
            // Status messages at bottom
            ui.add_space(10.0);
            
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