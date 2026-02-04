# 📝 AI Journaling App (Rust + egui + Embeddings)

A privacy-focused desktop journaling application built with **Rust** and **egui**, enhanced with **LLM-powered insights** and **vector embeddings** for semantic search and reflection.

This app allows users to write daily journal entries, analyze them using AI, and retrieve past thoughts intelligently — all while keeping data local and secure.

---

## ✨ Features

- 🖊️ **Daily Journaling**
  - Write and store personal journal entries
  - Simple and distraction-free UI

- 🧠 **LLM Integration**
  - Generate summaries of journal entries
  - Reflective feedback (mood, themes, patterns)
  - Optional prompts for self-reflection

- 🔍 **Semantic Search with Embeddings**
  - Find past entries by meaning, not just keywords
  - Example: *“When was I stressed about exams?”*

- 🧱 **Local-First & Privacy-Oriented**
  - All data stored locally
  - No forced cloud dependency

- ⚡ **Fast Desktop UI**
  - Built with `egui` for smooth, native performance

---

## 🏗️ Architecture Overview

```text
[ egui UI (Rust) ]
        ↓
[ App Logic Layer ]
        ↓
[ Embeddings Engine ]
        ↓
[ Vector Store (local) ]
        ↓
[ LLM Interface ]
