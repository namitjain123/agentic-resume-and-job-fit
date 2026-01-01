# Agentic Resume–Job Fit Analyzer (GenAI + RAG)

An agentic GenAI application that analyzes a candidate’s resume against a job description, computes a semantic fit score, identifies skill gaps, and generates actionable improvement recommendations using LLM reasoning.

---

## 🚀 Features

- 📄 PDF Resume Parsing (Streamlit upload)
- 🧠 Semantic Skill Matching using embeddings + cosine similarity
- 🎯 Required vs Preferred skill analysis
- 📊 Fit Score computation (0–100)
- 🤖 LLM-based career recommendations
- 🧠 Agentic decision logic (intent-aware analysis)
- ⚡ Fast local inference (HuggingFace embeddings + Groq LLMs)

## 🤖 Agent Router (Agentic AI)

This project is agentic because it does not run a fixed pipeline every time.

Instead, an intent router decides which tool(s) to execute based on the user request:

- `score_fit` → parse + match + score
- `gap_analysis` → parse + match + score + recommendations
- `rewrite_bullets` → rewrite summary + bullets aligned to JD
- `ats_keywords` → extract JD keywords + missing keywords + where to add

Routing modes:
- Rule-based routing (fast, deterministic)
- LLM-based routing (flexible, natural language)

---

## 🏗️ Architecture Overview

Resume PDF ──▶ Text Extraction
│
▼
Skill Extraction
│
▼
Embedding + Similarity
│
▼
Fit Score Calculation
│
▼
LLM Recommendations
│
▼
Streamlit UI

---

## 🧠 Key Concepts Used

- **Agentic AI** (decision-based flow, not a single prompt)
- **Retrieval-Augmented Reasoning**
- **Semantic embeddings** (`all-MiniLM-L6-v2`)
- **Cosine similarity**
- **LLM prompt orchestration**
- **Human-readable scoring logic**

---

## 🛠️ Tech Stack

- **Python 3.10**
- **Streamlit** – UI
- **LangChain** – LLM orchestration
- **HuggingFace Sentence Transformers**
- **Groq LLM API**
- **NumPy / scikit-learn**
- **PyPDFLoader**

---

## 📂 Project Structure
agentic-resume-fit/
├── app.py # Streamlit UI
├── config.py # Thresholds & constants
├── llm/
│ └── groq.py # Groq LLM wrapper
├── rag/
│ └── vectorstore.py # Embeddings builder
├── skills/
│ ├── matcher.py # Skill similarity logic
│ └── scorer.py # Fit score calculation
├── utils/
│ └── pdf_loader.py # Resume PDF parser
└── README.md

---

## ▶️ How to Run

### 1️⃣ Create environment
```bash
conda create -n agentic-fit python=3.10
conda activate agentic-fit

2️⃣ Install dependencies
pip install -r requirements.txt

3️⃣ Set Groq API Key
export GROQ_API_KEY=your_key_here   # macOS/Linux
setx GROQ_API_KEY your_key_here     # Windows

4️⃣ Run app
streamlit run app.py