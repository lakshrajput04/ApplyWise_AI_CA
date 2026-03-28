# 🎯 SmartApply — AI-Powered Job Application Assistant

An **Agentic AI System** built with **CrewAI + Google Gemini** that analyzes your resume against a job description and provides comprehensive feedback.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    STREAMLIT UI                          │
│        Resume Upload | JD Input | Dashboard              │
└────────────────────────┬────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                 CrewAI ORCHESTRATOR                       │
│              (Sequential Pipeline)                        │
│                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐   │
│  │   Agent 1     │  │   Agent 2     │  │   Agent 3     │  │
│  │   Resume      │──▶│   JD Matcher  │──▶│   Career      │  │
│  │   Analyzer    │  │   & ATS Sim   │  │   Coach       │  │
│  └──────┬───────┘  └──────┬───────┘  └──────┬───────┘   │
│         │                 │                 │            │
│  ┌──────▼───────┐  ┌──────▼───────┐  ┌──────▼───────┐   │
│  │ Tools:        │  │ Tools:        │  │ Tools:        │  │
│  │ • PDF Parser  │  │ • JD Analyzer │  │ • Cover Letter│  │
│  │ • Section     │  │ • Match Scorer│  │   Generator   │  │
│  │   Extractor   │  │ • Course Rec  │  │ • Interview Q │  │
│  └──────────────┘  └──────────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────┘
                         │
┌────────────────────────▼────────────────────────────────┐
│                    OUTPUT LAYER                           │
│  • Match Score Dashboard (Radar + Bar Charts)            │
│  • ATS Simulation Results                                │
│  • Skill Gap Analysis with Side-by-Side Highlighting     │
│  • Tailored Cover Letter                                 │
│  • Resume Rewrite Suggestions (Before → After)           │
│  • Mock Interview Questions with Answer Guidance         │
│  • Free Course Recommendations                           │
│  • PDF Export of Full Report                             │
└─────────────────────────────────────────────────────────┘
```

## 🚀 Quick Setup (5 minutes)

### 1. Prerequisites
- Python 3.10+ installed
- A free Google Gemini API key from: https://aistudio.google.com/apikey

### 2. Install Dependencies
```bash
cd smartapply
pip install -r requirements.txt
```

### 3. Run the App
```bash
streamlit run app.py
```

### 4. Use the App
1. Enter your Gemini API key in the sidebar
2. Upload your resume (PDF) or paste text
3. Paste the job description
4. Click "🚀 Analyze My Application"
5. Explore the dashboard!

## 📁 Project Structure
```
smartapply/
├── app.py                      # Main Streamlit application
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
├── README.md                   # This file
├── agents/
│   ├── __init__.py
│   └── crew.py                 # CrewAI agent definitions & orchestration
├── tools/
│   ├── __init__.py
│   ├── resume_parser.py        # PDF/TXT resume parsing tools
│   ├── jd_analyzer.py          # Job description analysis tool
│   └── match_scorer.py         # Match scoring & course recommendations
└── utils/
    ├── __init__.py
    └── report_generator.py     # PDF report generation
```

## 🤖 Agent Design (Part A)

| Aspect | Details |
|--------|---------|
| **Goal** | Analyze resume-JD fit and provide actionable improvement plan |
| **Agent Roles** | Resume Analyst, JD Matcher/ATS Specialist, Career Coach |
| **Tools Used** | PDF Parser, Section Extractor, JD Analyzer, Match Scorer, Course Recommender |
| **Memory Type** | Short-term contextual memory (CrewAI built-in) |
| **Planning Strategy** | Sequential pipeline with context passing (ReAct-style reasoning) |

## 📊 Features

- ✅ **3-Agent CrewAI Pipeline** — specialized agents collaborating
- ✅ **ATS Simulation** — tests if your resume passes automated screening
- ✅ **Match Scoring** — category-wise breakdown with radar charts
- ✅ **Resume Rewrite Suggestions** — specific before/after improvements
- ✅ **Tailored Cover Letter** — not template-based, truly customized
- ✅ **Mock Interview Prep** — questions targeting your weak areas
- ✅ **Skill Gap → Free Courses** — actionable learning paths
- ✅ **PDF Export** — professional report for offline use
- ✅ **Side-by-Side Keyword Highlighting** — visual skill comparison
- ✅ **Agent Reasoning Logs** — transparent AI decision traces

## 🔄 Classical vs Modern Agent Comparison (Part C)

| Aspect | Classical Agent (Syllabus) | SmartApply (Modern Agent) |
|--------|---------------------------|--------------------------|
| Logic | Rule-based / if-else | LLM-driven reasoning |
| Planning | Static, pre-programmed | Dynamic, context-aware |
| Memory | No memory between steps | Contextual memory (agents share context) |
| Reasoning | Single-step | Multi-step (ReAct pattern) |
| Tools | Fixed function calls | Dynamic tool selection by LLM |
| Adaptability | Fails on unseen inputs | Handles novel resumes/JDs |
| Collaboration | Single agent | Multi-agent pipeline |
| Output | Deterministic | Creative + structured |

## 🛠️ Technologies Used

- **CrewAI** — Multi-agent orchestration framework
- **Google Gemini 2.0 Flash** — LLM for reasoning (free tier)
- **Streamlit** — Web UI framework
- **Plotly** — Interactive charts (radar, bar, gauge)
- **ReportLab** — PDF generation
- **pdfplumber** — PDF text extraction

## 👥 Team

| Member | Responsibility |
|--------|---------------|
| Member 1 | Agent 1 (Resume Analyzer) + PDF parsing + Streamlit UI |
| Member 2 | Agent 2 (JD Matcher) + Scoring tools + ATS simulation |
| Member 3 | Agent 3 (Career Coach) + Report generation + Documentation |

---

*Built as part of Lab CA Activity 1 — Agentic AI System using Modern LLM-based Tools*
