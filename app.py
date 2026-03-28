"""
SmartApply - AI-Powered Job Application Assistant
Main Streamlit Application
Built with CrewAI + Google Gemini
"""

import io
import os
import sys
import json
import re
import tempfile
import pdfplumber
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import google.generativeai as genai
from dotenv import load_dotenv
from datetime import datetime

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from agents.crew import create_smartapply_crew
from utils.report_generator import generate_pdf_report
from tools.resume_parser import parse_resume, extract_resume_sections, extract_text_from_file
from tools.jd_analyzer import analyze_job_description
from tools.match_scorer import compute_match_score, generate_course_recommendations


load_dotenv()
ENV_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()


# =========================================================================
# PAGE CONFIG
# =========================================================================
st.set_page_config(
    page_title="SmartApply - AI Job Application Assistant",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# =========================================================================
# CUSTOM CSS
# =========================================================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    
    .main { background-color: #0a0a0f; }
    
    .stApp {
        font-family: 'Inter', sans-serif;
    }
    
    .hero-title {
        font-size: 2.8rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        margin-bottom: 0.3rem;
    }
    
    .hero-subtitle {
        font-size: 1.1rem;
        color: #888;
        text-align: center;
        margin-bottom: 2rem;
    }
    
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 16px;
        padding: 24px;
        text-align: center;
        border: 1px solid #2a2a4a;
        transition: transform 0.2s;
    }
    
    .metric-card:hover {
        transform: translateY(-2px);
    }
    
    .metric-value {
        font-size: 2.5rem;
        font-weight: 700;
        margin: 8px 0;
    }
    
    .metric-label {
        font-size: 0.85rem;
        color: #aaa;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    
    .score-excellent { color: #00d2ff; }
    .score-good { color: #27ae60; }
    .score-fair { color: #f39c12; }
    .score-poor { color: #e74c3c; }
    
    .skill-matched {
        display: inline-block;
        background: rgba(39, 174, 96, 0.15);
        color: #27ae60;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
        border: 1px solid rgba(39, 174, 96, 0.3);
    }
    
    .skill-missing {
        display: inline-block;
        background: rgba(231, 76, 60, 0.15);
        color: #e74c3c;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
        border: 1px solid rgba(231, 76, 60, 0.3);
    }
    
    .skill-extra {
        display: inline-block;
        background: rgba(52, 152, 219, 0.15);
        color: #3498db;
        padding: 4px 12px;
        border-radius: 20px;
        margin: 3px;
        font-size: 0.85rem;
        border: 1px solid rgba(52, 152, 219, 0.3);
    }
    
    .agent-log {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px;
        font-family: 'Courier New', monospace;
        font-size: 0.8rem;
        color: #c9d1d9;
        max-height: 400px;
        overflow-y: auto;
        white-space: pre-wrap;
    }
    
    .ats-pass {
        background: linear-gradient(135deg, rgba(39, 174, 96, 0.1), rgba(39, 174, 96, 0.05));
        border: 1px solid rgba(39, 174, 96, 0.3);
        border-radius: 12px;
        padding: 20px;
    }
    
    .ats-fail {
        background: linear-gradient(135deg, rgba(231, 76, 60, 0.1), rgba(231, 76, 60, 0.05));
        border: 1px solid rgba(231, 76, 60, 0.3);
        border-radius: 12px;
        padding: 20px;
    }
    
    .section-header {
        font-size: 1.5rem;
        font-weight: 600;
        margin: 1.5rem 0 1rem 0;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #667eea;
    }
    
    div[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d1117 0%, #161b22 100%);
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.6rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        transition: all 0.3s;
    }
    
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)


# =========================================================================
# HELPER FUNCTIONS
# =========================================================================

def get_score_class(score):
    if score >= 80: return "score-excellent"
    elif score >= 60: return "score-good"
    elif score >= 40: return "score-fair"
    else: return "score-poor"


def create_radar_chart(category_scores):
    """Create a radar chart for category scores."""
    categories = list(category_scores.keys())
    values = list(category_scores.values())
    
    # Clean up category names
    clean_cats = [c.replace('_', ' ').title() for c in categories]
    
    # Close the radar
    clean_cats.append(clean_cats[0])
    values.append(values[0])
    
    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=clean_cats,
        fill='toself',
        fillcolor='rgba(102, 126, 234, 0.15)',
        line=dict(color='#667eea', width=2),
        marker=dict(size=8, color='#764ba2'),
        name='Your Score'
    ))
    
    fig.update_layout(
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                tickfont=dict(size=10, color='#888'),
                gridcolor='rgba(255,255,255,0.1)',
            ),
            angularaxis=dict(
                tickfont=dict(size=12, color='#ccc'),
                gridcolor='rgba(255,255,255,0.1)',
            ),
            bgcolor='rgba(0,0,0,0)',
        ),
        showlegend=False,
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=350,
        margin=dict(l=60, r=60, t=30, b=30),
    )
    return fig


def create_bar_chart(category_scores):
    """Create a horizontal bar chart for scores."""
    cats = [c.replace('_', ' ').title() for c in category_scores.keys()]
    vals = list(category_scores.values())
    
    colors = ['#27ae60' if v >= 70 else '#f39c12' if v >= 50 else '#e74c3c' for v in vals]
    
    fig = go.Figure(go.Bar(
        x=vals,
        y=cats,
        orientation='h',
        marker=dict(color=colors, line=dict(width=0)),
        text=[f"{v}%" for v in vals],
        textposition='auto',
        textfont=dict(color='white', size=13, family='Inter'),
    ))
    
    fig.update_layout(
        xaxis=dict(range=[0, 100], title="Score (%)", gridcolor='rgba(255,255,255,0.05)'),
        yaxis=dict(automargin=True),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=250,
        margin=dict(l=10, r=10, t=10, b=40),
        font=dict(color='#ccc', family='Inter'),
    )
    return fig


def create_gauge_chart(score, title="Overall Match"):
    """Create a gauge chart for the overall score."""
    color = '#00d2ff' if score >= 80 else '#27ae60' if score >= 60 else '#f39c12' if score >= 40 else '#e74c3c'
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=score,
        number=dict(suffix="%", font=dict(size=40, color=color)),
        gauge=dict(
            axis=dict(range=[0, 100], tickwidth=1, tickcolor='#444'),
            bar=dict(color=color),
            bgcolor='rgba(255,255,255,0.05)',
            borderwidth=0,
            steps=[
                dict(range=[0, 40], color='rgba(231, 76, 60, 0.1)'),
                dict(range=[40, 60], color='rgba(243, 156, 18, 0.1)'),
                dict(range=[60, 80], color='rgba(39, 174, 96, 0.1)'),
                dict(range=[80, 100], color='rgba(0, 210, 255, 0.1)'),
            ],
            threshold=dict(line=dict(color="#fff", width=2), thickness=0.8, value=score),
        ),
        title=dict(text=title, font=dict(size=16, color='#aaa')),
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        height=250,
        margin=dict(l=20, r=20, t=50, b=20),
        font=dict(color='#ccc'),
    )
    return fig


def parse_agent_output(crew_output):
    """Parse the crew output to extract structured data."""
    output_text = str(crew_output)
    
    result = {
        "cover_letter": "",
        "resume_suggestions": "",
        "interview_questions": "",
    }
    
    # Try to split by sections
    sections = {
        "cover_letter": [r"##?\s*(?:COVER LETTER|Cover Letter|TAILORED COVER LETTER)", 
                         r"##?\s*(?:RESUME|Resume Rewrite)"],
        "resume_suggestions": [r"##?\s*(?:RESUME REWRITE|Resume Rewrite|RESUME IMPROVEMENT)", 
                               r"##?\s*(?:MOCK INTERVIEW|Mock Interview|INTERVIEW)"],
        "interview_questions": [r"##?\s*(?:MOCK INTERVIEW|Mock Interview|INTERVIEW QUESTIONS)", 
                                r"$"],
    }
    
    for key, patterns in sections.items():
        start_match = re.search(patterns[0], output_text, re.IGNORECASE)
        end_match = re.search(patterns[1], output_text[start_match.end():], re.IGNORECASE) if start_match else None
        
        if start_match:
            start = start_match.end()
            end = start + end_match.start() if end_match else len(output_text)
            result[key] = output_text[start:end].strip()
    
    # Fallback: if parsing failed, put everything in cover letter
    if not any(result.values()):
        result["cover_letter"] = output_text[:2000]
        result["resume_suggestions"] = "See full agent output in logs tab."
        result["interview_questions"] = "See full agent output in logs tab."
    
    return result


# =========================================================================
# SESSION STATE INIT
# =========================================================================
if 'analysis_complete' not in st.session_state:
    st.session_state.analysis_complete = False
if 'results' not in st.session_state:
    st.session_state.results = None
if 'agent_logs' not in st.session_state:
    st.session_state.agent_logs = ""
if 'history' not in st.session_state:
    st.session_state.history = []


# =========================================================================
# SIDEBAR
# =========================================================================
with st.sidebar:
    st.markdown("### ⚙️ Configuration")
    if ENV_GEMINI_API_KEY:
        api_key = ENV_GEMINI_API_KEY
        st.caption("Using GEMINI_API_KEY from .env.")
    else:
        api_key = st.text_input(
            "Gemini API Key",
            type="password",
            value="",
            help="Get free key from https://aistudio.google.com/apikey",
        ).strip()
    
    st.markdown("---")
    st.markdown("### 📋 How It Works")
    st.markdown("""
    1. **Upload** your resume (PDF/DOCX/TXT)
    2. **Paste or upload** the job description
    3. **Click** Analyze
    4. Get **instant** AI-powered insights:
       - Match Score & Radar Chart
       - ATS Simulation
       - Skill Gap Analysis
       - Tailored Cover Letter
       - Resume Rewrites
       - Mock Interview Prep
       - Free Course Suggestions
    """)
    
    st.markdown("---")
    st.markdown("### 🏗️ Architecture")
    st.markdown("""
    ```
    Agent 1: Resume Analyzer
         ↓ (structured profile)
    Agent 2: JD Matcher & ATS
         ↓ (scores + gaps)
    Agent 3: Career Coach
         ↓ (letter + prep)
    ━━━━━━━━━━━━━━━━━━━━━
    📊 Dashboard + PDF Export
    ```
    """)
    
    st.markdown("---")
    st.markdown("""
    <div style='text-align:center; color:#666; font-size:0.75rem;'>
    Built with CrewAI + Gemini<br>
    SmartApply v1.0
    </div>
    """, unsafe_allow_html=True)


# =========================================================================
# MAIN CONTENT
# =========================================================================

# Hero
st.markdown('<div class="hero-title">🎯 SmartApply</div>', unsafe_allow_html=True)
st.markdown('<div class="hero-subtitle">AI-Powered Job Application Assistant — Analyze, Optimize & Prepare</div>', unsafe_allow_html=True)

# Input Section
col_resume, col_jd = st.columns(2)

with col_resume:
    st.markdown("### 📄 Your Resume")
    input_method = st.radio("Input method:", ["Upload File", "Paste Text"], horizontal=True, key="resume_method")

    resume_file = None
    resume_text = ""

    if input_method == "Upload File":
        resume_file = st.file_uploader(
            "Upload Resume (PDF / DOCX / TXT)",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            key="resume_upload",
        )
        if resume_file:
            st.success(f"✅ Uploaded: {resume_file.name}")
    else:
        resume_text = st.text_area(
            "Paste your resume here:",
            height=250,
            placeholder="Paste your full resume text here...",
        )

with col_jd:
    st.markdown("### 💼 Job Description")
    jd_input_method = st.radio("Input method:", ["Paste Text", "Upload File"], horizontal=True, key="jd_method")

    jd_text = ""
    jd_file = None

    if jd_input_method == "Upload File":
        jd_file = st.file_uploader(
            "Upload JD (PDF / DOCX / TXT)",
            type=["pdf", "docx", "txt"],
            label_visibility="collapsed",
            key="jd_upload",
        )
        if jd_file:
            st.success(f"✅ Uploaded: {jd_file.name}")
    else:
        jd_text = st.text_area(
            "Paste the job description:",
            height=250,
            placeholder="Paste the full job description here...\n\nInclude: role title, requirements, responsibilities, qualifications...",
        )

    candidate_name = st.text_input("Your Name (for report):", placeholder="e.g., Laksh Sharma")
    job_title = st.text_input("Job Title (for report):", placeholder="e.g., Software Engineer at Google")


# =========================================================================
# ANALYSIS TRIGGER
# =========================================================================
st.markdown("---")

analyze_col1, analyze_col2, analyze_col3 = st.columns([1, 2, 1])
with analyze_col2:
    analyze_btn = st.button("🚀 Analyze My Application", use_container_width=True)

if analyze_btn:
    # Validation
    if not api_key:
        st.error("⚠️ Please set GEMINI_API_KEY in .env or enter it in the sidebar.")
        st.stop()

    if not resume_file and not resume_text.strip():
        st.error("⚠️ Please upload a resume or paste resume text.")
        st.stop()

    if not jd_file and not jd_text.strip():
        st.error("⚠️ Please paste a job description or upload a JD document.")
        st.stop()

    # ---- Process JD document upload ----
    if jd_file:
        suffix = "." + jd_file.name.rsplit(".", 1)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(jd_file.read())
            jd_path = tmp.name
        jd_text = extract_text_from_file(jd_path)
        if jd_text.startswith("Error:"):
            st.error(f"⚠️ Could not read JD file: {jd_text}")
            st.stop()

    # ---- Process resume ----
    resume_path = ""
    if resume_file:
        suffix = "." + resume_file.name.rsplit(".", 1)[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(resume_file.read())
            resume_path = tmp.name
        resume_text = extract_text_from_file(resume_path)
        if resume_text.startswith("Error:"):
            st.error(f"⚠️ Could not read resume file: {resume_text}")
            st.stop()
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".txt", mode='w', encoding='utf-8') as tmp:
            tmp.write(resume_text)
            resume_path = tmp.name
    
    # Run the crew
    with st.spinner("🤖 SmartApply agents are analyzing your application..."):
        progress = st.progress(0)
        status = st.empty()
        
        try:
            # Step 1: Quick local analysis first (for immediate feedback)
            status.markdown("**Agent 1:** 🔍 Parsing resume...")
            progress.progress(10)
            
            # Direct tool calls for scoring (faster than waiting for full crew)
            resume_sections_raw = extract_resume_sections.run(resume_text=resume_text)
            resume_sections = json.loads(resume_sections_raw) if isinstance(resume_sections_raw, str) else resume_sections_raw
            
            progress.progress(20)
            status.markdown("**Agent 2:** 📊 Analyzing job description...")
            
            jd_analysis_raw = analyze_job_description.run(jd_text=jd_text)
            jd_analysis = json.loads(jd_analysis_raw) if isinstance(jd_analysis_raw, str) else jd_analysis_raw
            
            progress.progress(30)
            status.markdown("**Agent 2:** 🎯 Computing match scores...")
            
            resume_skills = ", ".join(resume_sections.get("skills", [])) if isinstance(resume_sections.get("skills"), list) else str(resume_sections.get("skills", ""))
            jd_skills = ", ".join(jd_analysis.get("extracted_skills", []))
            
            match_raw = compute_match_score.run(
                resume_skills=resume_skills,
                jd_skills=jd_skills,
                resume_text=resume_text,
                jd_text=jd_text
            )
            match_data = json.loads(match_raw) if isinstance(match_raw, str) else match_raw
            
            progress.progress(40)
            status.markdown("**Agent 2:** 📚 Finding courses for skill gaps...")
            
            missing_skills_str = ", ".join(match_data.get("missing_skills", []))
            courses_raw = generate_course_recommendations.run(missing_skills=missing_skills_str) if missing_skills_str else "[]"
            courses = json.loads(courses_raw) if isinstance(courses_raw, str) else courses_raw
            
            progress.progress(50)
            status.markdown("**Agent 3:** 🤖 Running AI agents for deep analysis...")
            
            # Step 2: Run CrewAI for deep analysis
            log_capture = io.StringIO()
            
            crew = create_smartapply_crew(
                resume_path=resume_path,
                resume_text=resume_text,
                jd_text=jd_text,
                gemini_api_key=api_key,
            )
            
            progress.progress(60)
            status.markdown("**Agent 3:** ✍️ Generating cover letter & interview prep...")
            
            try:
                crew_result = crew.kickoff()
                crew_output = str(crew_result)
                agent_logs = crew_output[:5000]
            except Exception as crew_err:
                # If crew fails, use LLM directly for the coaching part
                genai.configure(api_key=api_key)
                model = genai.GenerativeModel('gemini-2.5-flash')
                
                coaching_prompt = f"""You are a career coach. Based on this resume and job description, provide:

RESUME:
{resume_text[:2000]}

JOB DESCRIPTION:
{jd_text[:2000]}

MATCH DATA:
- Matched skills: {', '.join(match_data.get('matched_skills', []))}
- Missing skills: {', '.join(match_data.get('missing_skills', []))}
- Overall score: {match_data.get('overall_score', 'N/A')}%

Please provide EXACTLY in this format:

## COVER LETTER
[Write a 250-350 word tailored cover letter]

## RESUME REWRITE SUGGESTIONS
[Provide 5-8 specific BEFORE → AFTER bullet point rewrites]

## MOCK INTERVIEW QUESTIONS
[Generate 8-10 interview questions with brief answer guidance]
"""
                response = model.generate_content(coaching_prompt)
                crew_output = response.text
                agent_logs = f"[Fallback to direct Gemini API]\nCrewAI Error: {str(crew_err)}\n\n{crew_output[:3000]}"
            
            progress.progress(80)
            status.markdown("**📊 Building dashboard...**")
            
            # Parse the coaching output
            parsed = parse_agent_output(crew_output)
            
            # Store results
            st.session_state.results = {
                "match_data": match_data,
                "jd_analysis": jd_analysis,
                "courses": courses,
                "parsed_output": parsed,
                "crew_output": crew_output,
                "agent_logs": agent_logs,
                "resume_text": resume_text,
                "jd_text": jd_text,
                "resume_skills": resume_skills,
                "jd_skills": jd_skills,
                "candidate_name": candidate_name,
                "job_title": job_title,
            }
            st.session_state.analysis_complete = True
            
            # Add to history
            st.session_state.history.append({
                "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "job_title": job_title or "Unknown Role",
                "score": match_data.get("overall_score", 0),
            })
            
            progress.progress(100)
            status.markdown("**✅ Analysis complete!**")
            
        except Exception as e:
            st.error(f"❌ Error during analysis: {str(e)}")
            st.exception(e)
            st.stop()


# =========================================================================
# RESULTS DASHBOARD
# =========================================================================
if st.session_state.analysis_complete and st.session_state.results:
    r = st.session_state.results
    match_data = r["match_data"]
    jd_analysis = r.get("jd_analysis", {})
    parsed = r["parsed_output"]
    courses = r["courses"]
    
    st.markdown("---")
    st.markdown('<div class="section-header">📊 Analysis Dashboard</div>', unsafe_allow_html=True)
    
    # ===== TOP METRICS ROW =====
    m1, m2, m3, m4 = st.columns(4)
    
    overall = match_data.get("overall_score", 0)
    cat_scores = match_data.get("category_scores", {})
    ats_data = match_data.get("ats_analysis", {})
    ats_score = ats_data.get("ats_score", 0)
    
    with m1:
        sc = get_score_class(overall)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Overall Match</div>
            <div class="metric-value {sc}">{overall}%</div>
            <div class="metric-label">{"🟢 Strong" if overall >= 70 else "🟡 Moderate" if overall >= 50 else "🔴 Weak"}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with m2:
        sc = get_score_class(ats_score)
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">ATS Score</div>
            <div class="metric-value {sc}">{ats_score}%</div>
            <div class="metric-label">{"🟢 Pass" if ats_score >= 60 else "🔴 At Risk"}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with m3:
        matched = len(match_data.get("matched_skills", []))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Skills Matched</div>
            <div class="metric-value score-good">{matched}</div>
            <div class="metric-label">out of {matched + len(match_data.get("missing_skills", []))}</div>
        </div>
        """, unsafe_allow_html=True)
    
    with m4:
        missing = len(match_data.get("missing_skills", []))
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-label">Skill Gaps</div>
            <div class="metric-value score-poor">{missing}</div>
            <div class="metric-label">skills to learn</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("")
    
    # ===== CHARTS ROW =====
    chart1, chart2 = st.columns(2)
    
    with chart1:
        st.markdown("#### 🎯 Match Radar")
        if cat_scores:
            fig = create_radar_chart(cat_scores)
            st.plotly_chart(fig, use_container_width=True)
    
    with chart2:
        st.markdown("#### 📊 Category Breakdown")
        if cat_scores:
            fig = create_bar_chart(cat_scores)
            st.plotly_chart(fig, use_container_width=True)
    
    # ===== TABBED CONTENT =====
    tabs = st.tabs([
        "🎯 Skills Analysis",
        "🤖 ATS Simulation",
        "✉️ Cover Letter",
        "✏️ Resume Rewrites",
        "🎤 Mock Interview",
        "📚 Courses",
        "🔍 Agent Logs",
        "📜 History",
    ])
    
    # Tab 1: Skills
    with tabs[0]:
        st.markdown("### Side-by-Side Keyword Comparison")

        sk1, sk2 = st.columns(2)
        with sk1:
            st.markdown("**✅ Matched Skills**")
            matched_html = "".join(
                f'<span class="skill-matched">{s}</span> '
                for s in match_data.get("matched_skills", [])
            )
            st.markdown(matched_html or "No matches found.", unsafe_allow_html=True)

            st.markdown("")
            st.markdown("**🔵 Your Extra Skills (not in JD)**")
            extra_html = "".join(
                f'<span class="skill-extra">{s}</span> '
                for s in match_data.get("extra_skills", [])[:15]
            )
            st.markdown(extra_html or "None.", unsafe_allow_html=True)

        with sk2:
            st.markdown("**❌ Missing Required Skills**")
            missing_html = "".join(
                f'<span class="skill-missing">{s}</span> '
                for s in match_data.get("missing_skills", [])
            )
            st.markdown(missing_html or "No gaps! Great match.", unsafe_allow_html=True)

            nice_to_have = jd_analysis.get("nice_to_have", [])
            if nice_to_have:
                st.markdown("")
                st.markdown("**🟡 Nice-to-Have (preferred but optional)**")
                nth_html = "".join(
                    f'<span class="skill-extra" style="border-color:rgba(243,156,18,0.4);color:#f39c12">{s}</span> '
                    for s in nice_to_have
                )
                st.markdown(nth_html, unsafe_allow_html=True)
    
    # Tab 2: ATS
    with tabs[1]:
        ats_pass = ats_score >= 60
        css_class = "ats-pass" if ats_pass else "ats-fail"
        verdict = "✅ LIKELY TO PASS ATS" if ats_pass else "⚠️ AT RISK — May Be Filtered Out"
        
        st.markdown(f"""
        <div class="{css_class}">
            <h3 style="margin-top:0">{verdict}</h3>
            <p style="font-size:1.2rem">ATS Compatibility Score: <strong>{ats_score}%</strong></p>
            <p>{ats_data.get("keyword_density", "")}</p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("")
        st.markdown("### 💡 ATS Optimization Tips")
        for tip in ats_data.get("ats_tips", []):
            st.markdown(f"- {tip}")
        
        st.markdown("")
        st.markdown("### How ATS Works")
        st.info("""
        **Applicant Tracking Systems (ATS)** scan resumes for keyword matches before a human ever sees them. 
        Our simulation checks:
        - ✅ Keyword density (do JD terms appear in your resume?)
        - ✅ Skills coverage (% of required skills present)
        - ✅ Format compatibility (structured sections, standard headers)
        
        **Pro tip:** Use exact phrases from the JD. If they say "CI/CD pipelines", write "CI/CD pipelines" — not just "deployment automation".
        """)
    
    # Tab 3: Cover Letter
    with tabs[2]:
        st.markdown("### ✉️ Tailored Cover Letter")
        cover_letter = parsed.get("cover_letter", "Cover letter generation in progress...")
        st.markdown(cover_letter)
        st.download_button("📥 Download Cover Letter", cover_letter, file_name="cover_letter.txt")
    
    # Tab 4: Resume Rewrites
    with tabs[3]:
        st.markdown("### ✏️ Resume Rewrite Suggestions")
        suggestions = parsed.get("resume_suggestions", "Resume suggestions in progress...")
        st.markdown(suggestions)
    
    # Tab 5: Mock Interview
    with tabs[4]:
        st.markdown("### 🎤 Mock Interview Questions")
        questions = parsed.get("interview_questions", "Interview questions in progress...")
        st.markdown(questions)
    
    # Tab 6: Courses
    with tabs[5]:
        st.markdown("### 📚 Free Course Recommendations")
        if courses and isinstance(courses, list):
            for i, course in enumerate(courses):
                if isinstance(course, dict):
                    with st.expander(f"📘 {course.get('skill', 'Unknown').title()} — {course.get('platform', '')}"):
                        st.markdown(f"**Course:** {course.get('course', 'N/A')}")
                        st.markdown(f"**Platform:** {course.get('platform', 'N/A')}")
                        st.markdown(f"**Cost:** {course.get('type', 'Free')}")
                        st.markdown(f"**Link:** [{course.get('url', '#')}]({course.get('url', '#')})")
        else:
            st.success("🎉 No skill gaps identified — no courses needed!")
    
    # Tab 7: Agent Logs
    with tabs[6]:
        st.markdown("### 🔍 Agent Reasoning Traces")
        st.markdown("*This shows the multi-step reasoning process of each AI agent.*")
        
        log_text = r.get("agent_logs", "No logs captured.")
        st.markdown(f'<div class="agent-log">{log_text[:5000]}</div>', unsafe_allow_html=True)
        
        with st.expander("📄 Full Agent Output"):
            st.text(r.get("crew_output", "No output.")[:10000])
    
    # Tab 8: History
    with tabs[7]:
        st.markdown("### 📜 Application History")
        if st.session_state.history:
            for entry in reversed(st.session_state.history):
                sc_class = get_score_class(entry["score"])
                st.markdown(f"""
                **{entry['date']}** — {entry['job_title']} — 
                <span class="{sc_class}"><strong>{entry['score']}%</strong></span> match
                """, unsafe_allow_html=True)
        else:
            st.info("No history yet. Run your first analysis!")
    
    # ===== PDF EXPORT =====
    st.markdown("---")
    st.markdown('<div class="section-header">📥 Export Full Report</div>', unsafe_allow_html=True)
    
    export_col1, export_col2, export_col3 = st.columns([1, 2, 1])
    with export_col2:
        if st.button("📄 Generate PDF Report", use_container_width=True):
            with st.spinner("Generating PDF..."):
                try:
                    pdf_path = os.path.join(tempfile.gettempdir(), "smartapply_report.pdf")
                    generate_pdf_report(
                        output_path=pdf_path,
                        candidate_name=r.get("candidate_name", ""),
                        job_title=r.get("job_title", ""),
                        overall_score=match_data.get("overall_score", 0),
                        category_scores=cat_scores,
                        matched_skills=match_data.get("matched_skills", []),
                        missing_skills=match_data.get("missing_skills", []),
                        ats_score=ats_score,
                        ats_tips=ats_data.get("ats_tips", []),
                        cover_letter=parsed.get("cover_letter", ""),
                        resume_suggestions=parsed.get("resume_suggestions", ""),
                        interview_questions=parsed.get("interview_questions", ""),
                        course_recommendations=courses if isinstance(courses, list) else [],
                    )
                    
                    with open(pdf_path, "rb") as f:
                        st.download_button(
                            "⬇️ Download PDF Report",
                            data=f.read(),
                            file_name=f"SmartApply_Report_{datetime.now().strftime('%Y%m%d')}.pdf",
                            mime="application/pdf",
                            use_container_width=True,
                        )
                    st.success("✅ PDF generated successfully!")
                except Exception as e:
                    st.error(f"Error generating PDF: {str(e)}")


# =========================================================================
# FOOTER
# =========================================================================
st.markdown("---")
st.markdown("""
<div style='text-align:center; color:#555; font-size:0.8rem; padding: 1rem;'>
    <strong>SmartApply v1.0</strong> — Built with CrewAI + Google Gemini + Streamlit<br>
    AI-Powered Job Application Assistant | Lab CA Activity 1<br>
    <em>An Agentic AI System using Modern LLM-based Tools</em>
</div>
""", unsafe_allow_html=True)
