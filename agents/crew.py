"""SmartApply Agent Definitions - 3 specialized CrewAI agents for job application assistance."""

import os
import json
from crewai import Agent, Task, Crew, Process
from tools.resume_parser import parse_resume, extract_resume_sections
from tools.jd_analyzer import analyze_job_description
from tools.match_scorer import compute_match_score, generate_course_recommendations


def create_smartapply_crew(resume_path: str, resume_text: str, jd_text: str, gemini_api_key: str):
    """Create and return the SmartApply crew with all agents and tasks."""
    
    # Configure LLM
    os.environ["GEMINI_API_KEY"] = gemini_api_key
    
    llm_config = {
        "model": "gemini/gemini-2.5-flash",
        "api_key": gemini_api_key,
    }
    
    # =========================================================================
    # AGENT 1: Resume Analyzer
    # =========================================================================
    resume_analyzer = Agent(
        role="Senior Resume Analyst",
        goal="Thoroughly analyze the candidate's resume to extract all skills, experience, education, projects, and key strengths in a structured format.",
        backstory="""You are an expert HR analyst with 15 years of experience reviewing 
        resumes across tech, finance, and consulting industries. You have a keen eye for 
        identifying both explicit skills (listed directly) and implicit skills (demonstrated 
        through projects/experience). You structure information precisely for downstream analysis.""",
        tools=[parse_resume, extract_resume_sections],
        llm=llm_config,
        verbose=True,
        memory=False,
        allow_delegation=False,
    )
    
    # =========================================================================
    # AGENT 2: JD Matcher & Gap Analyst
    # =========================================================================
    jd_matcher = Agent(
        role="Job Fit Analyst & ATS Specialist",
        goal="Compare the resume against the job description, compute match scores, identify skill gaps, simulate ATS screening, and provide actionable resume improvement suggestions.",
        backstory="""You are a career strategist who has worked with 500+ candidates and 
        understands how Applicant Tracking Systems (ATS) work. You know exactly which keywords 
        matter, how to quantify fit, and what changes will maximize a candidate's chances. 
        You provide brutally honest but constructive feedback with specific rewrite suggestions.""",
        tools=[analyze_job_description, compute_match_score, generate_course_recommendations],
        llm=llm_config,
        verbose=True,
        memory=False,
        allow_delegation=False,
    )
    
    # =========================================================================
    # AGENT 3: Career Coach
    # =========================================================================
    career_coach = Agent(
        role="Career Coach & Interview Strategist",
        goal="Generate a tailored cover letter, specific resume rewrite suggestions, and mock interview questions with model answers based on the gap analysis.",
        backstory="""You are a career coach who has helped professionals land roles at top 
        companies. You write compelling cover letters that tell a story, not just repeat 
        the resume. You create interview questions that target exactly where the candidate 
        is weak, helping them prepare strategically. Your resume rewrite suggestions are 
        specific — you provide exact bullet point rewrites, not vague advice.""",
        tools=[],
        llm=llm_config,
        verbose=True,
        memory=False,
        allow_delegation=False,
    )
    
    # =========================================================================
    # TASKS
    # =========================================================================
    
    # Task 1: Parse and analyze resume
    task_analyze_resume = Task(
        description=f"""Analyze the following resume thoroughly.
        
        Resume file path: {resume_path}
        Resume text (if provided directly): 
        ---
        {resume_text[:3000] if resume_text else "Use the parse_resume tool with the file path above."}
        ---
        
        Steps:
        1. If a file path is provided, use parse_resume tool to extract text
        2. Use extract_resume_sections to structure the content
        3. Identify ALL skills (technical + soft), experience details, education, and projects
        4. List skills as a clean comma-separated list for downstream matching
        
        Be thorough — missing a skill means the match score will be inaccurate.""",
        expected_output="""A detailed structured analysis containing:
        1. Complete list of skills (comma-separated)
        2. Experience summary with years
        3. Education details
        4. Key projects/achievements
        5. Overall candidate profile summary""",
        agent=resume_analyzer,
    )
    
    # Task 2: Match and score
    task_match_score = Task(
        description=f"""Compare the analyzed resume against this job description and compute match scores.
        
        Job Description:
        ---
        {jd_text}
        ---
        
        Steps:
        1. Use analyze_job_description tool on the JD text above
        2. Extract the required skills from the JD
        3. Use compute_match_score tool with:
           - resume_skills: skills from the resume analysis (previous task)
           - jd_skills: skills extracted from JD
           - resume_text: the full resume text
           - jd_text: the full JD text
        4. Use generate_course_recommendations for any missing skills
        5. Provide specific, actionable resume improvement suggestions
        
        Be specific in your suggestions — say exactly what to add/change, not just "improve your skills section".""",
        expected_output="""A comprehensive match report containing:
        1. Overall match score (0-100)
        2. Category-wise scores (skills, keywords, experience, education)
        3. List of matched skills
        4. List of missing skills (gaps)
        5. ATS simulation results and tips
        6. Specific resume improvement suggestions (exact rewrites)
        7. Course recommendations for missing skills""",
        agent=jd_matcher,
        context=[task_analyze_resume],
    )
    
    # Task 3: Career coaching outputs
    task_career_coach = Task(
        description=f"""Based on the resume analysis and match scoring, generate three deliverables:
        
        Job Description for context:
        ---
        {jd_text[:2000]}
        ---
        
        DELIVERABLE 1 - TAILORED COVER LETTER:
        Write a professional, compelling cover letter that:
        - Addresses the specific role and company
        - Highlights the candidate's MATCHED skills prominently
        - Addresses gaps strategically (frames them as growth areas)
        - Tells a narrative, not just repeats the resume
        - Is 250-350 words
        
        DELIVERABLE 2 - RESUME REWRITE SUGGESTIONS:
        Provide 5-8 specific bullet point rewrites:
        - Show BEFORE (current) → AFTER (improved) format
        - Use action verbs and quantified achievements
        - Incorporate missing JD keywords naturally
        
        DELIVERABLE 3 - MOCK INTERVIEW QUESTIONS:
        Generate 8-10 interview questions:
        - 3 technical questions based on required skills
        - 3 behavioral questions relevant to the role
        - 2-3 questions targeting the candidate's weak areas (gaps)
        - Include brief model answer guidance for each""",
        expected_output="""Three clearly separated sections:
        
        ## COVER LETTER
        [Full tailored cover letter]
        
        ## RESUME REWRITE SUGGESTIONS
        [5-8 specific before/after rewrites]
        
        ## MOCK INTERVIEW QUESTIONS
        [8-10 questions with answer guidance]""",
        agent=career_coach,
        context=[task_analyze_resume, task_match_score],
    )
    
    # =========================================================================
    # CREW ASSEMBLY
    # =========================================================================
    crew = Crew(
        agents=[resume_analyzer, jd_matcher, career_coach],
        tasks=[task_analyze_resume, task_match_score, task_career_coach],
        process=Process.sequential,
        verbose=True,
        memory=False,
    )
    
    return crew
