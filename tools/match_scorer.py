"""Match Scoring Tool - Computes category-wise resume-JD match scores."""

import json
import re
from crewai.tools import tool


# Common aliases so "node.js" matches "nodejs", "k8s" matches "kubernetes", etc.
_SKILL_ALIASES = {
    "node.js": "nodejs",
    "node js": "nodejs",
    "react.js": "react",
    "react js": "react",
    "vue.js": "vue",
    "angular.js": "angular",
    "k8s": "kubernetes",
    "tf": "tensorflow",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "cv": "computer vision",
    "ts": "typescript",
    "js": "javascript",
    "py": "python",
    "postgres": "postgresql",
    "mongo": "mongodb",
    "aws lambda": "aws",
    "gcp": "google cloud",
    "ci/cd": "cicd",
    "ci cd": "cicd",
    "rest api": "rest",
    "restful": "rest",
}


def _normalize_skill(skill: str) -> str:
    """Lowercase and apply alias mapping."""
    s = skill.strip().lower()
    return _SKILL_ALIASES.get(s, s)


def _normalize_skills(skills_iter) -> set:
    return {_normalize_skill(s) for s in skills_iter if s.strip()}


@tool("compute_match_score")
def compute_match_score(resume_skills: str, jd_skills: str, resume_text: str, jd_text: str) -> str:
    """
    Compute a detailed match score between resume and job description.
    Use this tool to calculate how well a resume matches a job description.
    Args:
        resume_skills: Comma-separated list of skills found in resume
        jd_skills: Comma-separated list of skills required in JD
        resume_text: Full resume text for contextual matching
        jd_text: Full JD text for contextual matching
    Returns:
        JSON string with detailed match scores and gap analysis
    """
    r_skills = _normalize_skills(resume_skills.split(','))
    j_skills = _normalize_skills(jd_skills.split(','))

    if not j_skills:
        return json.dumps({"error": "No JD skills provided"})

    # Skills match
    matched_skills = r_skills & j_skills
    missing_skills = j_skills - r_skills
    extra_skills = r_skills - j_skills
    skills_score = len(matched_skills) / len(j_skills) * 100

    # Keyword density in resume vs JD (uses normalized forms too)
    resume_lower = resume_text.lower()
    jd_lower = jd_text.lower()

    keyword_hits = sum(1 for skill in j_skills if skill in resume_lower)
    keyword_score = keyword_hits / len(j_skills) * 100

    # Experience level matching
    jd_exp = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)', jd_text, re.IGNORECASE)
    resume_exp = re.findall(r'(\d+)\+?\s*(?:years?|yrs?)', resume_text, re.IGNORECASE)

    exp_score = 70  # Neutral default when we can't determine years
    if jd_exp and resume_exp:
        jd_years = max(int(y) for y in jd_exp)
        resume_years = max(int(y) for y in resume_exp)
        if resume_years >= jd_years:
            exp_score = 100
        else:
            exp_score = max(30, int((resume_years / jd_years) * 100))

    # Education matching
    edu_keywords = [
        "bachelor", "master", "phd", "b.tech", "m.tech", "degree", "diploma",
        "b.e.", "m.e.", "bsc", "msc", "mba", "graduate", "engineering",
    ]
    jd_edu = [kw for kw in edu_keywords if kw in jd_lower]
    resume_edu = [kw for kw in edu_keywords if kw in resume_lower]

    if not jd_edu:
        edu_score = 100  # No specific requirement
    elif not resume_edu:
        edu_score = 30   # Requirement present but nothing found in resume
    else:
        edu_match = len(set(jd_edu) & set(resume_edu))
        # 60 baseline for having any education + up to 40 for keyword overlap
        edu_score = min(100, 60 + int((edu_match / len(jd_edu)) * 40))

    # Overall weighted score
    overall_score = int(
        skills_score * 0.40 +
        keyword_score * 0.20 +
        exp_score * 0.20 +
        edu_score * 0.20
    )

    ats_score = round(skills_score * 0.6 + keyword_score * 0.4, 1)

    result = {
        "overall_score": overall_score,
        "category_scores": {
            "skills_match": round(skills_score, 1),
            "keyword_relevance": round(keyword_score, 1),
            "experience_fit": round(exp_score, 1),
            "education_fit": round(edu_score, 1),
        },
        "matched_skills": sorted(matched_skills),
        "missing_skills": sorted(missing_skills),
        "extra_skills": sorted(extra_skills),
        "ats_analysis": {
            "ats_score": ats_score,
            "keyword_density": f"{keyword_hits}/{len(j_skills)} JD keywords found in resume",
            "ats_tips": [],
        },
    }

    # ATS tips
    tips = result["ats_analysis"]["ats_tips"]
    if missing_skills:
        tips.append(
            f"Add these missing keywords to pass ATS filters: {', '.join(list(missing_skills)[:10])}"
        )
    if skills_score < 60:
        tips.append(
            "Your resume matches less than 60% of required skills. Consider tailoring it for this role."
        )
    if keyword_score < 50:
        tips.append(
            "Low keyword density. Use exact phrases from the JD in your resume."
        )

    return json.dumps(result, indent=2)


@tool("generate_course_recommendations")
def generate_course_recommendations(missing_skills: str) -> str:
    """
    Generate free course recommendations for missing skills.
    Use this tool to suggest learning resources for skill gaps.
    Args:
        missing_skills: Comma-separated list of skills the candidate is missing
    Returns:
        JSON string with course recommendations for each skill
    """
    platform_map = {
        "python": {"platform": "Coursera", "course": "Python for Everybody (University of Michigan)", "url": "https://www.coursera.org/specializations/python", "type": "Free audit"},
        "java": {"platform": "MOOC.fi", "course": "Java Programming (University of Helsinki)", "url": "https://java-programming.mooc.fi/", "type": "Free"},
        "javascript": {"platform": "freeCodeCamp", "course": "JavaScript Algorithms and Data Structures", "url": "https://www.freecodecamp.org/learn/javascript-algorithms-and-data-structures/", "type": "Free"},
        "typescript": {"platform": "TypeScript Docs", "course": "TypeScript Handbook", "url": "https://www.typescriptlang.org/docs/", "type": "Free"},
        "react": {"platform": "React.dev", "course": "Official React Tutorial", "url": "https://react.dev/learn", "type": "Free"},
        "nodejs": {"platform": "Node.js Docs", "course": "Node.js Getting Started Guide", "url": "https://nodejs.org/en/learn/getting-started/introduction-to-nodejs", "type": "Free"},
        "docker": {"platform": "Docker", "course": "Docker Getting Started", "url": "https://docs.docker.com/get-started/", "type": "Free"},
        "kubernetes": {"platform": "KodeKloud", "course": "Kubernetes for Beginners", "url": "https://kodekloud.com/courses/kubernetes-for-the-absolute-beginners/", "type": "Free tier"},
        "aws": {"platform": "AWS", "course": "AWS Cloud Practitioner Essentials", "url": "https://aws.amazon.com/training/", "type": "Free"},
        "sql": {"platform": "Khan Academy", "course": "Intro to SQL", "url": "https://www.khanacademy.org/computing/computer-programming/sql", "type": "Free"},
        "machine learning": {"platform": "Coursera", "course": "Machine Learning (Andrew Ng)", "url": "https://www.coursera.org/learn/machine-learning", "type": "Free audit"},
        "deep learning": {"platform": "fast.ai", "course": "Practical Deep Learning", "url": "https://course.fast.ai/", "type": "Free"},
        "natural language processing": {"platform": "Hugging Face", "course": "NLP Course", "url": "https://huggingface.co/learn/nlp-course/", "type": "Free"},
        "git": {"platform": "GitHub", "course": "Git & GitHub Tutorial", "url": "https://docs.github.com/en/get-started", "type": "Free"},
        "linux": {"platform": "Linux Foundation", "course": "Introduction to Linux", "url": "https://training.linuxfoundation.org/training/introduction-to-linux/", "type": "Free"},
        "data analysis": {"platform": "Google", "course": "Google Data Analytics Certificate", "url": "https://www.coursera.org/professional-certificates/google-data-analytics", "type": "Free audit"},
        "agile": {"platform": "Atlassian", "course": "Agile Coach Certification Prep", "url": "https://www.atlassian.com/agile", "type": "Free"},
        "communication": {"platform": "Coursera", "course": "Improving Communication Skills", "url": "https://www.coursera.org/learn/wharton-communication-skills", "type": "Free audit"},
        "tensorflow": {"platform": "TensorFlow", "course": "TensorFlow Developer Certificate Prep", "url": "https://www.tensorflow.org/learn", "type": "Free"},
        "mongodb": {"platform": "MongoDB University", "course": "MongoDB Basics", "url": "https://learn.mongodb.com/", "type": "Free"},
        "postgresql": {"platform": "PostgreSQL Tutorial", "course": "PostgreSQL Tutorial for Beginners", "url": "https://www.postgresqltutorial.com/", "type": "Free"},
        "cicd": {"platform": "GitHub", "course": "GitHub Actions Quickstart", "url": "https://docs.github.com/en/actions/quickstart", "type": "Free"},
        "rest": {"platform": "MDN", "course": "HTTP & REST Guide", "url": "https://developer.mozilla.org/en-US/docs/Web/HTTP", "type": "Free"},
    }

    skills = [_normalize_skill(s) for s in missing_skills.split(',') if s.strip()]
    recommendations = []

    for skill in skills:
        if skill in platform_map:
            rec = platform_map[skill].copy()
            rec["skill"] = skill
        else:
            rec = {
                "skill": skill,
                "platform": "YouTube / freeCodeCamp",
                "course": f"Search for '{skill} tutorial for beginners'",
                "url": f"https://www.youtube.com/results?search_query={skill.replace(' ', '+')}+tutorial",
                "type": "Free",
            }
        recommendations.append(rec)

    return json.dumps(recommendations, indent=2)
