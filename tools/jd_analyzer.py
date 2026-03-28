"""JD Analyzer Tool - Extracts and structures job description requirements."""

import json
import re
from crewai.tools import tool


_TECH_KEYWORDS = [
    "python", "java", "javascript", "typescript", "react", "angular", "vue",
    "node.js", "nodejs", "django", "flask", "fastapi", "spring", "docker", "kubernetes",
    "aws", "azure", "gcp", "sql", "nosql", "mongodb", "postgresql", "mysql",
    "git", "ci/cd", "cicd", "jenkins", "terraform", "linux", "rest", "graphql",
    "machine learning", "deep learning", "nlp", "computer vision", "tensorflow",
    "pytorch", "pandas", "numpy", "scikit-learn", "data analysis", "tableau",
    "power bi", "excel", "agile", "scrum", "jira", "confluence",
    "html", "css", "sass", "tailwind", "bootstrap", "figma", "sketch",
    "c++", "c#", ".net", "ruby", "go", "rust", "swift", "kotlin",
    "redis", "kafka", "rabbitmq", "elasticsearch", "spark", "hadoop",
    "microservices", "api", "oauth", "jwt", "security", "testing",
    "unit testing", "integration testing", "selenium", "cypress",
    "communication", "leadership", "teamwork", "problem solving",
    "project management", "analytical", "critical thinking",
]

# Phrases that typically precede "nice to have" skills
_NICE_TO_HAVE_MARKERS = re.compile(
    r'(?i)(nice[\s-]+to[\s-]+have|preferred|bonus|plus[\s:]+if|'
    r'advantage|desirable|optionally?|good[\s-]+to[\s-]+have)',
)


def _extract_section(text: str, header_pattern: str) -> str:
    """Extract content between a matched header and the next all-caps-ish header."""
    match = re.search(header_pattern, text, re.IGNORECASE)
    if not match:
        return ""
    start = match.end()
    # Stop at the next section header (line that is all-caps or title-cased standalone)
    next_header = re.search(r'\n[A-Z][A-Z\s]{3,}\n', text[start:])
    end = start + next_header.start() if next_header else len(text)
    return text[start:end].strip()


@tool("analyze_job_description")
def analyze_job_description(jd_text: str) -> str:
    """
    Analyze a job description and extract key requirements in structured format.
    Use this tool to break down a job description into its core components.
    Args:
        jd_text: Raw text of the job description
    Returns:
        JSON string with structured JD analysis
    """
    jd_lower = jd_text.lower()

    # ---- Required skills (skills in the main body) ----
    required_skills = [kw for kw in _TECH_KEYWORDS if kw in jd_lower]

    # ---- Nice-to-have skills ----
    # Find sentences/bullets after any "nice to have" marker
    nice_to_have_skills = []
    for m in _NICE_TO_HAVE_MARKERS.finditer(jd_text):
        # Grab the next ~300 chars after the marker
        snippet = jd_text[m.end(): m.end() + 300].lower()
        for kw in _TECH_KEYWORDS:
            if kw in snippet and kw not in nice_to_have_skills:
                nice_to_have_skills.append(kw)
        # Also remove nice-to-have hits from required list (they're optional)
        required_skills = [s for s in required_skills if s not in nice_to_have_skills]

    # ---- Experience requirements ----
    exp_pattern = r'(\d+\+?\s*(?:years?|yrs?)[\s\w]*?(?:experience|exp))'
    exp_matches = re.findall(exp_pattern, jd_text, re.IGNORECASE)
    experience_requirements = "; ".join(exp_matches) if exp_matches else ""

    # ---- Education requirements ----
    edu_keywords = [
        "bachelor", "master", "phd", "b.tech", "m.tech", "b.e.", "m.e.",
        "bsc", "msc", "mba", "degree", "diploma", "graduate",
    ]
    edu_found = [kw for kw in edu_keywords if kw in jd_lower]
    education_requirements = ", ".join(edu_found) if edu_found else ""

    # ---- Responsibilities ----
    resp_section = _extract_section(
        jd_text,
        r'(responsibilities|duties|what\s+you.ll\s+do|role\s+overview|key\s+responsibilities)',
    )
    if resp_section:
        bullets = re.split(r'\n|•|\u2022|-\s', resp_section)
        responsibilities = [b.strip() for b in bullets if len(b.strip()) > 10][:10]
    else:
        responsibilities = []

    # ---- Important domain keywords (phrases of 2-3 words, beyond skill list) ----
    # Extract noun phrases likely to be domain-specific terms
    domain_phrase_pattern = r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+){1,2})\b'
    domain_phrases = re.findall(domain_phrase_pattern, jd_text)
    # Deduplicate and limit
    seen = set()
    unique_phrases = []
    for p in domain_phrases:
        pl = p.lower()
        if pl not in seen and pl not in jd_lower[:20]:  # skip company/title words at start
            seen.add(pl)
            unique_phrases.append(p)
    important_keywords = unique_phrases[:20]

    analysis = {
        "raw_text": jd_text,
        "required_skills": required_skills,
        "nice_to_have": nice_to_have_skills,
        "experience_requirements": experience_requirements,
        "education_requirements": education_requirements,
        "responsibilities": responsibilities,
        "important_keywords": important_keywords,
        # Keep extracted_skills as alias for backward compat with match_scorer
        "extracted_skills": required_skills,
    }

    return json.dumps(analysis, indent=2)
