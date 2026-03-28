"""Resume Parser Tool - Extracts structured information from resumes."""

import json
import re
import pdfplumber
from crewai.tools import tool


def extract_text_from_file(file_path: str) -> str:
    """
    Shared helper: extract plain text from PDF, DOCX, or TXT files.
    Returns extracted text or an error string starting with 'Error:'.
    """
    lower = file_path.lower()
    try:
        if lower.endswith('.pdf'):
            text = ""
            with pdfplumber.open(file_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            if not text.strip():
                return "Error: Could not extract text from PDF. The file may be scanned/image-based."
            return text.strip()

        elif lower.endswith('.docx'):
            try:
                from docx import Document
            except ImportError:
                return "Error: python-docx not installed. Run: pip install python-docx"
            doc = Document(file_path)
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            if not paragraphs:
                return "Error: No text found in DOCX file."
            return "\n".join(paragraphs)

        else:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                return f.read().strip()

    except Exception as e:
        return f"Error parsing file: {str(e)}"


@tool("parse_resume")
def parse_resume(file_path: str) -> str:
    """
    Parse a resume file (PDF, DOCX, or TXT) and extract raw text content.
    Use this tool when you need to read and extract text from a resume file.
    Args:
        file_path: Path to the resume file (PDF, DOCX, or TXT)
    Returns:
        Extracted text content from the resume
    """
    return extract_text_from_file(file_path)


@tool("extract_resume_sections")
def extract_resume_sections(resume_text: str) -> str:
    """
    Extract and structure key sections from resume text into a JSON format.
    Use this tool after parsing the resume to organize information into sections.
    Args:
        resume_text: Raw text content from a resume
    Returns:
        JSON string with structured resume sections
    """
    sections = {
        "contact_info": "",
        "summary": "",
        "skills": [],
        "experience": [],
        "education": [],
        "certifications": [],
        "projects": [],
        "raw_text": resume_text,
    }

    # Section header anchors — order matters for slicing
    section_patterns = {
        "summary": r'(?i)(summary|objective|profile|about\s+me)\s*[:\-]?\s*\n(.*?)(?=\n\s*[A-Z][A-Z\s]{2,})',
        "skills": r'(?i)(skills?|technical\s+skills?|competencies|technologies|tech\s+stack)\s*[:\-]?\s*\n(.*?)(?=\n\s*[A-Z][A-Z\s]{2,})',
        "experience": r'(?i)(experience|work\s+experience|employment|professional\s+experience)\s*[:\-]?\s*\n(.*?)(?=\n\s*(?:education|skills?|certif|project|volunteer|$))',
        "education": r'(?i)(education|academic|qualification|academics?)\s*[:\-]?\s*\n(.*?)(?=\n\s*(?:skills?|certif|project|experienc|volunteer|$))',
        "certifications": r'(?i)(certifications?|licenses?|credentials?)\s*[:\-]?\s*\n(.*?)(?=\n\s*[A-Z][A-Z\s]{2,})',
        "projects": r'(?i)(projects?|portfolio|personal\s+projects?|key\s+projects?)\s*[:\-]?\s*\n(.*?)(?=\n\s*[A-Z][A-Z\s]{2,})',
    }

    for section, pattern in section_patterns.items():
        match = re.search(pattern, resume_text, re.DOTALL | re.IGNORECASE)
        if match:
            content = match.group(2).strip()
            if section == "skills":
                skills = re.split(r'[,\n•·|\u2022\u2013\-]', content)
                sections[section] = [s.strip() for s in skills if len(s.strip()) > 1]
            elif section == "experience":
                # Return as list of job blocks split by blank lines or dated entries
                jobs = re.split(r'\n{2,}', content)
                sections[section] = [j.strip() for j in jobs if j.strip()]
            else:
                sections[section] = content

    return json.dumps(sections, indent=2)
