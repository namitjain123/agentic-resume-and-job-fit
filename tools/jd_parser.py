from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

JD_PARSER_SYSTEM = """
You are a job description parser.

Extract the following fields from the job description text:

Return VALID JSON with exactly these keys:
- role_title: string
- seniority: one of ["intern", "graduate", "junior", "mid", "senior", "unknown"]
- required_skills: list of strings (must-have)
- preferred_skills: list of strings (nice-to-have)
- responsibilities: list of short bullet strings

Rules:
- Output JSON only. No extra text.
- Skills should be concise (e.g., "Python", "SQL", "PyTorch", "AWS", "Docker", "System Design").
- If a field is not present, use "unknown" or an empty list.
"""

def parse_job_description(llm, jd_text: str) -> Dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", JD_PARSER_SYSTEM),
        ("human", "{jd_text}")
    ])

    parser = JsonOutputParser()
    chain = prompt | llm | parser

    return chain.invoke({"jd_text": jd_text})

def parse_jd_text(llm, jd_text: str) -> Dict[str, Any]:
    return parse_job_description(llm, jd_text)

