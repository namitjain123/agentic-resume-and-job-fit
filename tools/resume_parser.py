from typing import Dict, Any
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

RESUME_PARSER_SYSTEM = """
You are a resume parser.

Extract the following fields from the resume text:
- skills: list of technical skills
- experience_years: total years of professional experience (estimate if needed)
- domains: areas of work (e.g. Machine Learning, Data Science, Backend, etc.)

Rules:
- Return VALID JSON only
- Do not add explanations
- If something is unclear, make a reasonable estimate
"""

def parse_resume_text(llm, resume_text: str) -> Dict[str, Any]:
    prompt = ChatPromptTemplate.from_messages([
        ("system", RESUME_PARSER_SYSTEM),
        ("human", "{resume_text}")
    ])

    parser = JsonOutputParser()

    chain = prompt | llm | parser

    return chain.invoke({"resume_text": resume_text})


