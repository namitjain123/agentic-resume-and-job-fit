# llm/groq.py

from langchain_groq import ChatGroq


def get_groq_llm(api_key: str):
    return ChatGroq(
        groq_api_key=api_key,
        model_name="openai/gpt-oss-120b"
    )
