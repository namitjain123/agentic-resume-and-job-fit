# utils/pdf_loader.py

import tempfile
from langchain_community.document_loaders import PyPDFLoader


def load_pdf_text(uploaded_file) -> str:
    """
    Takes a Streamlit UploadedFile, writes it to a temporary file,
    then loads and returns the full text.
    """

    # 1️⃣ Write uploaded PDF to a temporary file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        tmp_path = tmp_file.name

    # 2️⃣ Load PDF using LangChain loader
    loader = PyPDFLoader(tmp_path)
    docs = loader.load()

    # 3️⃣ Combine all pages into a single string
    full_text = "\n".join(doc.page_content for doc in docs)

    return full_text
