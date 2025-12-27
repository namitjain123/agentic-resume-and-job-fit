from langchain_huggingface import HuggingFaceEmbeddings


def build_embeddings():
    """
    Build and return the embeddings model used for semantic matching.
    """
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
