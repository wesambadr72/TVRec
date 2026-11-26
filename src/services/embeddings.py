from functools import lru_cache

from langchain_huggingface import HuggingFaceEmbeddings

from config import EMBEDDING_DIM, EMBEDDING_MODEL_NAME


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def verify_embedding_dim() -> int:
    dim = len(get_embeddings().embed_query("dimension check"))
    if dim != EMBEDDING_DIM:
        raise RuntimeError(
            f"Embedding dimension mismatch: model returns {dim}, expected {EMBEDDING_DIM}."
        )
    return dim


def embed_passages(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    return get_embeddings().embed_documents(texts)


def embed_query(text: str) -> list[float]:
    return get_embeddings().embed_query(text)
