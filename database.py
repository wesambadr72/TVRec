from functools import lru_cache
from uuid import NAMESPACE_URL, uuid5

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, VectorParams

from config import EMBEDDING_DIM, load_settings

# حقول الحمولة التي نحتاج فهرستها لدعم الفلترة (النوع، اللغة، التصنيفات، المعرّف)
INDEXED_FIELDS: dict[str, PayloadSchemaType] = {
    "media_type": PayloadSchemaType.KEYWORD,
    "original_language": PayloadSchemaType.KEYWORD,
    "genres": PayloadSchemaType.KEYWORD,
    "tmdb_id": PayloadSchemaType.INTEGER,
}


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """عميل Qdrant مشترك واحد لكل التطبيق."""
    settings = load_settings()
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)


def make_point_id(media_type: str, tmdb_id: int) -> str:
    """ID من النوع والمعرّف، لأن أفلام ومسلسلات TMDB مساحتان منفصلتان."""
    return str(uuid5(NAMESPACE_URL, f"tmdb:{media_type}:{tmdb_id}"))


def ensure_collection() -> None:
    """ينشئ collection (384/cosine) إن لم تكن موجودة."""
    settings = load_settings()
    client = get_client()
    if not client.collection_exists(settings.qdrant_collection):
        client.create_collection(
            collection_name=settings.qdrant_collection,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
    for field_name, field_schema in INDEXED_FIELDS.items():
        client.create_payload_index(
            collection_name=settings.qdrant_collection,
            field_name=field_name,
            field_schema=field_schema,
        )


def get_vector_store() -> QdrantVectorStore:
    """متجر متجهات LangChain المرتبط بالعميل والمجموعة المشتركين."""
    from src.services.embeddings import get_embeddings

    settings = load_settings()
    return QdrantVectorStore(
        client=get_client(),
        collection_name=settings.qdrant_collection,
        embedding=get_embeddings(),
    )
