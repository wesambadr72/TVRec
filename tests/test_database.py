from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
)

from config import EMBEDDING_DIM, load_settings
from database import ensure_collection, get_client, make_point_id

TEST_TMDB_ID = 999001


def _vector(seed: float) -> list[float]:
    return [seed] * EMBEDDING_DIM


def _payload(title: str, media_type: str) -> dict:
    return {
        "tmdb_id": TEST_TMDB_ID,
        "media_type": media_type,
        "title": title,
        "original_language": "en",
        "genres": ["Drama"],
        "embedding_text_version": 1,
    }


def _our_filter(media_type: str) -> Filter:
    return Filter(
        must=[
            FieldCondition(key="media_type", match=MatchValue(value=media_type)),
            FieldCondition(key="tmdb_id", match=MatchValue(value=TEST_TMDB_ID)),
        ]
    )


def test_make_point_id_is_stable_and_namespaced():
    assert make_point_id("movie", 550) == make_point_id("movie", 550)
    assert make_point_id("movie", 550) != make_point_id("tv", 550)


def test_collection_has_expected_vector_config():
    ensure_collection()
    info = get_client().get_collection(load_settings().qdrant_collection)
    vectors = info.config.params.vectors
    assert vectors.size == EMBEDDING_DIM
    assert vectors.distance == Distance.COSINE


def test_upsert_retrieve_filter_update_delete():
    ensure_collection()
    client = get_client()
    collection = load_settings().qdrant_collection

    movie_id = make_point_id("movie", TEST_TMDB_ID)
    tv_id = make_point_id("tv", TEST_TMDB_ID)

    try:
        # إدراج سجلّين بنفس tmdb_id ونوعين مختلفين (لا تصادم)
        client.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=movie_id,
                    vector=_vector(0.01),
                    payload=_payload("Test Movie", "movie"),
                ),
                PointStruct(
                    id=tv_id,
                    vector=_vector(0.02),
                    payload=_payload("Test Show", "tv"),
                ),
            ],
        )

        # الاسترجاع بالمعرّف
        records = client.retrieve(collection_name=collection, ids=[movie_id])
        assert len(records) == 1
        assert records[0].payload["title"] == "Test Movie"

        # الفلترة المركّبة: (media_type=movie) و (tmdb_id=TEST_TMDB_ID)
        points, _ = client.scroll(
            collection_name=collection,
            scroll_filter=_our_filter("movie"),
            limit=100,
        )
        ids = {point.id for point in points}
        assert movie_id in ids
        assert tv_id not in ids

        # التحديث لنفس المعرّف لا ينشئ نقطة مكررة
        client.upsert(
            collection_name=collection,
            points=[
                PointStruct(
                    id=movie_id,
                    vector=_vector(0.03),
                    payload=_payload("Test Movie Updated", "movie"),
                )
            ],
        )
        records = client.retrieve(collection_name=collection, ids=[movie_id, tv_id])
        assert len(records) == 2
        updated = client.retrieve(collection_name=collection, ids=[movie_id])
        assert updated[0].payload["title"] == "Test Movie Updated"

        # الحذف
        client.delete(collection_name=collection, points_selector=[movie_id, tv_id])
        assert client.retrieve(collection_name=collection, ids=[movie_id, tv_id]) == []
    finally:
        client.delete(collection_name=collection, points_selector=[movie_id, tv_id])
