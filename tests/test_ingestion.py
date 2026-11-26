from qdrant_client.models import FieldCondition, Filter, MatchValue

from config import EMBEDDING_DIM, load_settings
from database import ensure_collection, get_client
from src.pipelines.ingestion import build_points, normalize_record, upsert_points

TEST_TMDB_ID = 999002


def _raw_movie() -> dict:
    return {
        "id": TEST_TMDB_ID,
        "title": "Test Movie",
        "original_title": "Test Movie Original",
        "overview": "A sufficiently long overview used to build the embedding text.",
        "genre_ids": [18, 878],
        "release_date": "2024-05-01",
        "vote_average": 7.5,
        "vote_count": 123,
        "original_language": "en",
        "poster_path": "/test.jpg",
        "popularity": 10.0,
    }


def _genre_map() -> dict[int, str]:
    return {18: "Drama", 878: "Science Fiction"}


def test_normalize_movie_record():
    record = normalize_record(_raw_movie(), "movie", _genre_map())
    assert set(record) == {
        "tmdb_id",
        "media_type",
        "title",
        "original_title",
        "overview",
        "genres",
        "release_date",
        "vote_average",
        "vote_count",
        "original_language",
        "poster_path",
        "embedding_text_version",
    }
    assert record["tmdb_id"] == TEST_TMDB_ID
    assert record["media_type"] == "movie"
    assert record["title"] == "Test Movie"
    assert record["original_title"] == "Test Movie Original"
    assert record["release_date"] == "2024-05-01"
    assert record["genres"] == ["Drama", "Science Fiction"]
    assert record["vote_average"] == 7.5
    assert record["vote_count"] == 123
    assert record["original_language"] == "en"
    assert record["poster_path"] == "/test.jpg"
    assert record["embedding_text_version"] == 1


def test_normalize_tv_record_uses_tv_fields():
    raw = {
        "id": TEST_TMDB_ID,
        "name": "Test Show",
        "original_name": "Test Show Original",
        "overview": "",
        "genre_ids": [16],
        "first_air_date": "2023-01-01",
        "vote_average": 8.1,
        "vote_count": 50,
        "original_language": "ar",
        "poster_path": None,
    }
    record = normalize_record(raw, "tv", {16: "Animation"})
    assert record["media_type"] == "tv"
    assert record["title"] == "Test Show"
    assert record["original_title"] == "Test Show Original"
    assert record["release_date"] == "2023-01-01"
    assert record["genres"] == ["Animation"]
    assert record["overview"] == ""
    assert record["poster_path"] == ""
    assert record["original_language"] == "ar"


def test_upsert_is_idempotent():
    ensure_collection()
    client = get_client()
    collection = load_settings().qdrant_collection

    record = normalize_record(_raw_movie(), "movie", _genre_map())
    points = build_points([record], [[0.01] * EMBEDDING_DIM])
    point_id = points[0].id

    try:
        # تشغيلان متتاليان: الثاني يحدّث نفس النقطة ولا يكرّرها
        upsert_points(points)
        upsert_points(points)

        our_filter = Filter(
            must=[FieldCondition(key="tmdb_id", match=MatchValue(value=TEST_TMDB_ID))]
        )
        count = client.count(collection_name=collection, count_filter=our_filter).count
        assert count == 1

        stored = client.retrieve(collection_name=collection, ids=[point_id])
        assert stored[0].payload["title"] == "Test Movie"
        assert stored[0].payload["media_type"] == "movie"
    finally:
        client.delete(collection_name=collection, points_selector=[point_id])
