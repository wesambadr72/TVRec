from config import load_settings
from database import ensure_collection, get_client, make_point_id
from src.pipelines.ingestion import build_points, normalize_details, upsert_points
from src.pipelines.text_builder import build_passage
from src.services import search as search_module
from src.services.embeddings import embed_passages
from src.services.search import (
    TitleMatch,
    find_tmdb_candidates,
    resolve_query,
    search_titles,
)

TEST_TMDB_ID = 999003


def _fake_details() -> dict:
    return {
        "id": TEST_TMDB_ID,
        "title": "Semantic Search Test Title",
        "original_title": "Semantic Search Test Title",
        "overview": "A test movie used to verify semantic search behaviour end to end.",
        "genres": [{"id": 18, "name": "Drama"}],
        "release_date": "2024-01-01",
        "vote_average": 7.0,
        "vote_count": 10,
        "original_language": "en",
        "poster_path": "/x.jpg",
    }


def test_find_tmdb_candidates_keeps_only_movies_and_tv(monkeypatch):
    monkeypatch.setattr(
        search_module,
        "search_multi",
        lambda query, page=1: {
            "results": [
                {"id": 1, "media_type": "movie", "title": "A"},
                {"id": 2, "media_type": "tv", "name": "B"},
                {"id": 3, "media_type": "person", "name": "C"},
            ]
        },
    )
    candidates = find_tmdb_candidates("anything")
    assert [c["media_type"] for c in candidates] == ["movie", "tv"]
    assert candidates[1]["title"] == "B"


def test_resolve_query_falls_back_to_tmdb(monkeypatch):
    monkeypatch.setattr(search_module, "search_titles", lambda *a, **k: [])
    monkeypatch.setattr(
        search_module, "find_tmdb_candidates", lambda *a, **k: [{"tmdb_id": 5}]
    )
    outcome = resolve_query("some title")
    assert outcome.source == "tmdb"
    assert outcome.tmdb_candidates == [{"tmdb_id": 5}]


def test_resolve_query_handles_error(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(search_module, "search_titles", boom)
    outcome = resolve_query("some title")
    assert outcome.source == "error"
    assert "qdrant down" in outcome.error


def test_search_titles_end_to_end():
    ensure_collection()
    client = get_client()
    collection = load_settings().qdrant_collection

    record = normalize_details(_fake_details(), "movie")
    vector = embed_passages([build_passage(record)])[0]
    point_id = make_point_id(record["media_type"], record["tmdb_id"])

    try:
        upsert_points(build_points([record], [vector]))

        matches = search_titles(record["title"], limit=10)
        ids = [match.point_id for match in matches]
        assert point_id in ids
        assert all(isinstance(match.score, float) for match in matches)
    finally:
        client.delete(collection_name=collection, points_selector=[point_id])


def test_resolve_query_name_without_lexical_match_falls_back(monkeypatch):
    monkeypatch.setattr(
        search_module,
        "search_titles",
        lambda *a, **k: [TitleMatch(point_id="x", score=0.81, payload={"title": "The Crow"})],
    )
    monkeypatch.setattr(
        search_module, "find_tmdb_candidates", lambda *a, **k: [{"tmdb_id": 9}]
    )
    outcome = resolve_query("black clover")
    assert outcome.source == "tmdb"


def test_resolve_query_common_word_alone_does_not_confirm(monkeypatch):
    monkeypatch.setattr(
        search_module,
        "search_titles",
        lambda *a, **k: [
            TitleMatch(
                point_id="a",
                score=0.81,
                payload={"title": "Orange Is the New Black"},
            )
        ],
    )
    monkeypatch.setattr(
        search_module, "find_tmdb_candidates", lambda *a, **k: [{"tmdb_id": 9}]
    )
    outcome = resolve_query("black clover")
    assert outcome.source == "tmdb"


def test_resolve_query_name_with_lexical_match_stays_qdrant(monkeypatch):
    monkeypatch.setattr(
        search_module,
        "search_titles",
        lambda *a, **k: [
            TitleMatch(
                point_id="a",
                score=0.86,
                payload={"title": "Godzilla: King of the Monsters"},
            ),
            TitleMatch(point_id="b", score=0.82, payload={"title": "Gotham"}),
        ],
    )
    outcome = resolve_query("godzilla")
    assert outcome.source == "qdrant"
    assert [m.payload["title"] for m in outcome.matches] == [
        "Godzilla: King of the Monsters"
    ]
