"""خط أنابيب الإدخال: TMDB -> تطبيع -> بناء نص -> تضمين دفعي -> Qdrant."""

import json
import logging
from pathlib import Path
from typing import Any

from qdrant_client.models import PointStruct

from config import load_settings
from database import ensure_collection, get_client, make_point_id
from src.pipelines.text_builder import EMBEDDING_TEXT_VERSION, build_passage
from src.services.embeddings import embed_passages
from src.services.tmdb import discover_page, get_details, get_genre_map

logger = logging.getLogger(__name__)

MEDIA_TYPES = ("movie", "tv")
TARGET_LANGUAGES = ("en", "ar")
DEFAULT_TOTAL_TARGET = 1000
BATCH_SIZE = 64
MAX_PAGES_PER_LANGUAGE = 25

CHECKPOINT_PATH = Path(".ingestion_checkpoint.json")


def _build_payload(
    media_type: str,raw: dict[str, Any],*,title: str | None,original_title: str | None,release_date: str | None,genres: list[str],
) -> dict[str, Any]:
    """الحمولة الموحّدة (12 حقلًا) التي تُخزَّن في Qdrant، بغضّ النظر عن مسار الإدخال."""
    return {
        "tmdb_id": int(raw["id"]),
        "media_type": media_type,
        "title": (title or "").strip(),
        "original_title": (original_title or "").strip(),
        "overview": raw.get("overview") or "",
        "genres": genres,
        "release_date": release_date or "",
        "vote_average": float(raw.get("vote_average") or 0.0),
        "vote_count": int(raw.get("vote_count") or 0),
        "original_language": raw.get("original_language") or "",
        "poster_path": raw.get("poster_path") or "",
        "embedding_text_version": EMBEDDING_TEXT_VERSION,
    }


def normalize_record(
    raw: dict[str, Any], media_type: str, genre_map: dict[int, str]
) -> dict[str, Any]:
    """يحوّل سجل discover خام إلى حمولة مطابقة للمخطط (12 حقلًا) وبأنواع ثابتة."""
    is_movie = media_type == "movie"
    genres = [genre_map[gid] for gid in (raw.get("genre_ids") or []) if gid in genre_map]
    return _build_payload(
        media_type,
        raw,
        title=raw.get("title") if is_movie else raw.get("name"),
        original_title=raw.get("original_title") if is_movie else raw.get("original_name"),
        release_date=raw.get("release_date") if is_movie else raw.get("first_air_date"),
        genres=genres,
    )


def normalize_details(raw: dict[str, Any], media_type: str) -> dict[str, Any]:
    """يطبّع تفاصيل عمل واحد (get_details) إلى نفس حمولة الإدخال الجماعي."""
    is_movie = media_type == "movie"
    genres = [genre["name"] for genre in (raw.get("genres") or []) if genre.get("name")]
    return _build_payload(
        media_type,
        raw,
        title=raw.get("title") if is_movie else raw.get("name"),
        original_title=raw.get("original_title") if is_movie else raw.get("original_name"),
        release_date=raw.get("release_date") if is_movie else raw.get("first_air_date"),
        genres=genres,
    )


def collect_records(media_type: str, target: int) -> list[dict[str, Any]]:
    """يجمع أعلى `target` عملًا بالشعبية من اللغات المحددة بلا تكرار، ثم يطبّعها."""
    genre_map = get_genre_map(media_type)
    by_id: dict[int, dict[str, Any]] = {}

    for language in TARGET_LANGUAGES:
        collected = 0
        for page in range(1, MAX_PAGES_PER_LANGUAGE + 1):
            data = discover_page(media_type, page, language)
            results = data.get("results", [])
            if not results:
                break
            for raw in results:
                if raw["id"] not in by_id:
                    by_id[raw["id"]] = raw
                    collected += 1
            if collected >= target or page >= int(data.get("total_pages", 1)):
                break

    ranked = sorted(by_id.values(), key=lambda r: r.get("popularity", 0), reverse=True)
    records = [normalize_record(raw, media_type, genre_map) for raw in ranked[:target]]
    logger.info("collected %d %s records", len(records), media_type)
    return records


def build_points(
    records: list[dict[str, Any]], vectors: list[list[float]]
) -> list[PointStruct]:
    """يبني نقاطًا بمعرّفات ثابتة (نوع + معرّف) وحمولة مسطّحة."""
    return [
        PointStruct(
            id=make_point_id(record["media_type"], record["tmdb_id"]),
            vector=vector,
            payload=record,
        )
        for record, vector in zip(records, vectors)
    ]


def upsert_points(points: list[PointStruct]) -> int:
    """إدراج دفعي؛ المعرّفات الثابتة تجعل التشغيل المتكرر تحديثًا لا تكرارًا."""
    client = get_client()
    collection = load_settings().qdrant_collection
    for start in range(0, len(points), BATCH_SIZE):
        client.upsert(collection_name=collection, points=points[start : start + BATCH_SIZE])
    return len(points)


def ingest_media_type(media_type: str, target: int) -> int:
    """يطبّع ويضمّن ويدرج نوعًا واحدًا، مع تضمين على دفعات."""
    records = collect_records(media_type, target)
    if not records:
        return 0
    texts = [build_passage(record) for record in records]
    vectors: list[list[float]] = []
    for start in range(0, len(texts), BATCH_SIZE):
        vectors.extend(embed_passages(texts[start : start + BATCH_SIZE]))
    return upsert_points(build_points(records, vectors))


def ingest_title(media_type: str, tmdb_id: int) -> dict[str, Any]:
    """الإضافة الفورية: يجلب عملًا واحدًا من TMDB ويضمّنه ويدرجه (idempotent)."""
    raw = get_details(media_type, tmdb_id)
    record = normalize_details(raw, media_type)
    vector = embed_passages([build_passage(record)])[0]
    upsert_points(build_points([record], [vector]))
    logger.info("ingested %s %s on demand", media_type, tmdb_id)
    return record


def load_checkpoint() -> dict[str, Any]:
    if CHECKPOINT_PATH.exists():
        return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    return {}


def save_checkpoint(state: dict[str, Any]) -> None:
    CHECKPOINT_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_ingestion(
    total_target: int = DEFAULT_TOTAL_TARGET, force: bool = False
) -> dict[str, Any]:
    """يشغّل الإدخال للأفلام والمسلسلات؛ checkpoint يسمح بالاستئناف وتخطي المكتمل."""
    ensure_collection()
    state = load_checkpoint()
    per_type = max(1, total_target // len(MEDIA_TYPES))

    for media_type in MEDIA_TYPES:
        if state.get(media_type, {}).get("done") and not force:
            logger.info("skipping %s (checkpoint says done)", media_type)
            continue
        count = ingest_media_type(media_type, per_type)
        state[media_type] = {"done": True, "count": count}
        save_checkpoint(state)

    return state


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    print(run_ingestion())
