"""البحث الدلالي وحلّ العناوين: من Qdrant، مع جلب TMDB عند غياب العمل."""

import logging
from dataclasses import dataclass, field
from typing import Any

from config import load_settings
from database import get_client
from src.pipelines.text_builder import build_query_text, significant_tokens, tokenize
from src.services.embeddings import embed_query
from src.services.tmdb import search_multi

logger = logging.getLogger(__name__)

DEFAULT_SEARCH_LIMIT = 10
# الاستعلام الذي لا يتجاوز هذا العدد من الكلمات يُعامَل كاسم عمل (يتطلّب تأكيدًا معجميًّا).
MAX_NAME_QUERY_WORDS = 4


@dataclass(frozen=True)
class TitleMatch:
    """نتيجة واحدة من Qdrant: المعرّف الثابت + درجة التشابه + الحمولة الكاملة."""

    point_id: str
    score: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class SearchOutcome:
    """نتيجة حلّ الاستعلام: نتائج Qdrant، أو مرشّحي TMDB، أو خطأ."""

    source: str  # "qdrant" | "tmdb" | "error"
    matches: list[TitleMatch] = field(default_factory=list)
    tmdb_candidates: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def search_titles(
    query: str,
    limit: int = DEFAULT_SEARCH_LIMIT,
    score_threshold: float | None = None,
) -> list[TitleMatch]:
    """بحث دلالي باسم أو وصف: يضمّن بـ`query:` ثم يستعلم Qdrant بالمتجه."""
    query = (query or "").strip()
    if not query:
        return []

    vector = embed_query(build_query_text(query))
    response = get_client().query_points(
        collection_name=load_settings().qdrant_collection,
        query=vector,
        limit=limit,
        with_payload=True,
        score_threshold=score_threshold,
    )
    return [
        TitleMatch(
            point_id=str(point.id),
            score=float(point.score),
            payload=dict(point.payload or {}),
        )
        for point in response.points
    ]


def find_tmdb_candidates(
    query: str, limit: int = DEFAULT_SEARCH_LIMIT
) -> list[dict[str, Any]]:
    """يجلب مرشّحين من TMDB بالاسم (TMDB لا يفهم الوصف) لإضافتهم عند غياب العمل."""
    query = (query or "").strip()
    if not query:
        return []

    candidates: list[dict[str, Any]] = []
    for raw in search_multi(query).get("results", []):
        media_type = raw.get("media_type")
        if media_type not in ("movie", "tv"):
            continue  # تجاهل الأشخاص (person) — الكتالوج أفلام ومسلسلات فقط
        candidates.append(
            {
                "tmdb_id": int(raw["id"]),
                "media_type": media_type,
                "title": (raw.get("title") or raw.get("name") or "").strip(),
                "overview": raw.get("overview") or "",
                "release_date": raw.get("release_date") or raw.get("first_air_date") or "",
                "poster_path": raw.get("poster_path") or "",
            }
        )
        if len(candidates) >= limit:
            break
    return candidates


def _looks_like_name(query: str) -> bool:
    """الاستعلام القصير يُعامَل كاسم عمل لا كوصف."""
    return len(query.split()) <= MAX_NAME_QUERY_WORDS


def _has_lexical_overlap(query: str, title: str) -> bool:
    """تأكيد الاسم: كل كلمات الاستعلام المعبّرة يجب أن تظهر في العنوان.

    يمنع مطابقة كلمة شائعة وحدها (مثل «black» في «Orange Is the New Black»).
    """
    query_tokens = significant_tokens(query)
    if not query_tokens:
        return False
    return query_tokens <= tokenize(title)


def resolve_query(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> SearchOutcome:
    """يحلّ استعلام المستخدم: نتائج Qdrant إن وُجدت، وإلا مرشّحو TMDB للإضافة.

    الأسماء (استعلامات قصيرة) تتطلّب تأكيدًا معجميًّا لأن تشابه e5 مرتفع دائمًا،
    أما الأوصاف (استعلامات طويلة) فتُحكم دلاليًّا بلا عتبة.
    """
    query = (query or "").strip()
    if not query:
        return SearchOutcome(source="error", error="empty query")
    try:
        matches = search_titles(query, limit=limit)
        if matches and not _looks_like_name(query):
            logger.info("search source=qdrant query=%r matches=%d", query, len(matches))
            return SearchOutcome(source="qdrant", matches=matches)
        if matches:
            confirmed = [
                match
                for match in matches
                if _has_lexical_overlap(query, match.payload.get("title", ""))
            ]
            if confirmed:
                logger.info(
                    "search source=qdrant query=%r matches=%d (lexical)",
                    query,
                    len(confirmed),
                )
                return SearchOutcome(source="qdrant", matches=confirmed)
        candidates = find_tmdb_candidates(query, limit)
        logger.info("search source=tmdb query=%r candidates=%d", query, len(candidates))
        return SearchOutcome(source="tmdb", tmdb_candidates=candidates)
    except Exception as exc:  # حدود التطبيق: نُعيد خطأ مفهومًا للواجهة بدل الانهيار
        logger.warning("resolve_query failed for %r: %s", query, exc)
        return SearchOutcome(source="error", error=str(exc))
