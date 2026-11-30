"""محرّك التوصيات: استرجاع الأعمال المشابهة من Qdrant باستخدام متجه العمل المختار.

لا نستخدم أي LLM هنا: التوصية تعتمد على تشابه المتجهات (retrieval) مع استبعاد
العمل المصدر وكل عمل من نفس السلسلة (كلمات العنوان المعبّرة المشتركة).
"""

import logging
from dataclasses import dataclass
from typing import Any

from config import load_settings
from database import get_client, make_point_id
from src.pipelines.text_builder import significant_tokens

logger = logging.getLogger(__name__)

DEFAULT_RECOMMENDATION_LIMIT = 4
CANDIDATE_MULTIPLIER = 5


@dataclass(frozen=True)
class Recommendation:
    """توصية واحدة: المعرّف الثابت + درجة التشابه + الحمولة الكاملة."""

    point_id: str
    score: float
    payload: dict[str, Any]


def is_same_series(title_a: str, title_b: str) -> bool:
    """هل العنوانان من نفس السلسلة (يتشاركان كلمة عنوان معبّرة)؟

    مثلًا «Godzilla: King of the Monsters» و«Godzilla vs. Kong» يشتركان في «godzilla».
    """
    return bool(significant_tokens(title_a) & significant_tokens(title_b))


def _get_source_point(media_type: str, tmdb_id: int):
    """يجلب نقطة العمل المصدر (مع متجهها) من Qdrant، أو None إن لم توجد."""
    records = get_client().retrieve(
        collection_name=load_settings().qdrant_collection,
        ids=[make_point_id(media_type, tmdb_id)],
        with_payload=True,
        with_vectors=True,
    )
    return records[0] if records else None


def recommend_similar(media_type: str,tmdb_id: int,limit: int = DEFAULT_RECOMMENDATION_LIMIT,) -> list[Recommendation]:
    """يُرجع أفضل `limit` عمل مشابه للعمل المختار، مع استبعاد المصدر ونفس السلسلة."""
    source = _get_source_point(media_type, tmdb_id)
    if source is None:
        logger.warning("source %s/%s not found in Qdrant", media_type, tmdb_id)
        return []

    source_title = (source.payload or {}).get("title", "")
    response = get_client().query_points(
        collection_name=load_settings().qdrant_collection,
        query=source.vector,
        limit=limit * CANDIDATE_MULTIPLIER + 1,  # +1 لتعويض العمل المصدر نفسه
        with_payload=True,
    )

    recommendations: list[Recommendation] = []
    for point in response.points:
        if str(point.id) == str(source.id):
            continue  # استبعاد العمل المصدر بمعرّفه الثابت
        payload = dict(point.payload or {})
        if is_same_series(source_title, payload.get("title", "")):
            continue  # استبعاد أي عمل من نفس السلسلة/الامتياز
        recommendations.append(
            Recommendation(
                point_id=str(point.id),
                score=float(point.score),
                payload=payload,
            )
        )
        if len(recommendations) >= limit:
            break

    return recommendations
