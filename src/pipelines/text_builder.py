import re
from typing import Any, Mapping

EMBEDDING_TEXT_VERSION = 1

PASSAGE_PREFIX = "passage: "
QUERY_PREFIX = "query: "

MIN_OVERVIEW_LENGTH = 20

# كلمات وقف شائعة لا تُميّز عنوانًا عن آخر عند المقارنة المعجمية.
STOPWORDS = frozenset(
    {
        "the", "a", "an", "of", "and", "or", "is", "in", "on", "to",
        "for", "with", "at", "by", "from", "vs",
    }
)


def tokenize(text: str) -> set[str]:
    """يُجزّئ النص إلى كلمات صغيرة (يتعامل مع الشرطات والترقيم واللغات غير اللاتينية)."""
    return set(re.findall(r"\w+", (text or "").lower()))


def significant_tokens(text: str) -> set[str]:
    """كلمات النص المعبّرة (بعد استبعاد كلمات الوقف الشائعة)."""
    return {token for token in tokenize(text) if token not in STOPWORDS}


def _clean(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()

def _join_genres(genres: Any) -> str:
    if not genres:
        return ""
    if isinstance(genres, str):
        return genres.strip()
    return ", ".join(str(g).strip() for g in genres if g)

def _join_keywords(keywords: Any) -> str:
    if not keywords:
        return ""
    names = []
    for keyword in keywords:
        name = keyword.get("name") if isinstance(keyword, Mapping) else keyword
        name = _clean(name)
        if name:
            names.append(name)
    return ", ".join(names)

def build_document_text(record: Mapping[str, Any]) -> str:
    parts: list[str] = []

    title = _clean(record.get("title"))
    original_title = _clean(record.get("original_title"))
    media_type = _clean(record.get("media_type"))

    if title:
        parts.append(f"Title: {title}")
    if original_title and original_title != title:
        parts.append(f"Original title: {original_title}")
    if media_type:
        parts.append(f"Type: {media_type}")

    genres = _join_genres(record.get("genres"))
    if genres:
        parts.append(f"Genres: {genres}")

    keywords = _join_keywords(record.get("keywords"))
    if keywords:
        parts.append(f"Keywords: {keywords}")

    overview = _clean(record.get("overview"))
    if len(overview) >= MIN_OVERVIEW_LENGTH:
        parts.append(f"Overview: {overview}")

    return "\n".join(parts)

def build_passage(record: Mapping[str, Any]) -> str:
    return PASSAGE_PREFIX + build_document_text(record)

def build_query_text(query: str) -> str:
    return QUERY_PREFIX + _clean(query)
