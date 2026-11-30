"""عميل موحّد لـ TMDB: جلسة مشتركة مع مهلة وإعادة محاولة، ونقاط النهاية المطلوبة."""

import logging
from functools import lru_cache
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import load_settings

logger = logging.getLogger(__name__)

TMDB_BASE_URL = "https://api.themoviedb.org/3"
REQUEST_TIMEOUT = 15
MAX_RETRIES = 3
BACKOFF_FACTOR = 0.5
RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
DETAILS_APPEND = "keywords,external_ids"


@lru_cache(maxsize=1)
def get_session() -> requests.Session:
    """جلسة HTTP مشتركة مع إعادة محاولة تلقائية (backoff) للأخطاء العابرة."""
    settings = load_settings()
    session = requests.Session()
    session.headers.update(
        {
            "accept": "application/json",
            "Authorization": f"Bearer {settings.tmdb_read_api_key}",
        }
    )
    retry = Retry(
        total=MAX_RETRIES,
        backoff_factor=BACKOFF_FACTOR,
        status_forcelist=RETRY_STATUS_CODES,
        allowed_methods=("GET",),
        raise_on_status=False,
    )
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def _get(path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{TMDB_BASE_URL}{path}"
    logger.debug("GET %s params=%s", path, params)
    response = get_session().get(url, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def discover_page(media_type: str, page: int, original_language: str) -> dict[str, Any]:
    """صفحة واحدة من discover مرتّبة بـ popularity.desc ومفلترة بلغة أصلية واحدة."""
    return _get(
        f"/discover/{media_type}",
        {
            "sort_by": "popularity.desc",
            "page": page,
            "with_original_language": original_language,
            "include_adult": "false",
        },
    )


def search_multi(query: str, page: int = 1) -> dict[str, Any]:
    """بحث بالاسم عبر TMDB (يُستخدَم عند إضافة عمل غير موجود في الكتالوج)."""
    return _get(
        "/search/multi",
        {"query": query, "page": page, "include_adult": "false"},
    )


def get_genre_map(media_type: str) -> dict[int, str]:
    """خريطة معرّف التصنيف -> اسمه، لأن discover يعيد genre_ids فقط."""
    data = _get(f"/genre/{media_type}/list")
    return {genre["id"]: genre["name"] for genre in data.get("genres", [])}


def get_details(media_type: str, tmdb_id: int) -> dict[str, Any]:
    """تفاصيل عمل واحد (تُستخدَم عند الإضافة الفورية، لا في الإدخال الجماعي)."""
    return _get(f"/{media_type}/{tmdb_id}", {"append_to_response": DETAILS_APPEND})
