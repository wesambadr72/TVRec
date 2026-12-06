"""واجهة Streamlit: بحث دلالي + اختيار عمل + عرض التفاصيل و4 توصيات.

"""

import logging
import os
import uuid

import streamlit as st

st.set_page_config(page_title="TVRec", page_icon="🎬", layout="wide")

# سجلات الخدمات (مصدر النتيجة، الأخطاء) تظهر في الطرفية فقط، لا في الواجهة.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

# جسر الأسرار: في النشر (Streamlit Cloud) تُقرأ من st.secrets؛ محليًا من .env.
# نُمرّرها إلى متغيرات البيئة قبل استيراد config حتى يعمل load_settings بلا تعديل.
_SECRET_KEYS = (
    "TMDB_API_KEY",
    "TMDB_READ_API_KEY",
    "QDRANT_URL",
    "QDRANT_API_KEY",
    "DEFAULT_QDRANT_COLLECTION",
)
try:
    for _key in _SECRET_KEYS:
        if not os.getenv(_key) and _key in st.secrets:
            os.environ[_key] = str(st.secrets[_key])
except Exception:  # لا يوجد secrets.toml محليًا؛ نعتمد على .env
    pass

from config import ConfigError
from src.pipelines.ingestion import ingest_title
from src.services.rate_limit import SlidingWindowRateLimiter
from src.services.recommendations import recommend_similar
from src.services.search import resolve_query

POSTER_BASE_URL = "https://image.tmdb.org/t/p/w500"
RECOMMENDATION_LIMIT = 4
OVERVIEW_PREVIEW_CHARS = 200
SEARCH_RATE_LIMIT = 5
SEARCH_WINDOW_SECONDS = 60


def poster_url(payload: dict) -> str | None:
    """يبني رابط الملصق الكامل من poster_path، أو None إن لم يتوفر ملصق."""
    path = (payload or {}).get("poster_path") or ""
    return f"{POSTER_BASE_URL}{path}" if path else None


def format_meta(payload: dict) -> str:
    """سطر وصفي مختصر: النوع · السنة · التقييم."""
    parts: list[str] = []
    media_type = payload.get("media_type")
    if media_type:
        parts.append("TV Show" if media_type == "tv" else "Movie")
    date = payload.get("release_date") or ""
    if date:
        parts.append(date[:4] if len(date) >= 4 else date)
    vote = payload.get("vote_average")
    if vote:
        parts.append(f"★ {float(vote):.1f}")
    return "  ·  ".join(parts)


def _preview(text: str) -> str:
    text = (text or "").strip()
    if len(text) <= OVERVIEW_PREVIEW_CHARS:
        return text
    return text[:OVERVIEW_PREVIEW_CHARS] + "…"


@st.cache_resource
def get_search_limiter() -> SlidingWindowRateLimiter:
    """مُحدِّد واحد مشترك لكل الجلسات خلال عمر العملية.

    Streamlit يعيد تشغيل السكربت في كل تفاعل، لذا لا تكفي متغيّرات الموديول العادية
    ولا ``session_state`` (المحلي للجلسة). ``cache_resource`` يضمن نسخة واحدة فقط.
    """
    return SlidingWindowRateLimiter(
        max_requests=SEARCH_RATE_LIMIT,
        window_seconds=SEARCH_WINDOW_SECONDS,
    )


def _client_id() -> str:
    """هوية العميل للحدّ: IP عند توفره، وإلا معرّف جلسة عشوائي (تطوير محلي)."""
    try:
        ip = st.context.ip_address
    except Exception:  # خارج سياق تشغيل Streamlit
        ip = None
    if ip:
        return f"ip:{ip}"
    if "client_id" not in st.session_state:
        st.session_state["client_id"] = uuid.uuid4().hex
    return f"session:{st.session_state['client_id']}"


def _select(payload: dict) -> None:
    """يحفظ العمل المختار في حالة الجلسة ويعيد التشغيل لعرض تفاصيله وتوصياته."""
    st.session_state["selected"] = payload
    st.session_state.pop("outcome", None)
    st.rerun()


def _ingest_and_select(candidate: dict) -> None:
    """يضيف عملًا غير موجود إلى Qdrant فورًا ثم يختاره."""
    try:
        with st.spinner("Adding this title to the catalog…"):
            record = ingest_title(candidate["media_type"], candidate["tmdb_id"])
    except Exception as exc:  # حدود التطبيق: نعرض خطأ مفهومًا بدل الانهيار
        st.error(f"Could not add this title: {exc}")
        return
    _select(record)


def _render_choice(payload: dict, *, key: str, button_label: str, on_click) -> None:
    """صف اختيار: ملصق + معلومات مختصرة + زر."""
    with st.container(border=True):
        poster_col, info_col, action_col = st.columns([1, 3, 1])
        with poster_col:
            url = poster_url(payload)
            if url:
                st.image(url, width=150)
        with info_col:
            st.markdown(f"**{payload.get('title') or '—'}**")
            st.caption(format_meta(payload))
            preview = _preview(payload.get("overview", ""))
            if preview:
                st.write(preview)
        with action_col:
            if st.button(button_label, key=key):
                on_click()


def _render_outcome(outcome) -> None:
    if outcome.source == "error":
        st.error(f"Search failed: {outcome.error}")
        return

    if outcome.source == "qdrant":
        st.subheader("Recommendations")
        if not outcome.matches:
            st.info("No matching titles found.")
            return
        for match in outcome.matches:
            _render_choice(
                match.payload,
                key=f"pick-{match.payload.get('media_type')}-{match.payload.get('tmdb_id')}",
                button_label="Select",
                on_click=lambda payload=match.payload: _select(payload),
            )
        return

    # outcome.source == "tmdb": العمل غير موجود في الكتالوج
    st.subheader("Recommendations")
    if not outcome.tmdb_candidates:
        st.info("No matching titles found on TMDB. Try a different phrasing.")
        return
    for candidate in outcome.tmdb_candidates:
        _render_choice(
            candidate,
            key=f"add-{candidate.get('media_type')}-{candidate.get('tmdb_id')}",
            button_label="Select",
            on_click=lambda cand=candidate: _ingest_and_select(cand),
        )


def _render_recommendation_card(rec) -> None:
    payload = rec.payload
    with st.container(border=True):
        url = poster_url(payload)
        if url:
            st.image(url, width="stretch")
        else:
            st.caption("No poster available")
        st.markdown(f"**{payload.get('title') or '—'}**")
        st.caption(format_meta(payload))
        # st.metric("Similarity score", f"{(rec.score * 100):.2f}%")


def _render_selected(payload: dict) -> None:
    st.divider()
    poster_col, info_col = st.columns([1, 3])
    with poster_col:
        url = poster_url(payload)
        if url:
            st.image(url, width="stretch")
        else:
            st.caption("No poster available")
    with info_col:
        st.header(payload.get("title") or "—")
        original = payload.get("original_title") or ""
        if original and original != payload.get("title"):
            st.caption(f"Original title: {original}")
        meta = format_meta(payload)
        if meta:
            st.write(meta)
        genres = payload.get("genres") or []
        if genres:
            st.write("**Genres:** " + ", ".join(genres))
        st.write((payload.get("overview") or "").strip() or "No overview available.")

    st.subheader(f"Top {RECOMMENDATION_LIMIT} similar titles")
    with st.spinner("Fetching recommendations…"):
        try:
            recommendations = recommend_similar(
                payload["media_type"],
                int(payload["tmdb_id"]),
                limit=RECOMMENDATION_LIMIT,
            )
        except Exception as exc:
            st.error(f"Could not fetch recommendations: {exc}")
            return

    if not recommendations:
        st.info("No recommendations available for this title.")
        return

    columns = st.columns(RECOMMENDATION_LIMIT)
    for column, rec in zip(columns, recommendations):
        with column:
            _render_recommendation_card(rec)


def main() -> None:
    st.title("🎬 TVRec Search")

    query = st.text_input(
        "Search",
        placeholder="e.g. a survival movie in space.",
    )
    if st.button("Search", type="primary"):
        if not query.strip():
            st.warning("Type a title or a description first.")
        else:
            decision = get_search_limiter().check(_client_id())
            if not decision.allowed:
                st.warning(
                    f"Rate limit reached: max {SEARCH_RATE_LIMIT} searches per minute. "
                    f"Try again in {decision.retry_after:.0f}s."
                )
            else:
                st.session_state.pop("selected", None)
                st.session_state.pop("outcome", None)
                with st.spinner("Searching…"):
                    st.session_state["outcome"] = resolve_query(query.strip())

    outcome = st.session_state.get("outcome")
    if outcome is not None:
        _render_outcome(outcome)

    selected = st.session_state.get("selected")
    if selected is not None:
        _render_selected(selected)



try:
    main()
except ConfigError as exc:
    st.error(f"Configuration error: {exc}")
