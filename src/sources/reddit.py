"""Fuente A: ingesta de historias desde Reddit con limpieza y control anti-duplicados.

Soporta tres modos configurables por `.env`:
- `arctic_shift` (por defecto): consulta la API pública de Arctic Shift (`arctic-shift.photon-reddit.com`),
  que no requiere credenciales OAuth y evita el bloqueo 403 de Reddit a `.json` públicos.
- `json_public`: consulta el endpoint JSON público de Reddit con `httpx`, con fallback automático
  a `arctic_shift` si Reddit responde 403 (bloqueo de red) o 429 tras agotar reintentos.
- `praw` (opcional): usa la librería `praw` si existen `REDDIT_CLIENT_ID` y `REDDIT_CLIENT_SECRET`.
"""

from __future__ import annotations

import html
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

from src.db import is_source_processed
from src.models import ChannelConfig, SourceDocument
from src.utils import get_logger

# Alias semántico para `SourceDocument` (contrato `01_source.json` en CONTRACTS.md).
SourceStory = SourceDocument

DEFAULT_USER_AGENT = "yt-story-lab/0.1 by u/demo"
DEFAULT_TIME_FILTER = "month"
DEFAULT_REQUEST_DELAY_SEC = 1.5
DEFAULT_LIMIT = 50
TEST_MODE_MAX_MIN_WORDS = 80
ARCTIC_SHIFT_BASE_URL = "https://arctic-shift.photon-reddit.com"
VALID_TIME_FILTERS = {"hour", "day", "week", "month", "year", "all"}
VALID_SORTS = {"hot", "top", "new"}
VALID_MODES = {"arctic_shift", "json_public", "praw"}
DELETED_MARKERS = {"", "[deleted]", "[removed]"}
_TIME_FILTER_DELTAS: dict[str, timedelta] = {
    "hour": timedelta(hours=1),
    "day": timedelta(days=1),
    "week": timedelta(days=7),
    "month": timedelta(days=30),
    "year": timedelta(days=365),
}

_META_EDIT_RE = re.compile(
    r"^\s*(?:\*{0,2}|_{0,2})(?:edit|update)\s*\d*\s*:?\s*(?:\*{0,2}|_{0,2})\s*(.+)$",
    re.IGNORECASE,
)
_META_KEYWORDS_RE = re.compile(
    r"\b("
    r"thanks?\s+(?:so\s+much\s+)?for\s+the\s+(?:gold|silver|platinum|award|awards|kind|stranger)"
    r"|kind\s+stranger"
    r"|rip\s+(?:my\s+)?inbox"
    r"|front\s+page"
    r"|upvote[sd]?"
    r"|award[sd]?"
    r"|formatting"
    r"|grammar"
    r"|typo[s]?"
    r"|spelling"
    r"|on\s+mobile"
    r")\b",
    re.IGNORECASE,
)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_BROKEN_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(\s*\)")
_BARE_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SPOILER_RE = re.compile(r">!([\s\S]*?)!<")
_HEADING_RE = re.compile(r"^[ \t]*#{1,6}[ \t]+", re.MULTILINE)
_QUOTE_RE = re.compile(r"^[ \t]*>[ \t]?", re.MULTILINE)
_HR_RE = re.compile(r"^[ \t]*[-*_]{3,}[ \t]*$", re.MULTILINE)
_INLINE_MD_PATTERNS = (
    re.compile(r"\*\*\*(.+?)\*\*\*"),
    re.compile(r"___(.+?)___"),
    re.compile(r"\*\*(.+?)\*\*"),
    re.compile(r"__(.+?)__"),
    re.compile(r"~~(.+?)~~"),
    re.compile(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)"),
    re.compile(r"(?<!\w)_(?!\s)(.+?)(?<!\s)_(?!\w)"),
    re.compile(r"`([^`]+)`"),
)
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


class NoEligibleStoryError(LookupError):
    """Error lanzado cuando ningún post de Reddit cumple los filtros configurados."""


@dataclass(slots=True)
class _RawRedditPost:
    source_id: str
    subreddit: str
    title: str
    selftext: str
    url: str
    score: int
    is_self: bool
    stickied: bool
    created_utc: float | None
    author: str = "[unknown]"


def clean_reddit_text(text: str) -> str:
    """Limpia ruido típico de Reddit (edits meta, links rotos y markdown excesivo) sin alterar la historia."""
    cleaned = html.unescape(text)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = cleaned.replace("\u200b", "").replace("\ufeff", "")

    cleaned = _BROKEN_MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _MD_LINK_RE.sub(
        lambda m: "" if _BARE_URL_RE.fullmatch(m.group(1).strip()) else m.group(1),
        cleaned,
    )
    cleaned = _BARE_URL_RE.sub("", cleaned)
    cleaned = _SPOILER_RE.sub(r"\1", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _QUOTE_RE.sub("", cleaned)
    cleaned = _HR_RE.sub("", cleaned)

    for pattern in _INLINE_MD_PATTERNS:
        cleaned = pattern.sub(r"\1", cleaned)

    kept_lines: list[str] = []
    for line in cleaned.split("\n"):
        match = _META_EDIT_RE.match(line)
        if match and _META_KEYWORDS_RE.search(match.group(1)):
            continue
        normalized_line = _MULTI_SPACE_RE.sub(" ", line).rstrip()
        kept_lines.append(normalized_line)

    cleaned = "\n".join(kept_lines)
    cleaned = _MULTI_BLANK_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _resolve_mode(mode: str | None) -> str:
    if mode is not None:
        resolved = mode.strip().lower()
    else:
        env_mode = os.getenv("REDDIT_MODE", "").strip().lower()
        if env_mode:
            resolved = env_mode
        elif os.getenv("REDDIT_CLIENT_ID") and os.getenv("REDDIT_CLIENT_SECRET"):
            resolved = "praw"
        else:
            resolved = "arctic_shift"

    if resolved not in VALID_MODES:
        raise ValueError(f"Modo de Reddit inválido: {resolved!r}. Use uno de {sorted(VALID_MODES)}.")
    return resolved


def _normalize_subreddit_name(raw: str) -> str:
    cleaned = raw.strip()
    url_match = re.search(r"reddit\.com/r/([^/?#]+)", cleaned, re.IGNORECASE)
    if url_match:
        cleaned = url_match.group(1)
    cleaned = re.sub(r"^/?r/", "", cleaned, flags=re.IGNORECASE).strip("/")
    return cleaned


def _resolve_time_filter(time_filter: str | None) -> str:
    resolved = (time_filter or os.getenv("REDDIT_TIME_FILTER") or DEFAULT_TIME_FILTER).strip().lower()
    if resolved not in VALID_TIME_FILTERS:
        raise ValueError(f"`time_filter` inválido: {resolved!r}. Use uno de {sorted(VALID_TIME_FILTERS)}.")
    return resolved


def _resolve_delay(delay_sec: float | None) -> float:
    if delay_sec is not None:
        return max(0.0, delay_sec)
    raw = os.getenv("REDDIT_REQUEST_DELAY_SEC", "").strip()
    if not raw:
        return DEFAULT_REQUEST_DELAY_SEC
    return max(0.0, float(raw))


def _normalize_post_from_json(data: dict[str, Any], fallback_subreddit: str) -> _RawRedditPost:
    post_id = str(data.get("id") or "").strip()
    fullname = str(data.get("name") or (f"t3_{post_id}" if post_id else "")).strip()
    permalink = str(data.get("permalink") or "").strip()
    url = f"https://www.reddit.com{permalink}" if permalink else str(data.get("url") or "").strip()
    subreddit = str(data.get("subreddit") or fallback_subreddit).strip()
    created_raw = data.get("created_utc")
    author = str(data.get("author") or "[unknown]").strip() or "[unknown]"
    return _RawRedditPost(
        source_id=fullname,
        subreddit=subreddit,
        title=str(data.get("title") or ""),
        selftext=str(data.get("selftext") or ""),
        url=url,
        score=int(data.get("score") or 0),
        is_self=bool(data.get("is_self", False)),
        stickied=bool(data.get("stickied", False)),
        created_utc=float(created_raw) if created_raw is not None else None,
        author=author,
    )


def _sort_arctic_shift_posts(posts: list[_RawRedditPost], sort: str) -> list[_RawRedditPost]:
    if sort == "top":
        return sorted(
            posts,
            key=lambda p: (p.score, p.created_utc or 0.0),
            reverse=True,
        )
    if sort == "hot":
        now_ts = datetime.now(timezone.utc).timestamp()

        def _hot_rank(post: _RawRedditPost) -> float:
            age_hours = max(0.0, (now_ts - (post.created_utc or now_ts)) / 3600.0)
            return (max(post.score, 0) + 1.0) / ((age_hours + 2.0) ** 1.5)

        return sorted(posts, key=_hot_rank, reverse=True)
    return sorted(posts, key=lambda p: p.created_utc or 0.0, reverse=True)


def _fetch_subreddit_arctic_shift(
    subreddit: str,
    *,
    sort: str = "top",
    time_filter: str,
    limit: int,
    user_agent: str,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
    delay_sec: float,
    max_retries: int = 3,
) -> list[_RawRedditPost]:
    logger = get_logger(__name__)
    resolved_sort = sort.strip().lower()
    if resolved_sort not in VALID_SORTS:
        raise ValueError(f"`sort` inválido: {sort!r}. Use uno de {sorted(VALID_SORTS)}.")

    fetch_limit = 100 if resolved_sort in ("top", "hot") else max(1, min(int(limit), 100))
    params: dict[str, Any] = {
        "subreddit": subreddit,
        "limit": fetch_limit,
        "sort": "desc",
    }
    if resolved_sort == "top" and time_filter in _TIME_FILTER_DELTAS:
        after_dt = datetime.now(timezone.utc) - _TIME_FILTER_DELTAS[time_filter]
        params["after"] = int(after_dt.timestamp())

    url = f"{ARCTIC_SHIFT_BASE_URL}/api/posts/search"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        response: httpx.Response | None = None
        for attempt in range(max_retries + 1):
            response = http.get(url, params=params, headers=headers)
            if response.status_code == 422 and "after" in params:
                logger.warning(
                    "Arctic Shift respondió 422 en r/%s con parámetro `after` (%s); reintentando sin `after`.",
                    subreddit,
                    params["after"],
                )
                params.pop("after", None)
                continue
            if response.status_code in (429, 502, 503, 504) and attempt < max_retries:
                retry_after_raw = response.headers.get("Retry-After", "").strip()
                try:
                    wait_sec = max(0.0, float(retry_after_raw))
                except ValueError:
                    wait_sec = max(delay_sec, 1.0) * (2**attempt)
                logger.warning(
                    "Arctic Shift respondió %s en r/%s; reintentando en %.1fs (%d/%d).",
                    response.status_code,
                    subreddit,
                    wait_sec,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(wait_sec)
                continue
            response.raise_for_status()
            break

        assert response is not None
        payload = response.json()
    finally:
        if owns_client:
            http.close()

    items = payload.get("data") if isinstance(payload, dict) else []
    posts: list[_RawRedditPost] = []
    if isinstance(items, list):
        for item in items:
            if isinstance(item, dict):
                posts.append(_normalize_post_from_json(item, subreddit))
    return _sort_arctic_shift_posts(posts, resolved_sort)


def _fetch_subreddit_json_public(
    subreddit: str,
    *,
    sort: str = "top",
    time_filter: str,
    limit: int,
    user_agent: str,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
    delay_sec: float,
    max_retries: int = 3,
    allow_fallback: bool = True,
) -> list[_RawRedditPost]:
    logger = get_logger(__name__)
    resolved_sort = sort.strip().lower()
    if resolved_sort not in VALID_SORTS:
        raise ValueError(f"`sort` inválido: {sort!r}. Use uno de {sorted(VALID_SORTS)}.")
    if resolved_sort == "top":
        url = f"https://www.reddit.com/r/{subreddit}/top.json?t={time_filter}&limit={limit}"
    else:
        url = f"https://www.reddit.com/r/{subreddit}/{resolved_sort}.json?limit={limit}"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    fallback_to_arctic = False
    try:
        response: httpx.Response | None = None
        for attempt in range(max_retries + 1):
            response = http.get(url, headers=headers)
            if response.status_code == 403 and allow_fallback:
                logger.warning(
                    "Reddit bloqueó el endpoint JSON público (403) en r/%s; usando fallback Arctic Shift.",
                    subreddit,
                )
                fallback_to_arctic = True
                break
            if response.status_code in (429, 503) and attempt < max_retries:
                retry_after_raw = response.headers.get("Retry-After", "").strip()
                try:
                    wait_sec = max(0.0, float(retry_after_raw))
                except ValueError:
                    wait_sec = max(delay_sec, 1.0) * (2**attempt)
                logger.warning(
                    "Reddit rate limit (%s) en r/%s; reintentando en %.1fs (%d/%d).",
                    response.status_code,
                    subreddit,
                    wait_sec,
                    attempt + 1,
                    max_retries,
                )
                sleep_fn(wait_sec)
                continue
            if response.status_code == 429 and allow_fallback:
                logger.warning(
                    "Reddit mantuvo rate limit (429) en r/%s tras %d reintentos; usando fallback Arctic Shift.",
                    subreddit,
                    max_retries,
                )
                fallback_to_arctic = True
                break
            response.raise_for_status()
            break

        if fallback_to_arctic:
            return _fetch_subreddit_arctic_shift(
                subreddit,
                sort=resolved_sort,
                time_filter=time_filter,
                limit=limit,
                user_agent=user_agent,
                client=http,
                sleep_fn=sleep_fn,
                delay_sec=delay_sec,
                max_retries=max_retries,
            )

        assert response is not None
        payload = response.json()
    finally:
        if owns_client:
            http.close()

    children = payload.get("data", {}).get("children", [])
    posts: list[_RawRedditPost] = []
    for child in children:
        data = child.get("data") if isinstance(child, dict) else None
        if isinstance(data, dict):
            posts.append(_normalize_post_from_json(data, subreddit))
    return posts


def _fetch_subreddit_praw(
    subreddit: str,
    *,
    sort: str = "top",
    time_filter: str,
    limit: int,
    user_agent: str,
) -> list[_RawRedditPost]:
    client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
    client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise ValueError("El modo `praw` requiere `REDDIT_CLIENT_ID` y `REDDIT_CLIENT_SECRET` en `.env`.")

    try:
        import praw  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "El modo `praw` requiere instalar el paquete opcional `praw` (ej. `uv add praw`)."
        ) from exc

    resolved_sort = sort.strip().lower()
    if resolved_sort not in VALID_SORTS:
        raise ValueError(f"`sort` inválido: {sort!r}. Use uno de {sorted(VALID_SORTS)}.")

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )
    sub = reddit.subreddit(subreddit)
    if resolved_sort == "top":
        listing = sub.top(time_filter=time_filter, limit=limit)
    elif resolved_sort == "hot":
        listing = sub.hot(limit=limit)
    else:
        listing = sub.new(limit=limit)

    posts: list[_RawRedditPost] = []
    for submission in listing:
        permalink = getattr(submission, "permalink", "") or ""
        url = f"https://www.reddit.com{permalink}" if permalink else (getattr(submission, "url", "") or "")
        author_obj = getattr(submission, "author", None)
        author_name = str(getattr(author_obj, "name", author_obj) or "[unknown]").strip() or "[unknown]"
        posts.append(
            _RawRedditPost(
                source_id=str(getattr(submission, "name", "") or f"t3_{submission.id}"),
                subreddit=str(getattr(submission.subreddit, "display_name", subreddit)),
                title=str(getattr(submission, "title", "") or ""),
                selftext=str(getattr(submission, "selftext", "") or ""),
                url=url,
                score=int(getattr(submission, "score", 0) or 0),
                is_self=bool(getattr(submission, "is_self", False)),
                stickied=bool(getattr(submission, "stickied", False)),
                created_utc=float(submission.created_utc) if getattr(submission, "created_utc", None) is not None else None,
                author=author_name,
            )
        )
    return posts


def fetch_next_reddit_story(
    channel_cfg: ChannelConfig,
    test_mode: bool = False,
    *,
    time_filter: str | None = None,
    mode: str | None = None,
    db_path: str | Path | None = None,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    delay_sec: float | None = None,
    limit: int = DEFAULT_LIMIT,
) -> SourceStory:
    """Obtiene la próxima historia elegible de Reddit para `channel_cfg`.

    Aplica los filtros `min_words`, `min_score` (upvotes en `CONTRACTS.md`) y
    `max_age_days`, omite posts ya registrados en SQLite (`is_source_processed`)
    y limpia ruido típico de Reddit antes de devolver `SourceStory`.
    """
    if channel_cfg.source.type != "reddit":
        raise ValueError(
            f"El canal `{channel_cfg.channel_id}` tiene source.type={channel_cfg.source.type!r}, no 'reddit'."
        )

    load_dotenv()
    resolved_mode = _resolve_mode(mode)
    resolved_time_filter = _resolve_time_filter(time_filter)
    resolved_delay = _resolve_delay(delay_sec)
    user_agent = os.getenv("REDDIT_USER_AGENT", "").strip() or DEFAULT_USER_AGENT

    min_words = channel_cfg.source.min_words
    if test_mode:
        min_words = min(min_words, TEST_MODE_MAX_MIN_WORDS)
    min_score = channel_cfg.source.min_score
    max_age_days = channel_cfg.source.max_age_days
    now_utc = datetime.now(timezone.utc)

    for idx, raw_subreddit in enumerate(channel_cfg.source.subreddits):
        subreddit = _normalize_subreddit_name(raw_subreddit)
        if idx > 0 and resolved_mode in ("json_public", "arctic_shift") and resolved_delay > 0:
            sleep_fn(resolved_delay)

        if resolved_mode == "arctic_shift":
            posts = _fetch_subreddit_arctic_shift(
                subreddit,
                time_filter=resolved_time_filter,
                limit=limit,
                user_agent=user_agent,
                client=client,
                sleep_fn=sleep_fn,
                delay_sec=resolved_delay,
            )
        elif resolved_mode == "json_public":
            posts = _fetch_subreddit_json_public(
                subreddit,
                time_filter=resolved_time_filter,
                limit=limit,
                user_agent=user_agent,
                client=client,
                sleep_fn=sleep_fn,
                delay_sec=resolved_delay,
            )
        else:
            posts = _fetch_subreddit_praw(
                subreddit,
                time_filter=resolved_time_filter,
                limit=limit,
                user_agent=user_agent,
            )

        for post in posts:
            if not post.is_self or post.stickied or not post.source_id:
                continue
            if post.selftext.strip().lower() in DELETED_MARKERS:
                continue
            if post.title.strip().lower() in DELETED_MARKERS:
                continue
            if post.score < min_score:
                continue
            if max_age_days is not None and post.created_utc is not None:
                post_dt = datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                if now_utc - post_dt > timedelta(days=max_age_days):
                    continue

            cleaned_title = html.unescape(post.title).strip()
            cleaned_text = clean_reddit_text(post.selftext)
            if not cleaned_title or not cleaned_text:
                continue
            if len(cleaned_text.split()) < min_words:
                continue

            if is_source_processed("reddit", post.source_id, channel_cfg.channel_id, db_path=db_path):
                continue

            return SourceDocument(
                source_type="reddit",
                source_id=post.source_id,
                url=post.url or f"https://www.reddit.com/r/{post.subreddit}/comments/{post.source_id.removeprefix('t3_')}/",
                title=cleaned_title,
                raw_text=cleaned_text,
                subreddit=post.subreddit,
                score=post.score,
                fetched_at=now_utc,
            )

    raise NoEligibleStoryError(
        f"No se encontró ninguna historia elegible en Reddit para `{channel_cfg.channel_id}` "
        f"(subreddits={channel_cfg.source.subreddits}, min_score={min_score}, min_words={min_words})."
    )


def build_source_from_pinned_post(
    post: dict[str, Any],
    *,
    fallback_post_id: str | None = None,
    fallback_subreddit: str | None = None,
) -> SourceStory:
    """Construye un `SourceDocument` validado desde el snapshot `pinned_reddit_post`."""
    raw_id = str(post.get("id") or post.get("source_id") or fallback_post_id or "").strip()
    if not raw_id:
        raise ValueError("`pinned_reddit_post` requiere un identificador `id` válido.")
    source_id = raw_id if raw_id.startswith("t3_") else f"t3_{raw_id}"
    bare_id = source_id.removeprefix("t3_")

    subreddit = str(post.get("subreddit") or fallback_subreddit or "reddit").strip().removeprefix("r/").strip()
    if not subreddit:
        subreddit = "reddit"

    cleaned_title = html.unescape(str(post.get("title") or "")).strip()
    cleaned_text = clean_reddit_text(str(post.get("selftext") or ""))
    if not cleaned_title or not cleaned_text:
        raise ValueError("`pinned_reddit_post` debe incluir `title` y `selftext` no vacíos.")

    url = str(post.get("url") or "").strip()
    if not url:
        url = f"https://www.reddit.com/r/{subreddit}/comments/{bare_id}/"

    raw_score = post.get("score")
    score = int(raw_score) if raw_score is not None else None

    return SourceDocument(
        source_type="reddit",
        source_id=source_id,
        url=url,
        title=cleaned_title,
        raw_text=cleaned_text,
        subreddit=subreddit,
        score=score,
        fetched_at=datetime.now(timezone.utc),
    )


def _fetch_post_by_id_arctic_shift(
    bare_id: str,
    *,
    user_agent: str,
    client: httpx.Client,
    sleep_fn: Callable[[float], None] = time.sleep,
    delay_sec: float = DEFAULT_REQUEST_DELAY_SEC,
    max_retries: int = 3,
) -> dict[str, Any] | None:
    logger = get_logger(__name__)
    url = f"{ARCTIC_SHIFT_BASE_URL}/api/posts/ids"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    response: httpx.Response | None = None
    for attempt in range(max_retries + 1):
        response = client.get(url, params={"ids": bare_id}, headers=headers)
        if response.status_code in (429, 502, 503, 504) and attempt < max_retries:
            wait_sec = max(delay_sec, 1.0) * (2**attempt)
            logger.warning(
                "Arctic Shift respondió %s al buscar post %s; reintentando en %.1fs (%d/%d).",
                response.status_code,
                bare_id,
                wait_sec,
                attempt + 1,
                max_retries,
            )
            sleep_fn(wait_sec)
            continue
        response.raise_for_status()
        break

    assert response is not None
    payload = response.json()
    items = payload.get("data") if isinstance(payload, dict) else None
    if isinstance(items, list) and items and isinstance(items[0], dict):
        return items[0]
    return None


def fetch_reddit_story_by_id(
    post_id: str,
    channel_cfg: ChannelConfig,
    *,
    mode: str | None = None,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    delay_sec: float | None = None,
) -> SourceStory:
    """Obtiene un post específico de Reddit por su ID (`abc123` o `t3_abc123`)."""
    load_dotenv()
    logger = get_logger(__name__)
    cleaned_id = post_id.strip()
    if not cleaned_id:
        raise ValueError("`post_id` no puede estar vacío.")
    bare_id = cleaned_id.removeprefix("t3_")
    resolved_mode = _resolve_mode(mode)
    resolved_delay = _resolve_delay(delay_sec)
    user_agent = os.getenv("REDDIT_USER_AGENT", "").strip() or DEFAULT_USER_AGENT
    headers = {"User-Agent": user_agent, "Accept": "application/json"}
    fallback_sub = channel_cfg.source.subreddits[0] if channel_cfg.source.subreddits else "reddit"

    if resolved_mode == "praw":
        client_id = os.getenv("REDDIT_CLIENT_ID", "").strip()
        client_secret = os.getenv("REDDIT_CLIENT_SECRET", "").strip()
        if not client_id or not client_secret:
            raise ValueError("El modo `praw` requiere `REDDIT_CLIENT_ID` y `REDDIT_CLIENT_SECRET` en `.env`.")
        try:
            import praw  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "El modo `praw` requiere instalar el paquete opcional `praw` (ej. `uv add praw`)."
            ) from exc
        reddit = praw.Reddit(
            client_id=client_id,
            client_secret=client_secret,
            user_agent=user_agent,
        )
        submission = reddit.submission(id=bare_id)
        permalink = getattr(submission, "permalink", "") or ""
        url = f"https://www.reddit.com{permalink}" if permalink else (getattr(submission, "url", "") or "")
        return build_source_from_pinned_post(
            {
                "id": str(getattr(submission, "name", "") or f"t3_{submission.id}"),
                "subreddit": str(getattr(submission.subreddit, "display_name", fallback_sub)),
                "title": str(getattr(submission, "title", "") or ""),
                "selftext": str(getattr(submission, "selftext", "") or ""),
                "score": int(getattr(submission, "score", 0) or 0),
                "url": url,
            },
            fallback_post_id=cleaned_id,
            fallback_subreddit=fallback_sub,
        )

    post_data: dict[str, Any] | None = None
    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        if resolved_mode == "arctic_shift":
            post_data = _fetch_post_by_id_arctic_shift(
                bare_id,
                user_agent=user_agent,
                client=http,
                sleep_fn=sleep_fn,
                delay_sec=resolved_delay,
            )
        else:
            url = f"https://www.reddit.com/comments/{bare_id}.json"
            response = http.get(url, headers=headers)
            if response.status_code in (403, 429):
                logger.warning(
                    "Reddit devolvió %s al buscar post %s en endpoint JSON público; usando fallback Arctic Shift.",
                    response.status_code,
                    bare_id,
                )
                post_data = _fetch_post_by_id_arctic_shift(
                    bare_id,
                    user_agent=user_agent,
                    client=http,
                    sleep_fn=sleep_fn,
                    delay_sec=resolved_delay,
                )
            else:
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, list) and payload:
                    first_listing = payload[0]
                    if isinstance(first_listing, dict):
                        children = first_listing.get("data", {}).get("children", [])
                        if children and isinstance(children[0], dict):
                            candidate = children[0].get("data")
                            if isinstance(candidate, dict):
                                post_data = candidate
    finally:
        if owns_client:
            http.close()

    if post_data is None:
        raise NoEligibleStoryError(f"No se pudo obtener el post de Reddit `{post_id}`.")

    normalized = _normalize_post_from_json(post_data, fallback_sub)
    return build_source_from_pinned_post(
        {
            "id": normalized.source_id or bare_id,
            "subreddit": normalized.subreddit,
            "title": normalized.title,
            "selftext": normalized.selftext,
            "score": normalized.score,
            "url": normalized.url,
        },
        fallback_post_id=cleaned_id,
        fallback_subreddit=fallback_sub,
    )


_SUBREDDIT_NAME_RE = re.compile(r"^[A-Za-z0-9_]{2,30}$")


def search_reddit_posts(
    subreddit: str,
    *,
    sort: str = "top",
    time_filter: str = "week",
    limit: int = 15,
    min_words: int = 0,
    mode: str | None = None,
    client: httpx.Client | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    delay_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Busca posts de texto en un subreddit para el explorador del Studio."""
    cleaned_sub = _normalize_subreddit_name(subreddit)
    if not cleaned_sub or not _SUBREDDIT_NAME_RE.match(cleaned_sub):
        raise ValueError(f"Subreddit inválido: {subreddit!r}.")

    resolved_sort = sort.strip().lower()
    if resolved_sort not in VALID_SORTS:
        raise ValueError(f"`sort` inválido: {sort!r}. Use uno de {sorted(VALID_SORTS)}.")

    resolved_time_filter = _resolve_time_filter(time_filter)
    resolved_limit = max(1, min(int(limit), 50))
    resolved_min_words = max(0, int(min_words))

    load_dotenv()
    resolved_mode = _resolve_mode(mode)
    resolved_delay = _resolve_delay(delay_sec)
    user_agent = os.getenv("REDDIT_USER_AGENT", "").strip() or DEFAULT_USER_AGENT
    fetch_limit = min(max(resolved_limit * 2, 25), 100)

    if resolved_mode == "arctic_shift":
        raw_posts = _fetch_subreddit_arctic_shift(
            cleaned_sub,
            sort=resolved_sort,
            time_filter=resolved_time_filter,
            limit=fetch_limit,
            user_agent=user_agent,
            client=client,
            sleep_fn=sleep_fn,
            delay_sec=resolved_delay,
        )
    elif resolved_mode == "json_public":
        raw_posts = _fetch_subreddit_json_public(
            cleaned_sub,
            sort=resolved_sort,
            time_filter=resolved_time_filter,
            limit=fetch_limit,
            user_agent=user_agent,
            client=client,
            sleep_fn=sleep_fn,
            delay_sec=resolved_delay,
        )
    else:
        raw_posts = _fetch_subreddit_praw(
            cleaned_sub,
            sort=resolved_sort,
            time_filter=resolved_time_filter,
            limit=fetch_limit,
            user_agent=user_agent,
        )

    results: list[dict[str, Any]] = []
    for post in raw_posts:
        if not post.is_self or post.stickied or not post.source_id:
            continue
        if post.selftext.strip().lower() in DELETED_MARKERS:
            continue
        if post.title.strip().lower() in DELETED_MARKERS:
            continue

        cleaned_title = html.unescape(post.title).strip()
        cleaned_text = clean_reddit_text(post.selftext)
        if not cleaned_title or not cleaned_text:
            continue

        word_count = len(cleaned_text.split())
        if word_count < resolved_min_words:
            continue

        bare_id = post.source_id.removeprefix("t3_")
        url = post.url or f"https://www.reddit.com/r/{post.subreddit}/comments/{bare_id}/"
        preview_text = cleaned_text[:300]

        results.append(
            {
                "id": post.source_id,
                "subreddit": post.subreddit,
                "title": cleaned_title,
                "author": post.author or "[unknown]",
                "score": post.score,
                "word_count": word_count,
                "created_utc": post.created_utc,
                "preview_text": preview_text,
                "selftext": cleaned_text,
                "url": url,
            }
        )
        if len(results) >= resolved_limit:
            break

    return results
