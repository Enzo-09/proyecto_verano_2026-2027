"""Fuente A: ingesta de historias desde Reddit con limpieza y control anti-duplicados.

Soporta dos modos configurables por `.env`:
- `json_public` (por defecto): consulta el endpoint JSON público de Reddit con `httpx`.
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
VALID_TIME_FILTERS = {"hour", "day", "week", "month", "year", "all"}
VALID_MODES = {"json_public", "praw"}
DELETED_MARKERS = {"", "[deleted]", "[removed]"}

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
            resolved = "json_public"

    if resolved not in VALID_MODES:
        raise ValueError(f"Modo de Reddit inválido: {resolved!r}. Use uno de {sorted(VALID_MODES)}.")
    return resolved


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
    )


def _fetch_subreddit_json_public(
    subreddit: str,
    *,
    time_filter: str,
    limit: int,
    user_agent: str,
    client: httpx.Client | None,
    sleep_fn: Callable[[float], None],
    delay_sec: float,
    max_retries: int = 3,
) -> list[_RawRedditPost]:
    logger = get_logger(__name__)
    url = f"https://www.reddit.com/r/{subreddit}/top.json?t={time_filter}&limit={limit}"
    headers = {"User-Agent": user_agent, "Accept": "application/json"}

    owns_client = client is None
    http = client or httpx.Client(timeout=30.0, follow_redirects=True)
    try:
        response: httpx.Response | None = None
        for attempt in range(max_retries + 1):
            response = http.get(url, headers=headers)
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
            response.raise_for_status()
            break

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

    reddit = praw.Reddit(
        client_id=client_id,
        client_secret=client_secret,
        user_agent=user_agent,
    )
    posts: list[_RawRedditPost] = []
    for submission in reddit.subreddit(subreddit).top(time_filter=time_filter, limit=limit):
        permalink = getattr(submission, "permalink", "") or ""
        url = f"https://www.reddit.com{permalink}" if permalink else (getattr(submission, "url", "") or "")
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
        subreddit = raw_subreddit.strip().removeprefix("r/").strip()
        if idx > 0 and resolved_mode == "json_public" and resolved_delay > 0:
            sleep_fn(resolved_delay)

        if resolved_mode == "json_public":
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
