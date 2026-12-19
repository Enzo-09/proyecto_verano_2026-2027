"""Tests unitarios para `src/sources/reddit.py` con respuestas HTTP mockeadas."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.db import init_db, mark_source_processed
from src.models import (
    AudioConfig,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    SourceConfig,
    TTSConfig,
    VisualConfig,
)
from src.sources.reddit import (
    NoEligibleStoryError,
    SourceStory,
    clean_reddit_text,
    fetch_next_reddit_story,
    fetch_reddit_story_by_id,
    search_reddit_posts,
)


def _words(n: int, token: str = "story") -> str:
    return " ".join(f"{token}{i}" for i in range(n))


def _make_channel(
    *,
    channel_id: str = "reddit_demo",
    subreddits: list[str] | None = None,
    min_score: int = 100,
    min_words: int = 150,
    max_age_days: int | None = None,
) -> ChannelConfig:
    return ChannelConfig(
        channel_id=channel_id,
        name="Reddit Demo",
        language="en",
        niche="short_stories",
        source=SourceConfig(
            type="reddit",
            subreddits=subreddits or ["shortstories"],
            min_score=min_score,
            min_words=min_words,
            max_age_days=max_age_days,
        ),
        llm=LLMConfig(provider="openai", model="gpt-4o-mini"),
        tts=TTSConfig(provider="openai", voice="alloy"),
        audio=AudioConfig(),
        visual=VisualConfig(mode="atmosphere", resolution="1280x720"),
        packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#112233"]),
    )


def _listing(posts: list[dict[str, Any]]) -> dict[str, Any]:
    return {"data": {"children": [{"kind": "t3", "data": p} for p in posts]}}


def _post(
    post_id: str,
    *,
    title: str = "A Valid Story",
    selftext: str | None = None,
    score: int = 500,
    is_self: bool = True,
    stickied: bool = False,
    subreddit: str = "shortstories",
    created_utc: float | None = None,
) -> dict[str, Any]:
    return {
        "id": post_id,
        "name": f"t3_{post_id}",
        "title": title,
        "selftext": _words(160) if selftext is None else selftext,
        "score": score,
        "is_self": is_self,
        "stickied": stickied,
        "subreddit": subreddit,
        "permalink": f"/r/{subreddit}/comments/{post_id}/story/",
        "created_utc": datetime.now(timezone.utc).timestamp() if created_utc is None else created_utc,
    }


def _mock_client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_filters_by_self_deleted_words_and_upvotes_and_cleans_text(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    body_with_noise = (
        f"# Chapter One\n\n**{_words(160, 'rain')}** [broken]() https://example.com/bad\n\n"
        "EDIT: Thanks for the gold, kind stranger!"
    )
    payload = _listing(
        [
            _post("link_only", is_self=False, score=999),
            _post("deleted_post", selftext="[removed]", score=999),
            _post("low_score", score=40, selftext=_words(200)),
            _post("too_short", score=999, selftext=_words(50)),
            _post("winner", title="The Rain &amp; Fog", selftext=body_with_noise, score=750),
        ]
    )

    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(200, json=payload)

    with _mock_client(handler) as client:
        story = fetch_next_reddit_story(
            _make_channel(min_score=100, min_words=150),
            mode="json_public",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )

    assert isinstance(story, SourceStory)
    assert story.source_id == "t3_winner"
    assert story.title == "The Rain & Fog"
    assert story.score == 750
    assert story.subreddit == "shortstories"
    assert "Thanks for the gold" not in story.raw_text
    assert "https://example.com/bad" not in story.raw_text
    assert "**" not in story.raw_text
    assert "yt-story-lab" in seen_headers.get("user-agent", "")


def test_skips_already_processed_post_in_sqlite(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)
    mark_source_processed("reddit", "t3_first", "reddit_demo", db_path=db)

    payload = _listing(
        [
            _post("first", title="Already Used", score=1000),
            _post("second", title="Fresh Story", score=300),
        ]
    )

    with _mock_client(lambda _: httpx.Response(200, json=payload)) as client:
        story = fetch_next_reddit_story(
            _make_channel(min_score=100, min_words=100),
            mode="json_public",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story.source_id == "t3_second"
    assert story.title == "Fresh Story"


def test_test_mode_relaxes_min_words_to_80(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    payload = _listing([_post("short_ok", selftext=_words(90), score=500)])

    with _mock_client(lambda _: httpx.Response(200, json=payload)) as client:
        with pytest.raises(NoEligibleStoryError):
            fetch_next_reddit_story(
                _make_channel(min_words=300),
                test_mode=False,
                mode="json_public",
                db_path=db,
                client=client,
                sleep_fn=lambda _: None,
            )

        story = fetch_next_reddit_story(
            _make_channel(min_words=300),
            test_mode=True,
            mode="json_public",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story.source_id == "t3_short_ok"


def test_handles_429_rate_limit_and_polite_sleep_between_subreddits(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    calls = {"sub1": 0, "sub2": 0}
    sleeps: list[float] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if "/r/sub1/" in str(request.url):
            calls["sub1"] += 1
            if calls["sub1"] == 1:
                return httpx.Response(429, headers={"Retry-After": "2"})
            return httpx.Response(200, json=_listing([]))
        calls["sub2"] += 1
        old_ts = (datetime.now(timezone.utc) - timedelta(days=10)).timestamp()
        return httpx.Response(
            200,
            json=_listing(
                [
                    _post("too_old", subreddit="sub2", created_utc=old_ts),
                    _post("fresh", subreddit="sub2"),
                ]
            ),
        )

    with _mock_client(handler) as client:
        story = fetch_next_reddit_story(
            _make_channel(subreddits=["sub1", "sub2"], max_age_days=3),
            mode="json_public",
            db_path=db,
            client=client,
            sleep_fn=sleeps.append,
            delay_sec=1.5,
        )

    assert story.source_id == "t3_fresh"
    assert calls == {"sub1": 2, "sub2": 1}
    assert sleeps == [2.0, 1.5]


def test_clean_reddit_text_preserves_story_and_strips_noise() -> None:
    raw = "Once upon a time.\n\n> A whisper in *the* dark with [a map](https://x.com).\n\nEdit 2: Fixed a typo.\n\nThe end."
    assert clean_reddit_text(raw) == "Once upon a time.\n\nA whisper in the dark with a map.\n\nThe end."


def test_arctic_shift_mode_fetches_and_sorts_top_posts(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        assert "arctic-shift.photon-reddit.com/api/posts/search" in str(request.url)
        return httpx.Response(
            200,
            json={
                "data": [
                    _post("low", title="Lower Score", score=150, selftext=_words(160)),
                    _post("high", title="Highest Score", score=920, selftext=_words(180)),
                ]
            },
        )

    with _mock_client(handler) as client:
        story = fetch_next_reddit_story(
            _make_channel(min_score=100, min_words=150),
            mode="arctic_shift",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )
        results = search_reddit_posts(
            "r/shortstories",
            sort="top",
            time_filter="week",
            limit=5,
            mode="arctic_shift",
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story.source_id == "t3_high"
    assert [r["id"] for r in results] == ["t3_high", "t3_low"]
    assert len(seen_urls) == 2


def test_json_public_falls_back_to_arctic_shift_on_403(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    hosts_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts_called.append(request.url.host)
        if request.url.host == "www.reddit.com":
            return httpx.Response(403, text="You've been blocked by network security.")
        return httpx.Response(
            200,
            json={"data": [_post("fallback_ok", title="Saved By Fallback", score=400)]},
        )

    with _mock_client(handler) as client:
        story = fetch_next_reddit_story(
            _make_channel(min_score=100, min_words=100),
            mode="json_public",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story.source_id == "t3_fallback_ok"
    assert story.title == "Saved By Fallback"
    assert hosts_called == ["www.reddit.com", "arctic-shift.photon-reddit.com"]


def test_fetch_reddit_story_by_id_arctic_shift_and_403_fallback() -> None:
    channel = _make_channel()
    hosts_called: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        hosts_called.append(request.url.host)
        if request.url.host == "www.reddit.com":
            return httpx.Response(403, text="Blocked")
        assert "/api/posts/ids" in str(request.url)
        return httpx.Response(
            200,
            json={"data": [_post("abc999", title="Pinned Story", selftext=_words(120), score=333)]},
        )

    with _mock_client(handler) as client:
        story_direct = fetch_reddit_story_by_id(
            "t3_abc999",
            channel,
            mode="arctic_shift",
            client=client,
            sleep_fn=lambda _: None,
        )
        story_fallback = fetch_reddit_story_by_id(
            "abc999",
            channel,
            mode="json_public",
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story_direct.source_id == "t3_abc999"
    assert story_direct.title == "Pinned Story"
    assert story_fallback.source_id == "t3_abc999"
    assert hosts_called == [
        "arctic-shift.photon-reddit.com",
        "www.reddit.com",
        "arctic-shift.photon-reddit.com",
    ]


def test_arctic_shift_retries_without_after_on_422(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)

    seen_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        seen_params.append(params)
        if "after" in params:
            return httpx.Response(422, json={"data": None, "error": "Timeout. Maybe slow down a bit"})
        return httpx.Response(
            200,
            json={"data": [_post("ok422", title="Recovered Story", score=500, selftext=_words(160))]},
        )

    with _mock_client(handler) as client:
        story = fetch_next_reddit_story(
            _make_channel(min_score=100, min_words=100),
            mode="arctic_shift",
            db_path=db,
            client=client,
            sleep_fn=lambda _: None,
        )

    assert story.source_id == "t3_ok422"
    assert len(seen_params) == 2
    assert "after" in seen_params[0]
    assert "after" not in seen_params[1]
