"""
AI-focused sources for AI News Digest.
Each source is isolated, date-checked and uses explicit request timeouts.
"""
import calendar
import email.utils
import re
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import urljoin

import feedparser
import requests
from bs4 import BeautifulSoup

USER_AGENT = "AI-News-Digest/1.0 (+https://github.com/AmirAliRasoulii/AI-News-Digest)"
BROWSER_USER_AGENT = (
    "Mozilla/5.0 (compatible; AI-News-Digest/1.0; "
    "+https://github.com/AmirAliRasoulii/AI-News-Digest)"
)
REQUEST_TIMEOUT = 20
ALPHASIGNAL_LATEST_URL = "https://alphasignal.ai/?sort=latest"
REDDIT_NEW_URL = "https://www.reddit.com/r/LocalLLaMA/new.json?limit=50&raw_json=1"

EXTRA_FEEDS = [
    # Existing AI discovery and primary research sources.
    "https://alphasignal.ai/feed.xml",
    "https://huggingface.co/blog/feed.xml",
    "https://www.producthunt.com/feed?category=artificial-intelligence",
    "https://the-decoder.com/feed/",
    "https://simonwillison.net/atom/everything/",
    "https://research.google/blog/rss/",
    "https://deepmind.google/blog/rss.xml",

    # AI engineering, research explainers, models, and agent tooling.
    "https://latent.space/feeds/news.xml",
    "https://charonhub.deeplearning.ai/rss/",
    "https://importai.substack.com/feed",
    "https://thegradient.pub/rss/",
    "https://huyenchip.com/feed.xml",
    "https://openai.com/news/engineering/rss.xml",
    "https://vllm.ai/blog/rss.xml",
    "https://ollama.com/blog/rss.xml",
    "https://blog.langchain.dev/rss.xml",

    # Core software engineering, architecture, systems, and developer platforms.
    "https://feed.infoq.com/",
    "https://martinfowler.com/feed.atom",
    "https://newsletter.pragmaticengineer.com/feed",
    "https://thenewstack.io/feed/",
    "https://blog.cloudflare.com/rss/",
    "https://github.blog/changelog/feed/",
]

_RETRYABLE_STATUS = {429, 500, 502, 503, 504}
_RELATIVE_AGE_RE = re.compile(
    r"\b(?:(?:just now|a moment ago)|"
    r"\d+\s*(?:m|min|mins|minute|minutes|h|hr|hrs|hour|hours|d|day|days|w|wk|wks|week|weeks)"
    r"\s+ago)\b",
    re.IGNORECASE,
)


def request_with_retry(url, headers=None, params=None, timeout=REQUEST_TIMEOUT, attempts=3):
    """GET with bounded retries; permanent HTTP errors are returned to caller immediately."""
    last_error = None
    for attempt in range(max(1, attempts)):
        try:
            response = requests.get(
                url, headers=headers or {"User-Agent": USER_AGENT},
                params=params, timeout=timeout,
            )
            if response.status_code in {403, 404}:
                response.raise_for_status()
            if response.status_code in _RETRYABLE_STATUS:
                if attempt + 1 >= attempts:
                    response.raise_for_status()
                raw = response.headers.get("Retry-After", "")
                try:
                    delay = float(raw)
                except (TypeError, ValueError):
                    try:
                        parsed = email.utils.parsedate_to_datetime(raw)
                        if parsed.tzinfo is None:
                            parsed = parsed.replace(tzinfo=timezone.utc)
                        delay = max(0.0, (parsed-datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        delay = float(2 ** attempt)
                if delay > 8:
                    raise RuntimeError("Feed Retry-After exceeds the local 8-second wait limit")
                time.sleep(max(0.0, delay))
                continue
            response.raise_for_status()
            return response
        except requests.HTTPError:
            raise
        except (
            requests.exceptions.SSLError,
            requests.exceptions.InvalidURL,
            requests.exceptions.MissingSchema,
            requests.exceptions.InvalidSchema,
            requests.exceptions.InvalidHeader,
        ):
            raise
        except requests.RequestException as exc:
            last_error = exc
            if attempt + 1 >= attempts:
                raise
            time.sleep(min(8, 2 ** attempt))
    if last_error:
        raise last_error
    raise RuntimeError("Feed request could not be completed")


def _parse_timestamp(value):
    """Parse ISO, RFC-2822, date-only and Unix timestamps into UTC."""
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        try:
            return datetime.fromtimestamp(value, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if isinstance(value, datetime):
        parsed = value
    else:
        raw = str(value).strip()
        if not raw:
            return None
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            try:
                parsed = email.utils.parsedate_to_datetime(raw)
            except (TypeError, ValueError, OverflowError):
                try:
                    parsed = datetime.strptime(raw[:10], "%Y-%m-%d")
                except ValueError:
                    return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def is_recent_timestamp(value, lookback_hours=12, now=None):
    """Return True only for a valid timestamp inside the lookback window."""
    published = _parse_timestamp(value)
    current = _parse_timestamp(now) if now is not None else datetime.now(timezone.utc)
    if published is None or current is None:
        return False
    cutoff = current - timedelta(hours=max(0, float(lookback_hours)))
    return cutoff <= published <= current + timedelta(minutes=5)


def feed_published_at(entry):
    """Read the best publication/update date available in a parsed RSS/Atom entry."""
    for key in ("published_parsed", "updated_parsed", "created_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return datetime.fromtimestamp(
                    calendar.timegm(parsed), tz=timezone.utc
                ).isoformat()
            except (TypeError, ValueError, OverflowError, OSError):
                pass
    for key in ("published", "updated", "created", "date", "dc:date"):
        parsed = _parse_timestamp(entry.get(key))
        if parsed:
            return parsed.isoformat()
    return ""


def _clean_text(value, limit=1200):
    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)[:limit]


def _fetch_feed(feed_url, lookback_hours):
    response = request_with_retry(
        feed_url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
        },
        timeout=REQUEST_TIMEOUT,
    )
    parsed = feedparser.parse(response.content)
    if getattr(parsed, "bozo", False) and not parsed.entries:
        raise ValueError(f"Invalid or empty feed: {parsed.bozo_exception}")
    source_name = parsed.feed.get("title", feed_url)
    articles, skipped = [], 0
    for entry in parsed.entries:
        published = feed_published_at(entry)
        if not is_recent_timestamp(published, lookback_hours):
            skipped += 1
            continue
        title = (entry.get("title") or "").strip()
        link = entry.get("link", "")
        excerpt = _clean_text(entry.get("summary", "") or entry.get("description", ""))
        if title and link:
            articles.append({
                "title": title, "link": link, "source": source_name,
                "excerpt": excerpt, "published": published, "item_kind": "news",
            })
        else:
            skipped += 1
    print(
        f"Extra feed {feed_url}: {len(articles)} fresh items; "
        f"skipped {skipped} stale, undated, or malformed items"
    )
    return articles


def fetch_extra_articles(lookback_hours=12):
    articles = []
    for feed_url in EXTRA_FEEDS:
        try:
            articles.extend(_fetch_feed(feed_url, lookback_hours))
        except Exception as exc:
            print(f"Extra feed unavailable {feed_url}: {exc}")
    return articles


def _relative_age_to_timestamp(text, now=None):
    """Convert AlphaSignal's visible 'N hr ago' label into an approximate UTC date."""
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    current = current.astimezone(timezone.utc)
    match = _RELATIVE_AGE_RE.search(text or "")
    if not match:
        return "", ""
    label = match.group(0)
    lowered = label.lower()
    if "just now" in lowered or "moment" in lowered:
        delta = timedelta(seconds=0)
    else:
        amount_match = re.search(r"\d+", lowered)
        if not amount_match:
            return "", ""
        amount = int(amount_match.group(0))
        unit = lowered[amount_match.end():].strip().split()[0]
        if unit in {"m", "min", "mins", "minute", "minutes"}:
            delta = timedelta(minutes=amount)
        elif unit in {"h", "hr", "hrs", "hour", "hours"}:
            delta = timedelta(hours=amount)
        elif unit in {"d", "day", "days"}:
            delta = timedelta(days=amount)
        elif unit in {"w", "wk", "wks", "week", "weeks"}:
            delta = timedelta(weeks=amount)
        else:
            return "", ""
    return (current - delta).isoformat(), label


def _find_alphasignal_card(heading):
    for parent in heading.parents:
        if getattr(parent, "name", "") in {"body", "html"}:
            break
        text = parent.get_text(" ", strip=True)
        if len(text) > 2500:
            continue
        # Do not let an undated card inherit another card's timestamp from a shared wrapper.
        if len(parent.find_all(["h2", "h3"])) > 1:
            continue
        if _RELATIVE_AGE_RE.search(text) and parent.find("p"):
            return parent
    return None


def fetch_alphasignal_latest(lookback_hours=12, limit=20):
    """
    Parse AlphaSignal's live Latest page, not its default/top-ranked landing page.
    The page exposes relative ages; these are converted to approximate UTC timestamps.
    """
    articles, skipped, seen_titles = [], 0, set()
    try:
        response = request_with_retry(
            ALPHASIGNAL_LATEST_URL,
            headers={
                "User-Agent": BROWSER_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9",
            },
            timeout=REQUEST_TIMEOUT,
        )
        soup = BeautifulSoup(response.text, "html.parser")
        headings = soup.find_all(["h2", "h3"])
        now = datetime.now(timezone.utc)
        for heading in headings:
            title = _clean_text(heading.get_text(" ", strip=True), 300)
            if not title or title.casefold() in seen_titles:
                continue
            card = _find_alphasignal_card(heading)
            if card is None:
                skipped += 1
                continue
            card_text = card.get_text(" ", strip=True)
            published, age_label = _relative_age_to_timestamp(card_text, now=now)
            if not published or not is_recent_timestamp(published, lookback_hours, now=now):
                skipped += 1
                continue
            anchor = heading.find("a", href=True)
            if anchor is None:
                anchor = card.find("a", href=True)
            if anchor is None:
                skipped += 1
                continue
            link = urljoin("https://alphasignal.ai/", anchor.get("href", "").strip())
            paragraphs = [
                _clean_text(node.get_text(" ", strip=True), 1200)
                for node in card.find_all("p")
            ]
            summary = next(
                (paragraph for paragraph in paragraphs
                 if paragraph and paragraph.casefold() != title.casefold()),
                "",
            )
            if not link or not title:
                skipped += 1
                continue
            excerpt = summary or "AlphaSignal latest story; no separate summary was exposed."
            excerpt += (
                f" AlphaSignal page age: {age_label}. "
                "This is a curated secondary source; verify important claims against the linked source."
            )
            articles.append({
                "title": title, "link": link, "source": "AlphaSignal Latest",
                "excerpt": excerpt, "published": published, "item_kind": "news",
            })
            seen_titles.add(title.casefold())
            if len(articles) >= limit:
                break
        print(
            f"AlphaSignal latest parser: {len(articles)} fresh stories; "
            f"skipped {skipped} stale, undated, or unparseable cards "
            f"(scanned {len(headings)} headings)"
        )
    except Exception as exc:
        print(f"AlphaSignal latest parser unavailable: {exc}")
    return articles


def fetch_reddit_locallama(lookback_hours=12, limit=50):
    """Read recent LocalLLaMA posts from Reddit JSON and use created_utc for freshness."""
    articles, skipped = [], 0
    try:
        response = request_with_retry(
            REDDIT_NEW_URL,
            headers={"User-Agent": USER_AGENT, "Accept": "application/json"},
            timeout=REQUEST_TIMEOUT,
        )
        payload = response.json()
        children = (payload.get("data") or {}).get("children") or []
        for child in children[:limit]:
            post = child.get("data") or {}
            published_value = post.get("created_utc")
            published = (
                datetime.fromtimestamp(float(published_value), tz=timezone.utc).isoformat()
                if published_value is not None else ""
            )
            if not is_recent_timestamp(published, lookback_hours):
                skipped += 1
                continue
            title = (post.get("title") or "").strip()
            permalink = post.get("permalink") or ""
            if not permalink:
                post_id = post.get("id")
                permalink = f"/r/LocalLLaMA/comments/{post_id}/" if post_id else ""
            if not title or not permalink:
                skipped += 1
                continue
            excerpt = _clean_text(post.get("selftext") or "", 1000)
            if post.get("url_overridden_by_dest"):
                excerpt = (excerpt + " " if excerpt else "") + (
                    f"Linked URL: {post['url_overridden_by_dest']}"
                )
            excerpt += (
                f" Reddit score: {post.get('score', 'unknown')}; "
                f"comments: {post.get('num_comments', 'unknown')}. "
                "Community discussion; not independently verified."
            )
            articles.append({
                "title": title,
                "link": urljoin("https://www.reddit.com", permalink),
                "source": "Reddit r/LocalLLaMA",
                "excerpt": excerpt[:1200],
                "published": published,
                "item_kind": "community_post",
            })
        print(
            f"Reddit LocalLLaMA: {len(articles)} fresh posts; "
            f"skipped {skipped} stale, undated, or malformed posts"
        )
    except Exception as exc:
        print(f"Reddit LocalLLaMA JSON unavailable: {exc}")
    return articles


def fetch_huggingface_trending(limit=30):
    articles = []
    try:
        response = request_with_retry(
            "https://huggingface.co/api/models",
            params=[
                ("sort", "trendingScore"), ("direction", "-1"), ("limit", str(limit)),
                ("expand[]", "downloads"), ("expand[]", "likes"),
                ("expand[]", "createdAt"), ("expand[]", "lastModified"),
                ("expand[]", "trendingScore"), ("expand[]", "pipeline_tag"), ("expand[]", "sha"),
            ],
            headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT,
        )
        for model in response.json():
            model_id = model.get("modelId") or model.get("id")
            if not model_id:
                continue
            task = model.get("pipeline_tag") or "unknown"
            excerpt = (
                f"Trending score: {model.get('trendingScore', 'unknown')}; "
                f"downloads: {model.get('downloads', 'unknown')}; "
                f"likes: {model.get('likes', 'unknown')}; task: {task}; "
                f"created: {model.get('createdAt', 'unknown')}; "
                f"last modified: {model.get('lastModified', 'unknown')}. "
                "Daily trending snapshot: current popularity signal, not proof of a new release."
            )
            articles.append({
                "title": f"Hugging Face trending model: {model_id}",
                "link": f"https://huggingface.co/{model_id}",
                "source": "Hugging Face Models (Daily Trending)",
                "excerpt": excerpt,
                "published": "",
                "item_kind": "daily_trend",
            })
        print(f"Hugging Face Models: {len(articles)} current trending models")
    except Exception as exc:
        print(f"Hugging Face models API unavailable: {exc}")
    return articles


def fetch_huggingface_papers(limit=30, lookback_hours=12):
    """Collect only genuinely recent papers; trending rank alone is not freshness."""
    articles, skipped = [], 0
    try:
        response = request_with_retry(
            "https://huggingface.co/api/daily_papers",
            params={"p": 0, "limit": limit, "sort": "trending"},
            headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT,
        )
        for row in response.json():
            if not isinstance(row, dict):
                skipped += 1
                continue
            paper = row.get("paper", row)
            if not isinstance(paper, dict):
                skipped += 1
                continue
            paper_id = paper.get("id") or paper.get("paper_id")
            title = paper.get("title") or row.get("title")
            published = (
                paper.get("publishedAt") or row.get("publishedAt")
                or paper.get("published_at") or row.get("published_at")
            )
            if not paper_id or not title or not is_recent_timestamp(published, lookback_hours):
                skipped += 1
                continue
            abstract = paper.get("summary") or paper.get("abstract") or row.get("summary") or ""
            articles.append({
                "title": title, "link": f"https://huggingface.co/papers/{paper_id}",
                "source": "Hugging Face Papers (Recent Research)",
                "excerpt": _clean_text(abstract), "published": _parse_timestamp(published).isoformat(),
                "item_kind": "research_paper",
            })
    except Exception as exc:
        print(f"Hugging Face papers API unavailable: {exc}")
    print(
        f"Hugging Face Papers: {len(articles)} recent papers; "
        f"skipped {skipped} stale, undated, or malformed items"
    )
    return articles


def fetch_github_trending():
    """Scrape GitHub's public Trending page; this is a daily popularity snapshot."""
    articles = []
    url = "https://github.com/trending?since=daily"
    try:
        response = request_with_retry(
            url,
            headers={"User-Agent": BROWSER_USER_AGENT, "Accept": "text/html"},
            timeout=REQUEST_TIMEOUT,
        )
        soup = BeautifulSoup(response.text, "html.parser")
        for card in soup.select("article.Box-row"):
            heading = card.select_one("h2 a")
            if not heading:
                continue
            path = heading.get("href", "").strip()
            if not path.startswith("/"):
                continue
            repo_name = _clean_text(heading.get_text(" ", strip=True), 200)
            description_node = card.select_one("p")
            description = _clean_text(
                description_node.get_text(" ", strip=True) if description_node else ""
            )
            language_node = card.select_one('[itemprop="programmingLanguage"]')
            language = _clean_text(
                language_node.get_text(" ", strip=True) if language_node else ""
            )
            stars_node = card.select_one('a[href$="/stargazers"]')
            stars = _clean_text(
                stars_node.get_text(" ", strip=True) if stars_node else ""
            )
            excerpt = description or "Repository is currently trending on GitHub."
            if language:
                excerpt += f" Language: {language}."
            if stars:
                excerpt += f" Stars: {stars}."
            articles.append({
                "title": f"GitHub Trending: {repo_name}",
                "link": f"https://github.com{path}",
                "source": "GitHub Trending (Daily)",
                "excerpt": (
                    excerpt + " Daily trending snapshot: currently popular on GitHub; "
                    "this does not mean the repository was newly created."
                ),
                "published": "",
                "item_kind": "daily_trend",
            })
        print(f"GitHub Trending: {len(articles)} repositories in daily snapshot")
    except Exception as exc:
        print(f"GitHub Trending unavailable: {exc}")
    return articles


def fetch_all_extra_articles(lookback_hours=12):
    articles = fetch_alphasignal_latest(lookback_hours=lookback_hours)
    articles.extend(fetch_extra_articles(lookback_hours))
    articles.extend(fetch_reddit_locallama(lookback_hours=lookback_hours))
    articles.extend(fetch_huggingface_trending())
    articles.extend(fetch_huggingface_papers(lookback_hours=lookback_hours))
    articles.extend(fetch_github_trending())
    return articles
