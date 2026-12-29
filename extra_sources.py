"""
AI-focused sources for AI News Digest.
Each source is isolated and uses explicit request timeouts.
"""
import calendar
from datetime import datetime, timezone, timedelta

def _parse_timestamp(value):
    """Parse common ISO timestamps into UTC; return None for missing/invalid dates."""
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
    # Small tolerance accommodates clock skew without admitting genuinely old items.
    return cutoff <= published <= current + timedelta(minutes=5)


import feedparser
import requests
from bs4 import BeautifulSoup

USER_AGENT = "AI-News-Digest/1.0 (+https://github.com/AmirAliRasoulii/AI-News-Digest)"
REQUEST_TIMEOUT = 20

EXTRA_FEEDS = [
    "https://alphasignal.ai/feed.xml",
    "https://huggingface.co/blog/feed.xml",
    "https://www.reddit.com/r/LocalLLaMA/.rss?limit=50",
    "https://www.producthunt.com/feed?category=artificial-intelligence",
    "https://the-decoder.com/feed/",
    "https://simonwillison.net/atom/everything/",
    "https://research.google/blog/rss/",
    "https://deepmind.google/blog/rss.xml",
]


def _clean_text(value, limit=1200):
    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)[:limit]


def _published_at(entry):
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if not parsed:
        return ""
    try:
        return datetime.fromtimestamp(calendar.timegm(parsed), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OverflowError):
        return ""


def _fetch_feed(feed_url, lookback_hours):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    response = requests.get(feed_url, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    parsed = feedparser.parse(response.content)
    if getattr(parsed, "bozo", False) and not parsed.entries:
        raise ValueError(f"Invalid or empty feed: {parsed.bozo_exception}")
    source_name = parsed.feed.get("title", feed_url)
    articles = []
    skipped = 0
    for entry in parsed.entries:
        published = _published_at(entry)
        if not is_recent_timestamp(published, lookback_hours):
            skipped += 1
            continue
        title, link = (entry.get("title") or "").strip(), entry.get("link", "")
        excerpt = _clean_text(entry.get("summary", "") or entry.get("description", ""))
        if title and link:
            articles.append({
                "title": title, "link": link, "source": source_name,
                "excerpt": excerpt, "published": published, "item_kind": "news",
            })
    if skipped:
        print(f"Feed {source_name}: skipped {skipped} stale or undated items")
    return articles


def fetch_extra_articles(lookback_hours=12):
    articles = []
    for feed_url in EXTRA_FEEDS:
        try:
            found = _fetch_feed(feed_url, lookback_hours)
            print(f"Extra feed {feed_url}: {len(found)} items")
            articles.extend(found)
        except Exception as exc:
            print(f"Extra feed unavailable {feed_url}: {exc}")
    return articles


def fetch_huggingface_trending(limit=30):
    articles = []
    try:
        response = requests.get(
            "https://huggingface.co/api/models",
            params=[
                ("sort", "trendingScore"), ("direction", "-1"), ("limit", str(limit)),
                ("expand[]", "downloads"), ("expand[]", "likes"),
                ("expand[]", "createdAt"), ("expand[]", "lastModified"),
                ("expand[]", "trendingScore"), ("expand[]", "pipeline_tag"), ("expand[]", "sha"),
            ],
            headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        for model in response.json():
            model_id = model.get("modelId") or model.get("id")
            if not model_id:
                continue
            revision = model.get("sha")
            link = f"https://huggingface.co/{model_id}"
            task = model.get("pipeline_tag") or "unknown"
            excerpt = (
                f"Trending score: {model.get('trendingScore', 'unknown')}; "
                f"downloads: {model.get('downloads', 'unknown')}; "
                f"likes: {model.get('likes', 'unknown')}; task: {task}; "
                f"created: {model.get('createdAt', 'unknown')}; "
                f"last modified: {model.get('lastModified', 'unknown')}."
            )
            articles.append({
                "title": f"Hugging Face trending model: {model_id}",
                "link": link, "source": "Hugging Face Models (Daily Trending)",
                "excerpt": (
                    excerpt + " Daily trending snapshot: this is a current popularity signal, "
                    "not proof that the model was newly released."
                ),
                "published": model.get("createdAt") or "",
                "item_kind": "daily_trend",
            })
    except Exception as exc:
        print(f"Hugging Face models API unavailable: {exc}")
    return articles


def fetch_huggingface_papers(limit=30, lookback_hours=12):
    """Collect only genuinely recent papers; trending rank alone is not freshness."""
    articles = []
    skipped = 0
    try:
        response = requests.get(
            "https://huggingface.co/api/daily_papers",
            params={"p": 0, "limit": limit, "sort": "trending"},
            headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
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
            # Fail closed: an undated paper or an old paper resurfacing in Trending
            # must not be presented as a new research update.
            if not paper_id or not title or not is_recent_timestamp(published, lookback_hours):
                skipped += 1
                continue
            abstract = paper.get("summary") or paper.get("abstract") or row.get("summary") or ""
            articles.append({
                "title": title, "link": f"https://huggingface.co/papers/{paper_id}",
                "source": "Hugging Face Papers (Recent Research)",
                "excerpt": _clean_text(abstract), "published": published,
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
    """Scrape GitHub's public Trending page; GitHub has no official Trending REST API."""
    articles = []
    url = "https://github.com/trending?since=daily"
    try:
        response = requests.get(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; AI-News-Digest/1.0)", "Accept": "text/html"},
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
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
            description = _clean_text(description_node.get_text(" ", strip=True) if description_node else "")
            language_node = card.select_one('[itemprop="programmingLanguage"]')
            language = _clean_text(language_node.get_text(" ", strip=True) if language_node else "")
            stars_node = card.select_one('a[href$="/stargazers"]')
            stars = _clean_text(stars_node.get_text(" ", strip=True) if stars_node else "")
            excerpt = description or "Repository is currently trending on GitHub."
            if language:
                excerpt += f" Language: {language}."
            if stars:
                excerpt += f" Stars: {stars}."
            articles.append({
                "title": f"GitHub Trending: {repo_name}",
                "link": f"https://github.com{path}", "source": "GitHub Trending (Daily)",
                "excerpt": (
                    excerpt + " Daily trending snapshot: currently popular on GitHub; "
                    "this does not mean the repository was newly created."
                ),
                "published": "", "item_kind": "daily_trend",
            })
    except Exception as exc:
        print(f"GitHub Trending unavailable: {exc}")
    return articles


def fetch_all_extra_articles(lookback_hours=12):
    articles = fetch_extra_articles(lookback_hours)
    articles.extend(fetch_huggingface_trending())
    articles.extend(fetch_huggingface_papers(lookback_hours=lookback_hours))
    articles.extend(fetch_github_trending())
    return articles
