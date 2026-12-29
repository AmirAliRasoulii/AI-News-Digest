"""
Additional AI-focused RSS sources for AI News Digest.
Keep this module isolated so individual source failures never stop the digest.
"""
import calendar
from datetime import datetime, timezone, timedelta

import feedparser

EXTRA_FEEDS = [
    "https://huggingface.co/blog/feed.xml",
    "https://www.reddit.com/r/LocalLLaMA/.rss",
    "https://the-decoder.com/feed/",
    "https://simonwillison.net/atom/everything/",
    "https://alphasignal.substack.com/feed",
    "https://www.producthunt.com/feed?category=artificial-intelligence",
    "https://research.google/blog/rss/",
    "https://deepmind.google/blog/rss.xml",
]

def fetch_extra_articles(lookback_hours=36):
    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    articles = []
    for feed_url in EXTRA_FEEDS:
        try:
            parsed = feedparser.parse(
                feed_url,
                request_headers={"User-Agent": "AI-News-Digest/1.0 (+https://github.com/AmirAliRasoulii/AI-News-Digest)"}
            )
            if getattr(parsed, "bozo", False) and not parsed.entries:
                print(f"Extra feed unavailable: {feed_url}: {parsed.bozo_exception}")
                continue
            source_name = parsed.feed.get("title", feed_url)
            for entry in parsed.entries:
                published = entry.get("published_parsed") or entry.get("updated_parsed")
                if published:
                    published_dt = datetime.fromtimestamp(
                        calendar.timegm(published), tz=timezone.utc
                    )
                    if published_dt < cutoff:
                        continue
                title = (entry.get("title") or "").strip()
                link = entry.get("link", "")
                summary = entry.get("summary", "") or entry.get("description", "")
                if not title or not link:
                    continue
                # Preserve the same lightweight, plain-text excerpt format as digest.py.
                import re
                from html import unescape
                summary = unescape(re.sub(r"<[^>]+>", " ", summary))[:300]
                articles.append({
                    "title": title,
                    "link": link,
                    "source": source_name,
                    "excerpt": summary,
                })
        except Exception as exc:
            print(f"Failed to fetch extra feed {feed_url}: {exc}")
    return articles
