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

def fetch_huggingface_trending(limit=12):
    """Fetch currently trending public models from the Hugging Face Hub API."""
    import requests
    from html import unescape
    articles = []
    try:
        response = requests.get(
            "https://huggingface.co/api/models",
            params={"sort":"trendingScore","direction":"-1","limit":limit},
            headers={"User-Agent":"AI-News-Digest/1.0"},
            timeout=20,
        )
        response.raise_for_status()
        for model in response.json():
            model_id = model.get("modelId") or model.get("id")
            if not model_id:
                continue
            articles.append({
                "title": f"Hugging Face trending model: {model_id}",
                "link": f"https://huggingface.co/{model_id}",
                "source": "Hugging Face Models",
                "excerpt": "Trending public model on Hugging Face Hub. "
                           f"Downloads: {model.get('downloads','unknown')}; "
                           f"likes: {model.get('likes','unknown')}.",
            })
    except Exception as exc:
        print(f"Hugging Face models API unavailable: {exc}")
    return articles


def fetch_huggingface_papers(limit=12):
    """Fetch recent daily papers from Hugging Face's public papers API."""
    import requests
    articles = []
    try:
        response = requests.get(
            "https://huggingface.co/api/daily_papers",
            params={"limit":limit},
            headers={"User-Agent":"AI-News-Digest/1.0"},
            timeout=20,
        )
        response.raise_for_status()
        for paper in response.json():
            paper_data = paper.get("paper", paper)
            paper_id = paper_data.get("id") or paper_data.get("paper_id")
            title = paper_data.get("title")
            if not paper_id or not title:
                continue
            abstract = paper_data.get("summary") or paper_data.get("abstract") or ""
            articles.append({
                "title": title,
                "link": f"https://huggingface.co/papers/{paper_id}",
                "source": "Hugging Face Papers",
                "excerpt": abstract[:300],
            })
    except Exception as exc:
        print(f"Hugging Face papers API unavailable: {exc}")
    return articles


def fetch_github_trending_ai(limit=12):
    """Approximate GitHub Trending using the public repository search API."""
    import requests
    from datetime import date, timedelta
    articles = []
    since = (date.today() - timedelta(days=7)).isoformat()
    queries = [
        f'topic:llm created:>={since}',
        f'topic:generative-ai created:>={since}',
        f'topic:machine-learning created:>={since}',
    ]
    seen = set()
    try:
        for query in queries:
            response = requests.get(
                "https://api.github.com/search/repositories",
                params={"q":query,"sort":"stars","order":"desc","per_page":limit},
                headers={"Accept":"application/vnd.github+json",
                         "User-Agent":"AI-News-Digest/1.0"},
                timeout=20,
            )
            response.raise_for_status()
            for repo in response.json().get("items", []):
                url = repo.get("html_url")
                if not url or url in seen:
                    continue
                seen.add(url)
                articles.append({
                    "title": f"GitHub project: {repo.get('full_name','')}",
                    "link": url,
                    "source": "GitHub AI Trending",
                    "excerpt": (repo.get("description") or "New AI-related open-source repository.")
                               + f" Stars: {repo.get('stargazers_count',0)}.",
                })
        articles.sort(
            key=lambda item: int(item["excerpt"].rsplit("Stars: ",1)[-1].rstrip("."))
            if "Stars: " in item["excerpt"] else 0,
            reverse=True,
        )
    except Exception as exc:
        print(f"GitHub repository search unavailable: {exc}")
    return articles[:limit]


def fetch_all_extra_articles(lookback_hours=36):
    articles = fetch_extra_articles(lookback_hours)
    articles.extend(fetch_huggingface_trending())
    articles.extend(fetch_huggingface_papers())
    articles.extend(fetch_github_trending_ai())
    return articles
