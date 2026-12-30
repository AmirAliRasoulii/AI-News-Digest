import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import extra_sources


class ExtraSourceTests(unittest.TestCase):
    def test_curated_feed_catalog_covers_ai_and_core_software_engineering(self):
        expected = {
            "https://latent.space/feeds/news.xml",
            "https://charonhub.deeplearning.ai/rss/",
            "https://importai.substack.com/feed",
            "https://thegradient.pub/rss/",
            "https://huyenchip.com/feed.xml",
            "https://openai.com/news/engineering/rss.xml",
            "https://vllm.ai/blog/rss.xml",
            "https://ollama.com/blog/rss.xml",
            "https://blog.langchain.dev/rss.xml",
            "https://feed.infoq.com/",
            "https://martinfowler.com/feed.atom",
            "https://newsletter.pragmaticengineer.com/feed",
            "https://thenewstack.io/feed/",
            "https://blog.cloudflare.com/rss/",
            "https://github.blog/changelog/feed/",
        }
        self.assertTrue(expected.issubset(set(extra_sources.EXTRA_FEEDS)))
        self.assertEqual(len(extra_sources.EXTRA_FEEDS), len(set(extra_sources.EXTRA_FEEDS)))
        self.assertTrue(all(url.startswith("https://") for url in extra_sources.EXTRA_FEEDS))

    def test_github_trending_parser_extracts_repositories(self):
        html = """
        <article class="Box-row">
          <h2><a href="/owner/project"> owner / project </a></h2>
          <p>A useful open source AI project.</p>
          <span itemprop="programmingLanguage">Python</span>
          <a href="/owner/project/stargazers">1,234</a>
        </article>
        """
        response = Mock()
        response.text = html
        response.raise_for_status.return_value = None
        with patch.object(extra_sources.requests, "get", return_value=response):
            items = extra_sources.fetch_github_trending()
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["link"], "https://github.com/owner/project")
        self.assertEqual(items[0]["source"], "GitHub Trending (Daily)")
        self.assertEqual(items[0]["item_kind"], "daily_trend")
        self.assertIn("Python", items[0]["excerpt"])

    def test_huggingface_trending_uses_stable_model_url(self):
        response = Mock()
        response.json.return_value = [{
            "modelId": "org/example-model",
            "sha": "abcdef123",
            "trendingScore": 12.5,
            "downloads": 1000,
            "likes": 50,
            "pipeline_tag": "text-generation",
        }]
        response.raise_for_status.return_value = None
        with patch.object(extra_sources.requests, "get", return_value=response):
            items = extra_sources.fetch_huggingface_trending(limit=1)
        self.assertEqual(items[0]["link"], "https://huggingface.co/org/example-model")
        self.assertIn("Trending score: 12.5", items[0]["excerpt"])

    def test_huggingface_papers_api_uses_trending_sort_and_maps_result(self):
        response = Mock()
        response.json.return_value = [{
            "paper": {
                "id": "2601.12345",
                "title": "A new paper",
                "summary": "Paper abstract",
                "publishedAt": datetime.now(timezone.utc).isoformat(),
            }
        }]
        response.raise_for_status.return_value = None
        with patch.object(extra_sources.requests, "get", return_value=response) as get:
            items = extra_sources.fetch_huggingface_papers(limit=5)
        self.assertEqual(items[0]["link"], "https://huggingface.co/papers/2601.12345")
        self.assertEqual(items[0]["source"], "Hugging Face Papers (Recent Research)")
        self.assertEqual(items[0]["item_kind"], "research_paper")
        self.assertEqual(get.call_args.kwargs["params"]["sort"], "trending")


    def test_alphasignal_latest_parser_extracts_fresh_story_and_uses_latest_sort(self):
        html = """
        <div class="story-card">
          <div>AlphaSignal · 1 hr ago</div>
          <h2><a href="/paper/fresh-ai-paper">Fresh AI research update</a></h2>
          <p>A concise description of a new AI research result.</p>
          <span>Upvote 120</span>
        </div>
        <div class="story-card">
          <div>AlphaSignal · 20 hr ago</div>
          <h2><a href="/news/old-story">Old story outside the window</a></h2>
          <p>This story is too old for the current digest.</p>
        </div>
        <div class="story-card">
          <div>AlphaSignal</div>
          <h2><a href="/news/undated-story">Story without a date</a></h2>
          <p>This story has no visible publication age.</p>
        </div>
        """
        response = Mock()
        response.text = html
        response.raise_for_status.return_value = None
        with patch.object(extra_sources, "request_with_retry", return_value=response) as get:
            items = extra_sources.fetch_alphasignal_latest(lookback_hours=12)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "Fresh AI research update")
        self.assertEqual(items[0]["link"], "https://alphasignal.ai/paper/fresh-ai-paper")
        self.assertEqual(items[0]["source"], "AlphaSignal Latest")
        self.assertEqual(items[0]["item_kind"], "news")
        self.assertIn("1 hr ago", items[0]["excerpt"])
        self.assertEqual(get.call_args.args[0], "https://alphasignal.ai/?sort=latest")

    def test_relative_age_parser_handles_minutes_hours_and_days(self):
        now = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)
        minutes, _ = extra_sources._relative_age_to_timestamp("AlphaSignal · 15 min ago", now)
        hours, _ = extra_sources._relative_age_to_timestamp("AlphaSignal · 2 hr ago", now)
        days, _ = extra_sources._relative_age_to_timestamp("AlphaSignal · 1 day ago", now)
        self.assertEqual(extra_sources._parse_timestamp(minutes), datetime(2026, 12, 29, 11, 45, tzinfo=timezone.utc))
        self.assertEqual(extra_sources._parse_timestamp(hours), datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc))
        self.assertEqual(extra_sources._parse_timestamp(days), datetime(2026, 12, 28, 12, 0, tzinfo=timezone.utc))

    def test_reddit_locallama_json_filters_old_posts_and_uses_created_utc(self):
        recent_time = datetime.now(timezone.utc).timestamp() - 1800
        old_time = datetime(2023, 9, 12, tzinfo=timezone.utc).timestamp()
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = {
            "data": {"children": [
                {"data": {
                    "title": "New vLLM discussion",
                    "created_utc": recent_time,
                    "permalink": "/r/LocalLLaMA/comments/new1/post/",
                    "selftext": "Useful implementation discussion",
                    "score": 42,
                    "num_comments": 8,
                }},
                {"data": {
                    "title": "Old LocalLLaMA post",
                    "created_utc": old_time,
                    "permalink": "/r/LocalLLaMA/comments/old1/post/",
                }},
            ]}
        }
        with patch.object(extra_sources, "request_with_retry", return_value=response):
            items = extra_sources.fetch_reddit_locallama(lookback_hours=12)
        self.assertEqual(len(items), 1)
        self.assertEqual(items[0]["title"], "New vLLM discussion")
        self.assertEqual(items[0]["link"], "https://www.reddit.com/r/LocalLLaMA/comments/new1/post/")
        self.assertEqual(items[0]["item_kind"], "community_post")

    def test_feed_published_at_supports_rfc2822_fallback(self):
        published = extra_sources.feed_published_at({
            "published": "Tue, 29 Dec 2026 10:00:00 GMT"
        })
        self.assertEqual(published, "2026-12-29T10:00:00+00:00")

    def test_reddit_old_rss_endpoint_is_not_in_generic_feed_list(self):
        self.assertFalse(any("reddit.com" in url for url in extra_sources.EXTRA_FEEDS))
        self.assertIn("new.json", extra_sources.REDDIT_NEW_URL)


    def test_feed_429_retry_after_is_respected(self):
        first=Mock();first.status_code=429;first.headers={"Retry-After":"3"}
        second=Mock();second.status_code=200;second.headers={}
        with patch.object(extra_sources.requests,"get",side_effect=[first,second]) as get, \
             patch.object(extra_sources.time,"sleep") as sleep:
            response=extra_sources.request_with_retry("https://feed.example/rss",attempts=2)
        self.assertIs(response,second)
        self.assertEqual(get.call_count,2)
        sleep.assert_called_once_with(3.0)

    def test_feed_retry_after_over_local_wait_limit_stops(self):
        response=Mock();response.status_code=429;response.headers={"Retry-After":"9"}
        with patch.object(extra_sources.requests,"get",return_value=response) as get, \
             patch.object(extra_sources.time,"sleep") as sleep, \
             self.assertRaisesRegex(RuntimeError,"8-second"):
            extra_sources.request_with_retry("https://feed.example/rss",attempts=3)
        self.assertEqual(get.call_count,1)
        sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
