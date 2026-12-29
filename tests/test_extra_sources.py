import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import extra_sources


class ExtraSourceTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
