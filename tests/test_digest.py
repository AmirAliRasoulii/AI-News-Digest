import json
import os
import tempfile
import unittest
from unittest.mock import Mock, patch

import digest


class DigestTests(unittest.TestCase):
    def test_canonicalize_link_removes_tracking_and_fragment(self):
        self.assertEqual(
            digest.canonicalize_link(
                "https://example.com/story/?utm_source=news&id=4#section"
            ),
            "https://example.com/story?id=4",
        )

    def test_dedupe_against_seen_uses_canonical_links(self):
        with tempfile.TemporaryDirectory() as directory:
            seen_file = os.path.join(directory, "seen.json")
            with open(seen_file, "w", encoding="utf-8") as file:
                json.dump([{
                    "link": "https://example.com/story?utm_source=old",
                    "seen_at": "2026-12-29T00:00:00+00:00",
                }], file)
            with patch.object(digest, "SEEN_FILE", seen_file):
                fresh = digest.dedupe_against_seen([
                    {
                        "title": "Previously sent story",
                        "link": "https://example.com/story#top",
                        "source": "test",
                        "excerpt": "",
                    },
                    {
                        "title": "New story",
                        "link": "https://example.com/new",
                        "source": "test",
                        "excerpt": "",
                    },
                ])
        self.assertEqual(len(fresh), 1)
        self.assertEqual(fresh[0]["title"], "New story")

    def test_seen_state_keeps_recent_and_adds_new_links(self):
        with tempfile.TemporaryDirectory() as directory:
            seen_file = os.path.join(directory, "seen.json")
            with patch.object(digest, "SEEN_FILE", seen_file):
                digest.update_seen_links(["https://example.com/a?utm_source=x"])
                digest.update_seen_links(["https://example.com/a"])
                with open(seen_file, "r", encoding="utf-8") as file:
                    data = json.load(file)
        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["link"], "https://example.com/a")

    def test_gemini_batch_has_no_fixed_output_story_cap_and_preserves_original_url(self):
        candidates = [{
            "title": f"Original title {i}",
            "link": f"https://example.com/{i}",
            "source": "Test source",
            "excerpt": "A sufficiently detailed test excerpt.",
            "published": "",
        } for i in range(12)]

        response_data = {
            "candidates": [{
                "content": {
                    "parts": [{
                        "text": json.dumps([
                            {
                                "index": i,
                                "keep": True,
                                "importance_score": 8.5,
                                "category": "Developer Tools",
                                "title_fa": f"خبر {i}",
                                "summary_fa": "خلاصه فارسی",
                                "why_it_matters_fa": "اهمیت فنی",
                                "technical_note_fa": "نکته فنی",
                                "developer_value_fa": "ارزش کاربردی",
                                "confidence": 90,
                                "evidence_type": "verified_source",
                            } for i in range(12)
                        ], ensure_ascii=False)
                    }]
                }
            }]
        }
        mock_response = Mock()
        mock_response.json.return_value = response_data
        mock_response.raise_for_status.return_value = None

        with patch.object(digest, "GEMINI_API_KEY", "test-key"), \
             patch.object(digest, "GEMINI_BATCH_SIZE", 25), \
             patch.object(digest.requests, "post", return_value=mock_response):
            stories, processed = digest.summarize_with_gemini(candidates)

        self.assertEqual(len(stories), 12)
        self.assertEqual(len(processed), 12)
        self.assertEqual(stories[0]["link"], "https://example.com/0")

    def test_telegram_format_escapes_html_and_contains_persian_analysis(self):
        message = digest.format_message([{
            "title": "خبر مهم",
            "original_title": "A <B> release",
            "source": "Test & Source",
            "summary": "خلاصه",
            "why_it_matters": "اهمیت",
            "technical_note": "نکته",
            "developer_value": "کاربرد",
            "category": "Models",
            "importance_score": 8.1,
            "confidence": 95,
            "evidence_type": "verified_source",
            "link": "https://example.com/?a=1&b=2",
        }])
        self.assertIn("خلاصه", message)
        self.assertIn("A &lt;B&gt; release", message)
        self.assertIn("&amp;", message)

    def test_workflow_expressions_are_not_escaped(self):
        with open(".github/workflows/news-digest.yml", "r", encoding="utf-8") as file:
            workflow = file.read()
        self.assertNotIn(chr(92) + chr(36) + "{{", workflow)
        self.assertIn(chr(36) + "{{ secrets.GEMINI_API_KEY }}", workflow)
        self.assertIn(chr(36) + "{{ secrets.TELEGRAM_BOT_TOKEN }}", workflow)
        self.assertIn('cron: "17 0,8,16 * * *"', workflow)

    def test_message_chunking_keeps_all_story_blocks_under_limit(self):
        message = "\n\n━━━━━━━━━━━━━━━━━━\n\n".join(
            f"<b>Story {i}</b>\n" + ("x" * 1200)
            for i in range(10)
        )
        chunks = digest._chunk_message(message, limit=1500)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 1500 for chunk in chunks))
        joined = "\n".join(chunks)
        for i in range(10):
            self.assertIn(f"Story {i}", joined)


if __name__ == "__main__":
    unittest.main()
