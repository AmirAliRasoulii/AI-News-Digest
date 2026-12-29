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

    def test_openai_compatible_batch_has_no_fixed_output_story_cap_and_preserves_original_url(self):
        candidates = [{
            "title": f"Original title {i}",
            "link": f"https://example.com/{i}",
            "source": "Test source",
            "excerpt": "A sufficiently detailed test excerpt.",
            "published": "",
        } for i in range(12)]

        response_data = {
            "choices": [{
                "message": {
                    "content": json.dumps([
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
                }
            }]
        }
        mock_response = Mock()
        mock_response.ok = True
        mock_response.json.return_value = response_data

        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://api.example.com/v1"), \
             patch.object(digest, "LLM_MODEL", "test-model"), \
             patch.object(digest, "LLM_BATCH_SIZE", 25), \
             patch.object(digest.requests, "post", return_value=mock_response), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm(candidates)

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

    def test_validate_configuration_accepts_all_required_telegram_settings(self):
        env = {
            "LLM_API_KEY": "test-key",
            "TELEGRAM_BOT_TOKEN": "test-token",
            "TELEGRAM_CHAT_ID": "123456",
        }
        with patch.dict(os.environ, env, clear=True), \
             patch.object(digest, "DELIVERY_METHOD", "telegram"):
            digest.validate_configuration()

    def test_validate_configuration_names_missing_settings_without_values(self):
        env = {
            "LLM_API_KEY": "test-key",
            "TELEGRAM_BOT_TOKEN": "   ",
            "TELEGRAM_CHAT_ID": "",
        }
        with patch.dict(os.environ, env, clear=True), \
             patch.object(digest, "DELIVERY_METHOD", "telegram"):
            with self.assertRaisesRegex(
                RuntimeError,
                "TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID",
            ):
                digest.validate_configuration()

    def test_workflow_expressions_are_not_escaped(self):
        with open(".github/workflows/news-digest.yml", "r", encoding="utf-8") as file:
            workflow = file.read()
        self.assertNotIn(chr(92) + chr(36) + "{{", workflow)
        self.assertIn(chr(36) + "{{ secrets.LLM_API_KEY }}", workflow)
        self.assertIn(chr(36) + "{{ secrets.TELEGRAM_BOT_TOKEN }}", workflow)
        self.assertIn("vars.LLM_BASE_URL", workflow)
        self.assertIn("vars.LLM_MODEL", workflow)
        self.assertIn("https://api.gapgpt.app/v1", workflow)
        self.assertIn("deepseek-v4.1-flash", workflow)
        self.assertIn('LLM_BATCH_SIZE: "1"', workflow)
        self.assertIn('timeout-minutes: 60', workflow)
        self.assertIn("Validate required repository secrets", workflow)
        self.assertIn("TELEGRAM_CHAT_ID", workflow)
        self.assertIn('cron: "17 0,8,16 * * *"', workflow)

    def test_duplicate_and_malformed_llm_items_are_ignored(self):
        candidate = {
            "title": "Original title",
            "link": "https://example.com/story",
            "source": "Test source",
            "excerpt": "A short excerpt.",
            "published": "",
        }
        response_data = {
            "choices": [{
                "message": {
                    "content": json.dumps([
                        {
                            "index": 0, "keep": True, "importance_score": 8.5,
                            "title_fa": "اولین پاسخ", "summary_fa": "خلاصه",
                            "why_it_matters_fa": "اهمیت", "technical_note_fa": "فنی",
                            "developer_value_fa": "کاربرد", "confidence": 95,
                        },
                        {
                            "index": 0, "keep": True, "importance_score": 9.9,
                            "title_fa": "پاسخ تکراری",
                        },
                        "not-an-object",
                    ], ensure_ascii=False)
                }
            }]
        }
        mock_response = Mock()
        mock_response.ok = True
        mock_response.json.return_value = response_data
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest.requests, "post", return_value=mock_response), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm([candidate])
        self.assertEqual(len(stories), 1)
        self.assertEqual(stories[0]["title"], "اولین پاسخ")
        self.assertEqual(processed, ["https://example.com/story"])

    def test_format_message_bounds_model_text_and_preserves_html(self):
        message = digest.format_message([{
            "title": "خبر",
            "original_title": "عنوان اصلی",
            "source": "منبع",
            "summary": "x" * 5000,
            "why_it_matters": "y" * 1000,
            "technical_note": "z" * 1000,
            "developer_value": "v" * 1000,
            "category": "Models",
            "importance_score": 8,
            "confidence": 95,
            "evidence_type": "verified_source",
            "link": "https://example.com/story?a=1&b=2",
        }])
        self.assertLessEqual(len(message), 3900)
        self.assertIn("x" * 700, message)
        self.assertNotIn("x" * 701, message)
        self.assertTrue(message.endswith("</a>"))

    def test_chunk_message_refuses_to_cut_through_html(self):
        oversized = "<b>" + ("x" * 200) + "</b>"
        with self.assertRaises(ValueError):
            digest._chunk_message(oversized, limit=100)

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


    def test_llm_403_fails_fast_instead_of_being_reported_as_success(self):
        candidate = {
            "title": "Test story",
            "link": "https://example.com/story",
            "source": "Test source",
            "excerpt": "A short excerpt.",
            "published": "",
        }
        mock_response = Mock()
        mock_response.ok = False
        mock_response.status_code = 403
        mock_response.text = '{"error":"model access denied"}'
        post = Mock(return_value=mock_response)
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://api.example.com/v1"), \
             patch.object(digest, "LLM_MODEL", "test-model"), \
             patch.object(digest.requests, "post", post):
            with self.assertRaisesRegex(RuntimeError, "HTTP 403"):
                digest.summarize_with_llm([candidate])
        self.assertEqual(post.call_count, 1)

    def test_llm_request_uses_configurable_base_url_model_and_bearer_auth(self):
        candidate = {
            "title": "Test story",
            "link": "https://example.com/story",
            "source": "Test source",
            "excerpt": "A short excerpt.",
            "published": "",
        }
        response_data = {
            "choices": [{
                "message": {
                    "content": json.dumps([{
                        "index": 0, "keep": False, "importance_score": 2,
                        "confidence": 90,
                    }])
                }
            }]
        }
        mock_response = Mock()
        mock_response.ok = True
        mock_response.json.return_value = response_data
        post = Mock(return_value=mock_response)
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://custom.example/v1"), \
             patch.object(digest, "LLM_MODEL", "custom-model"), \
             patch.object(digest.requests, "post", post), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm([candidate])
        self.assertEqual(stories, [])
        self.assertEqual(processed, ["https://example.com/story"])
        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://custom.example/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer test-key")
        self.assertEqual(kwargs["json"]["model"], "custom-model")



    def test_single_article_mode_sends_one_candidate_per_api_request(self):
        candidates = [{
            "title": f"Original title {i}",
            "link": f"https://example.com/{i}",
            "source": "Test source",
            "excerpt": "A short excerpt.",
            "published": "",
        } for i in range(3)]

        responses = []
        for _ in candidates:
            response = Mock()
            response.ok = True
            response.json.return_value = {
                "choices": [{
                    "message": {
                        "content": json.dumps([{
                            "index": 0, "keep": False,
                            "importance_score": 2, "confidence": 90,
                        }])
                    }
                }]
            }
            responses.append(response)

        post = Mock(side_effect=responses)
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://api.gapgpt.app/v1"), \
             patch.object(digest, "LLM_MODEL", "deepseek-v4.1-flash"), \
             patch.object(digest, "LLM_BATCH_SIZE", 1), \
             patch.object(digest.requests, "post", post), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm(candidates)

        self.assertEqual(stories, [])
        self.assertEqual(processed, [candidate["link"] for candidate in candidates])
        self.assertEqual(post.call_count, 3)
        for call in post.call_args_list:
            user_content = call.kwargs["json"]["messages"][1]["content"]
            submitted_items = json.loads(user_content.split("\n", 1)[1])
            self.assertEqual(len(submitted_items), 1)
        self.assertEqual(post.call_args_list[0].kwargs["json"]["model"], "deepseek-v4.1-flash")



if __name__ == "__main__":
    unittest.main()
