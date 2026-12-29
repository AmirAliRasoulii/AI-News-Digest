import json
import os
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import Mock, patch

import digest
import extra_sources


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

        post = Mock(return_value=mock_response)
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://api.example.com/v1"), \
             patch.object(digest, "LLM_MODEL", "test-model"), \
             patch.object(digest, "LLM_BATCH_SIZE", 5), \
             patch.object(digest.requests, "post", post), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm(candidates)

        self.assertEqual(len(stories), 12)
        self.assertEqual(len(processed), 12)
        self.assertEqual(stories[0]["link"], "https://example.com/0")
        self.assertEqual(post.call_count, 3)
        submitted_counts = []
        for call in post.call_args_list:
            user_content = call.kwargs["json"]["messages"][1]["content"]
            submitted_items = json.loads(user_content.split("\n", 1)[1])
            submitted_counts.append(len(submitted_items))
        self.assertEqual(submitted_counts, [5, 5, 2])

    def test_borderline_scores_require_explicit_exceptional_approval(self):
        candidates = [{
            "title": f"Candidate {i}",
            "link": f"https://example.com/{i}",
            "source": "Test source",
            "excerpt": "A sufficiently detailed test excerpt.",
            "published": "",
        } for i in range(5)]
        results = [
            {"index": 0, "keep": True, "exceptional": True, "importance_score": 6.8,
             "title_fa": "خبر استثنایی", "summary_fa": "خلاصه",
             "why_it_matters_fa": "اثر روشن", "selection_reason_fa": "اثر عملی مشخص",
             "confidence": 90},
            {"index": 1, "keep": True, "exceptional": False, "importance_score": 6.7,
             "title_fa": "خبر معمولی", "summary_fa": "خلاصه", "confidence": 90},
            {"index": 2, "keep": True, "exceptional": True, "importance_score": 5.9,
             "title_fa": "زیر کف", "summary_fa": "خلاصه", "confidence": 90},
            {"index": 3, "keep": True, "exceptional": False, "importance_score": 7.0,
             "title_fa": "خبر استاندارد", "summary_fa": "خلاصه", "confidence": 90},
            {"index": 4, "keep": False, "exceptional": True, "importance_score": 6.6,
             "title_fa": "ردشده", "summary_fa": "خلاصه", "confidence": 90},
        ]
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps(results, ensure_ascii=False)}}]
        }
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest, "LLM_BASE_URL", "https://api.example.com/v1"), \
             patch.object(digest, "LLM_MODEL", "test-model"), \
             patch.object(digest, "LLM_BATCH_SIZE", 5), \
             patch.object(digest.requests, "post", return_value=response), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm(candidates)

        self.assertEqual([story["title"] for story in stories], ["خبر استاندارد", "خبر استثنایی"])
        self.assertTrue(stories[1]["exceptional_selection"])
        self.assertEqual(stories[1]["selection_reason"], "اثر عملی مشخص")
        self.assertFalse(stories[0]["exceptional_selection"])
        self.assertEqual(len(processed), 5)

    def test_personalized_score_and_global_impact_are_preserved(self):
        candidate = {
            "title": "New coding model",
            "link": "https://example.com/ling",
            "source": "Test source",
            "excerpt": "A new model with a meaningful coding capability and benchmark results.",
            "published": "2026-12-29T10:00:00Z",
        }
        response = Mock()
        response.ok = True
        response.json.return_value = {
            "choices": [{"message": {"content": json.dumps([{
                "index": 0, "keep": True, "importance_score": 10,
                "industry_impact_score": 7, "technical_depth_score": 8.5,
                "personal_reason_fa": "قابلیت تازه Coding مستقیماً به ابزارهای توسعه مربوط است.",
                "title_fa": "مدل تازه برای Coding", "summary_fa": "خلاصه",
                "why_it_matters_fa": "اهمیت", "technical_note_fa": "در آزمون SWE-bench نتیجه مشخصی گزارش شده است.",
                "developer_value_fa": "برای توسعه‌دهندگان ابزارهای AI کاربرد دارد.",
                "confidence": 95, "evidence_type": "verified_source"
            }], ensure_ascii=False)}}]
        }
        with patch.object(digest, "LLM_API_KEY", "test-key"), \
             patch.object(digest.requests, "post", return_value=response), \
             patch.object(digest.time, "sleep"):
            stories, processed = digest.summarize_with_llm([candidate])

        self.assertEqual(len(stories), 1)
        self.assertEqual(stories[0]["importance_score"], 10)
        self.assertEqual(stories[0]["industry_impact_score"], 7)
        self.assertEqual(stories[0]["technical_depth_score"], 8.5)
        self.assertIn("SWE-bench", stories[0]["technical_note"])
        self.assertIn("Coding", stories[0]["personal_reason"])
        self.assertEqual(len(processed), 1)

    def test_format_message_shows_personal_score_and_industry_impact(self):
        message = digest.format_message([{
            "title": "مدل جدید Coding", "source": "منبع", "summary": "خلاصه",
            "why_it_matters": "اهمیت", "technical_note": "نتیجه SWE-bench",
            "developer_value": "کاربرد", "personal_reason": "به کار توسعه AI می‌آید.",
            "importance_score": 10, "industry_impact_score": 7, "technical_depth_score": 8.5,
            "confidence": 95, "evidence_type": "verified_source",
            "link": "https://example.com/ling",
        }])
        visible_message = message.translate(str.maketrans("", "", "\u200e\u200f\u2066\u2067\u2068\u2069"))
        self.assertIn("ارزش برای تو: 10.0/10", visible_message)
        self.assertIn("اثر عمومی: 7.0/10", visible_message)
        self.assertIn("عمق فنی: 8.5/10", visible_message)
        self.assertIn("چرا به کارت میاد؟", message)
        self.assertIn("SWE-bench", message)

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
        self.assertIn("&lt;", message)
        self.assertIn("&gt;", message)
        self.assertIn("release", message)
        self.assertIn("&amp;", message)

    def test_telegram_format_keeps_persian_rtl_and_latin_runs_ltr(self):
        message = digest.format_message([{
            "title": "مدل GPT-5 برای Python 3",
            "original_title": "New GPT-5 release",
            "source": "Engineering Blog",
            "summary": "در نسخه Node.js 22، API جدید منتشر شده.",
            "why_it_matters": "برای توسعه‌دهنده‌ها مفید است.",
            "technical_note": "پشتیبانی از C++ و PostgreSQL",
            "developer_value": "Backend engineers",
            "category": "AI Engineering",
            "importance_score": 9.2,
            "confidence": 95,
            "evidence_type": "verified_source",
            "link": "https://example.com/story",
        }])

        self.assertTrue(message.startswith("<b>\u200f"))
        self.assertIn("\u2066GPT-5\u2069", message)
        self.assertIn("\u2066Python 3\u2069", message)
        self.assertIn("\u2066New GPT-5 release\u2069", message)
        self.assertIn("\u2066Node.js 22\u2069", message)
        self.assertIn("\u2066PostgreSQL\u2069", message)

    def test_telegram_format_strips_untrusted_bidi_overrides(self):
        message = digest.format_message([{
            "title": "عنوان عادی",
            "summary": "متن مخرب\u202eTXT",
            "why_it_matters": "توضیح",
            "technical_note": "",
            "developer_value": "",
            "importance_score": 8,
            "confidence": 90,
            "evidence_type": "verified_source",
            "link": "https://example.com/story",
        }])
        self.assertNotIn("\u202e", message)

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
        self.assertIn('LLM_BATCH_SIZE: "5"', workflow)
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
        self.assertIn("x" * 1100, message)
        self.assertNotIn("x" * 1101, message)
        self.assertIn("📌 ماجرا چیه؟", message)
        self.assertIn("💡 چرا مهمه؟", message)
        self.assertIn("🧩 نکته فنی به زبان ساده", message)
        self.assertIn("ارزش برای تو", message)
        self.assertIn("اثر عمومی", message)
        self.assertTrue(message.endswith("</a>"))

    def test_editorial_prompt_prioritizes_plain_persian_and_explains_jargon(self):
        self.assertIn("فارسی روان، طبیعی و قابل‌فهم", digest.EDITORIAL_PROMPT)
        self.assertIn("استثنایی بودن", digest.EDITORIAL_PROMPT)
        self.assertIn("selection_reason_fa", digest.EDITORIAL_PROMPT)
        self.assertEqual(digest.MIN_IMPORTANCE_SCORE, 7.0)
        self.assertEqual(digest.REVIEW_FLOOR_SCORE, 6.0)
        self.assertIn("همان بار اول در یک عبارت کوتاه و ساده توضیح بده", digest.EDITORIAL_PROMPT)
        self.assertIn("ماجرا چیه؟", digest.EDITORIAL_PROMPT)
        self.assertIn("به درد چه کسی می‌خوره؟", digest.EDITORIAL_PROMPT)
        self.assertIn("importance_score امتیاز «ارزش این خبر برای این مخاطب» است", digest.EDITORIAL_PROMPT)
        self.assertIn("AI Agents", digest.EDITORIAL_PROMPT)
        self.assertIn("industry_impact_score", digest.EDITORIAL_PROMPT)
        self.assertIn("Benchmark", digest.EDITORIAL_PROMPT)
        self.assertIn("Core Software Engineering", digest.EDITORIAL_PROMPT)
        self.assertIn("Backend, Databases & Distributed Systems", digest.EDITORIAL_PROMPT)
        self.assertIn("technical_depth_score", digest.EDITORIAL_PROMPT)

    def test_format_message_marks_exceptional_borderline_story(self):
        message = digest.format_message([{
            "title": "خبر استثنایی",
            "source": "منبع",
            "summary": "خلاصه",
            "why_it_matters": "اهمیت",
            "technical_note": "",
            "developer_value": "کاربرد",
            "importance_score": 6.8,
            "confidence": 90,
            "exceptional_selection": True,
            "selection_reason": "اثر عملی مشخص",
            "evidence_type": "verified_source",
            "link": "https://example.com/story",
        }])
        self.assertIn("انتخاب ویژه", message)
        self.assertIn("اثر عملی مشخص", message)

    def test_format_message_omits_empty_technical_note(self):
        message = digest.format_message([{
            "title": "خبر",
            "source": "منبع",
            "summary": "توضیح روشن خبر",
            "why_it_matters": "اهمیت کاربردی",
            "technical_note": "",
            "developer_value": "مناسب برای توسعه‌دهندگان ابزارهای AI",
            "importance_score": 8,
            "confidence": 90,
            "evidence_type": "verified_source",
            "link": "https://example.com/story",
        }])
        self.assertIn("ماجرا چیه؟", message)
        self.assertIn("چرا مهمه؟", message)
        self.assertNotIn("نکته فنی به زبان ساده", message)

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



    def test_recent_timestamp_requires_a_valid_date_inside_the_window(self):
        now = "2026-12-29T12:00:00+00:00"
        self.assertTrue(extra_sources.is_recent_timestamp(
            "2026-12-29T11:30:00Z", lookback_hours=12, now=now
        ))
        self.assertFalse(extra_sources.is_recent_timestamp(
            "2023-09-12T12:50:04Z", lookback_hours=12, now=now
        ))
        self.assertFalse(extra_sources.is_recent_timestamp(
            "", lookback_hours=12, now=now
        ))
        self.assertFalse(extra_sources.is_recent_timestamp(
            "2026-12-29T13:00:00Z", lookback_hours=12, now=now
        ))

    def test_huggingface_papers_drops_old_pagedattention_and_undated_papers(self):
        recent = datetime.now(timezone.utc).isoformat()
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [
            {"paper": {
                "id": "2309.06180",
                "title": "Efficient Memory Management with PagedAttention",
                "publishedAt": "2023-09-12T12:50:04Z",
                "summary": "Old foundational vLLM paper",
            }},
            {"paper": {
                "id": "recent-paper",
                "title": "A genuinely recent paper",
                "publishedAt": recent,
                "summary": "Recent research abstract",
            }},
            {"paper": {
                "id": "unknown-date",
                "title": "Paper without a publication date",
                "summary": "No reliable date",
            }},
        ]
        with patch.object(extra_sources.requests, "get", return_value=response):
            papers = extra_sources.fetch_huggingface_papers(lookback_hours=12)
        self.assertEqual(len(papers), 1)
        self.assertEqual(papers[0]["title"], "A genuinely recent paper")
        self.assertEqual(papers[0]["item_kind"], "research_paper")

    def test_huggingface_model_trending_is_not_mislabeled_as_new_release(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = [{
            "id": "org/old-but-trending-model",
            "createdAt": "2022-01-01T00:00:00Z",
            "lastModified": "2026-12-29T11:00:00Z",
            "trendingScore": 123,
            "downloads": 1000,
            "likes": 50,
            "pipeline_tag": "text-generation",
        }]
        with patch.object(extra_sources.requests, "get", return_value=response):
            models = extra_sources.fetch_huggingface_trending(limit=1)
        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["item_kind"], "daily_trend")
        self.assertIn("Daily Trending", models[0]["source"])
        self.assertIn("not proof of a new release", models[0]["excerpt"])

    def test_base_rss_feed_drops_stale_and_undated_entries(self):
        import time as time_module
        from types import SimpleNamespace

        now = datetime.now(timezone.utc)
        recent_tuple = time_module.gmtime(now.timestamp())
        stale_tuple = time_module.gmtime(datetime(2023, 9, 12, tzinfo=timezone.utc).timestamp())
        parsed = SimpleNamespace(
            feed={"title": "Test Feed"},
            entries=[
                {"title": "Recent story", "link": "https://example.com/recent",
                 "published_parsed": recent_tuple, "summary": "Fresh"},
                {"title": "Old story", "link": "https://example.com/old",
                 "published_parsed": stale_tuple, "summary": "Old"},
                {"title": "Undated story", "link": "https://example.com/unknown",
                 "summary": "No date"},
            ],
        )
        response = Mock()
        response.raise_for_status.return_value = None
        response.content = b"<rss/>"
        with patch.object(digest.requests, "get", return_value=response), \
             patch.object(digest.feedparser, "parse", return_value=parsed):
            articles = digest.fetch_articles()
        self.assertEqual(len(articles), len(digest.FEEDS))
        self.assertTrue(all(item["title"] == "Recent story" for item in articles))
        self.assertTrue(all(item["item_kind"] == "news" for item in articles))
        self.assertIn("https://www.theverge.com/rss/ai-artificial-intelligence/index.xml", digest.FEEDS)
        self.assertIn("https://arstechnica.com/ai/feed/", digest.FEEDS)
        self.assertIn("https://www.technologyreview.com/topic/artificial-intelligence/feed/", digest.FEEDS)
        self.assertTrue(all(url.startswith("https://") for url in digest.FEEDS))

    def test_telegram_marks_daily_trends_and_displays_publication_date(self):
        message = digest.format_message([
            {
                "title": "Trending model",
                "source": "Hugging Face Models (Daily Trending)",
                "published": "2022-01-01T00:00:00Z",
                "item_kind": "daily_trend",
                "summary": "Summary",
                "why_it_matters": "Why",
                "technical_note": "Technical",
                "developer_value": "Value",
                "category": "Models",
                "importance_score": 8,
                "confidence": 95,
                "evidence_type": "verified_source",
                "link": "https://huggingface.co/org/model",
            },
            {
                "title": "Recent paper",
                "source": "Hugging Face Papers (Recent Research)",
                "published": "2026-12-29T11:00:00Z",
                "item_kind": "research_paper",
                "summary": "Summary",
                "why_it_matters": "Why",
                "technical_note": "Technical",
                "developer_value": "Value",
                "category": "Research",
                "importance_score": 8,
                "confidence": 95,
                "evidence_type": "research_preprint",
                "link": "https://huggingface.co/papers/new",
            },
        ])
        visible_message = message.translate(str.maketrans("", "", "\u200e\u200f\u2066\u2067\u2068\u2069"))
        self.assertIn("Daily Trending فعلی", visible_message)
        self.assertIn("2026-12-29", visible_message)


if __name__ == "__main__":
    unittest.main()
