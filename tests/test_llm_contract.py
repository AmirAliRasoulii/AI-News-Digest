import json
import unittest

from llm_contract import (
    DIGEST_RESPONSE_FORMAT,
    build_chat_payload,
    extract_items,
    validate_items,
)


def valid_item(index=0, **overrides):
    item = {
        "index": index,
        "keep": False,
        "importance_score": 2.0,
        "industry_impact_score": 2.0,
        "technical_depth_score": 1.0,
        "confidence": 80,
        "personal_reason_fa": "",
        "category": "Industry",
        "title_fa": "",
        "entity_context_fa": "",
        "summary_fa": "",
        "why_it_matters_fa": "",
        "technical_note_fa": "",
        "developer_value_fa": "",
        "selection_reason_fa": "",
        "evidence_type": "verified_source",
    }
    item.update(overrides)
    return item


def completion(items, finish_reason="stop", refusal=None):
    return {
        "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        "choices": [{
            "finish_reason": finish_reason,
            "message": {
                "content": json.dumps({"items": items}, ensure_ascii=False),
                "refusal": refusal,
            },
        }],
    }


class LLMContractTests(unittest.TestCase):
    def test_schema_is_strict_and_every_item_property_is_required(self):
        schema = DIGEST_RESPONSE_FORMAT["json_schema"]["schema"]
        self.assertEqual(DIGEST_RESPONSE_FORMAT["type"], "json_schema")
        self.assertEqual(DIGEST_RESPONSE_FORMAT["json_schema"]["name"], "news_digest")
        self.assertIs(DIGEST_RESPONSE_FORMAT["json_schema"]["strict"], True)
        self.assertIs(schema["additionalProperties"], False)
        item_schema = schema["properties"]["items"]["items"]
        self.assertIs(item_schema["additionalProperties"], False)
        self.assertEqual(set(item_schema["required"]), set(item_schema["properties"]))
        self.assertEqual(item_schema["properties"]["entity_context_fa"], {"type": "string"})
        self.assertEqual(item_schema["properties"]["selection_reason_fa"], {"type": "string"})
        self.assertNotIn("exceptional", item_schema["properties"])

    def test_payload_omits_sampling_fields_and_optional_reasoning(self):
        payload = build_chat_payload("model-from-env", "system", "user", 8000, "")
        self.assertEqual(payload["model"], "model-from-env")
        self.assertEqual(payload["max_completion_tokens"], 8000)
        self.assertEqual(payload["service_tier"], "default")
        self.assertNotIn("temperature", payload)
        self.assertNotIn("top_p", payload)
        self.assertNotIn("max_tokens", payload)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["response_format"], DIGEST_RESPONSE_FORMAT)

    def test_reasoning_effort_is_passed_without_reinterpretation(self):
        payload = build_chat_payload("model", "s", "u", 10, "medium")
        self.assertEqual(payload["reasoning_effort"], "medium")

    def test_valid_complete_batch_is_ordered_by_local_index(self):
        result = validate_items([valid_item(1), valid_item(0)], 2)
        self.assertEqual([x["index"] for x in result], [0, 1])

    def test_invalid_indexes_are_rejected(self):
        invalids = [
            [valid_item(0), valid_item(0)],
            [valid_item(0)],
            [valid_item(0), valid_item(2)],
            [valid_item(-1), valid_item(1)],
            [valid_item("0"), valid_item(1)],
            [valid_item(True), valid_item(1)],
        ]
        for items in invalids:
            with self.subTest(items=items), self.assertRaises(ValueError):
                validate_items(items, 2)

    def test_missing_envelope_legacy_array_and_bad_json_are_rejected(self):
        responses = [
            {"choices": [{"finish_reason": "stop", "message": {"content": "[]"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]},
            {"choices": [{"finish_reason": "stop", "message": {"content": "{bad"}}]},
            {"choices": []},
        ]
        for response in responses:
            with self.subTest(response=response), self.assertRaises(ValueError):
                extract_items(response, 1)

    def test_refusal_and_non_stop_finishes_are_rejected(self):
        for reason in ("length", "content_filter", None):
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                extract_items(completion([valid_item(0)], finish_reason=reason), 1)
        with self.assertRaisesRegex(ValueError, "refused"):
            extract_items(completion([valid_item(0)], refusal="not allowed"), 1)

    def test_rejected_items_cannot_carry_generated_explanations(self):
        for field in ("summary_fa", "entity_context_fa"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "rejected items"):
                validate_items([valid_item(0, **{field: "discarded text"})], 1)

    def test_score_7_needs_a_full_brief_and_useful_6x_needs_rationale(self):
        complete_brief = {
            "title_fa": "عنوان",
            "summary_fa": "خلاصه",
            "why_it_matters_fa": "اهمیت",
            "developer_value_fa": "کاربرد",
        }
        valid_seven_score = valid_item(
            0, keep=True, importance_score=7.0, **complete_brief
        )
        valid_six_ninety_nine_score = valid_item(
            0, keep=True, importance_score=6.99,
            selection_reason_fa="برای مقایسه عملی در گردش‌کار ساخت نرم‌افزار مفید است.",
            **complete_brief
        )
        validate_items([valid_seven_score], 1)
        validate_items([valid_six_ninety_nine_score], 1)

        missing_six_reason = valid_item(
            0, keep=True, importance_score=6.99, **complete_brief
        )
        with self.assertRaisesRegex(ValueError, "specific selection rationale"):
            validate_items([missing_six_reason], 1)

        incomplete_six_score = valid_item(
            0, keep=True, importance_score=6.8, title_fa="عنوان",
            selection_reason_fa="برای مقایسه عملی در گردش‌کار ساخت نرم‌افزار مفید است.",
        )
        with self.assertRaisesRegex(ValueError, "require a full brief"):
            validate_items([incomplete_six_score], 1)

        below_threshold = valid_item(
            0, keep=True, importance_score=5.99, **complete_brief
        )
        with self.assertRaisesRegex(ValueError, "below the minimum"):
            validate_items([below_threshold], 1)

        seven_with_exception = valid_item(
            0, keep=True, importance_score=7.0,
            selection_reason_fa="This field applies only to 6.x stories.",
            **complete_brief
        )
        with self.assertRaisesRegex(ValueError, "reserved for scores below 7"):
            validate_items([seven_with_exception], 1)

    def test_non_finite_scores_and_bool_as_number_are_rejected(self):
        for value in (float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_items([valid_item(0, importance_score=value)], 1)


if __name__ == "__main__":
    unittest.main()
