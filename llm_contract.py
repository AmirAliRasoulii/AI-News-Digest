"""Strict structured-output contract for the AI News Digest."""

import json
import math

EVIDENCE_TYPES = (
    "verified_source",
    "research_preprint",
    "community_unverified",
    "product_launch",
)
STRING_FIELDS = (
    "selection_reason_fa", "personal_reason_fa", "category", "title_fa",
    "entity_context_fa", "summary_fa", "why_it_matters_fa", "technical_note_fa",
    "developer_value_fa", "evidence_type",
)
EXPLANATION_FIELDS = (
    "title_fa", "entity_context_fa", "summary_fa", "why_it_matters_fa",
    "technical_note_fa", "developer_value_fa", "personal_reason_fa",
)
NUMBER_FIELDS = (
    "importance_score", "industry_impact_score", "technical_depth_score", "confidence",
)
BOOLEAN_FIELDS = ("keep", "exceptional")
ITEM_PROPERTIES = {
    "index": {"type": "integer"},
    "keep": {"type": "boolean"},
    "exceptional": {"type": "boolean"},
    "selection_reason_fa": {"type": "string"},
    "importance_score": {"type": "number"},
    "industry_impact_score": {"type": "number"},
    "technical_depth_score": {"type": "number"},
    "confidence": {"type": "number"},
    "personal_reason_fa": {"type": "string"},
    "category": {"type": "string"},
    "title_fa": {"type": "string"},
    "entity_context_fa": {"type": "string"},
    "summary_fa": {"type": "string"},
    "why_it_matters_fa": {"type": "string"},
    "technical_note_fa": {"type": "string"},
    "developer_value_fa": {"type": "string"},
    "evidence_type": {"type": "string", "enum": list(EVIDENCE_TYPES)},
}
DIGEST_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "news_digest",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": ITEM_PROPERTIES,
                        "required": list(ITEM_PROPERTIES),
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["items"],
            "additionalProperties": False,
        },
    },
}


def build_chat_payload(model, system_prompt, user_prompt, max_completion_tokens,
                       reasoning_effort=""):
    if not isinstance(model, str) or not model.strip():
        raise ValueError("LLM_MODEL must be configured")
    if isinstance(max_completion_tokens, bool) or not isinstance(max_completion_tokens, int):
        raise ValueError("LLM_MAX_COMPLETION_TOKENS must be a positive integer")
    if max_completion_tokens <= 0:
        raise ValueError("LLM_MAX_COMPLETION_TOKENS must be a positive integer")
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": max_completion_tokens,
        "service_tier": "default",
        "response_format": DIGEST_RESPONSE_FORMAT,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def validate_items(items, expected_count, min_importance_score=7.0,
                   review_floor_score=6.0):
    if not isinstance(items, list):
        raise ValueError("LLM JSON contract: items must be an array")
    if len(items) != expected_count:
        raise ValueError(
            f"LLM JSON contract: expected {expected_count} items, received {len(items)}"
        )
    expected_fields = set(ITEM_PROPERTIES)
    indexed = {}
    for position, item in enumerate(items):
        if not isinstance(item, dict):
            raise ValueError(f"LLM JSON contract: item {position} must be an object")
        if set(item) != expected_fields:
            missing = sorted(expected_fields - set(item))
            extra = sorted(set(item) - expected_fields)
            raise ValueError(
                f"LLM JSON contract: item {position} has invalid fields "
                f"(missing={missing}, extra={extra})"
            )
        index = item["index"]
        if isinstance(index, bool) or not isinstance(index, int):
            raise ValueError(f"LLM JSON contract: item {position} index must be an integer")
        if index < 0 or index >= expected_count:
            raise ValueError(f"LLM JSON contract: item index {index} is out of range")
        if index in indexed:
            raise ValueError(f"LLM JSON contract: duplicate item index {index}")
        indexed[index] = item
        for field in BOOLEAN_FIELDS:
            if type(item[field]) is not bool:
                raise ValueError(f"LLM JSON contract: {field} must be boolean")
        for field in STRING_FIELDS:
            if not isinstance(item[field], str):
                raise ValueError(f"LLM JSON contract: {field} must be a string")
        for field in NUMBER_FIELDS:
            value = item[field]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"LLM JSON contract: {field} must be a number")
            if not math.isfinite(value):
                raise ValueError(f"LLM JSON contract: {field} must be finite")
        for field in ("importance_score", "industry_impact_score", "technical_depth_score"):
            if not 0 <= item[field] <= 10:
                raise ValueError(f"LLM JSON contract: {field} must be between 0 and 10")
        if not 0 <= item["confidence"] <= 100:
            raise ValueError("LLM JSON contract: confidence must be between 0 and 100")
        if item["evidence_type"] not in EVIDENCE_TYPES:
            raise ValueError("LLM JSON contract: evidence_type is not supported")
        score, keep, exceptional = (
            item["importance_score"], item["keep"], item["exceptional"]
        )
        if not keep:
            if exceptional or item["selection_reason_fa"]:
                raise ValueError(
                    "LLM JSON contract: rejected items require exceptional=false "
                    "and an empty selection_reason_fa"
                )
            if any(item[field] for field in EXPLANATION_FIELDS):
                raise ValueError(
                    "LLM JSON contract: rejected items must not contain generated explanations"
                )
        elif score >= min_importance_score:
            if exceptional or item["selection_reason_fa"]:
                raise ValueError(
                    "LLM JSON contract: standard selections cannot be exceptional"
                )
        elif review_floor_score <= score < min_importance_score:
            if not exceptional or not item["selection_reason_fa"].strip():
                raise ValueError(
                    "LLM JSON contract: borderline selections require an explicit exception reason"
                )
        else:
            raise ValueError(
                "LLM JSON contract: items below the exceptional review floor cannot be kept"
            )
    if set(indexed) != set(range(expected_count)):
        raise ValueError("LLM JSON contract: item indexes must be exactly 0..N-1")
    return [indexed[index] for index in range(expected_count)]


def extract_items(response_data, expected_count, min_importance_score=7.0,
                  review_floor_score=6.0):
    if not isinstance(response_data, dict):
        raise ValueError("OpenAI response must be a JSON object")
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError("OpenAI response has no choices")
    choice = choices[0]
    if not isinstance(choice, dict):
        raise ValueError("OpenAI response choice is malformed")
    if choice.get("finish_reason") != "stop":
        raise ValueError(
            f"OpenAI response is incomplete (finish_reason={choice.get('finish_reason')!r})"
        )
    message = choice.get("message")
    if not isinstance(message, dict):
        raise ValueError("OpenAI response has no message")
    if message.get("refusal"):
        raise ValueError("OpenAI refused the digest request")
    content = message.get("content")
    if isinstance(content, str):
        text = content.strip()
    elif isinstance(content, list):
        text = "".join(
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        ).strip()
    else:
        text = ""
    if not text:
        raise ValueError("OpenAI response did not contain JSON text")
    try:
        parsed = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        raise ValueError("OpenAI response contains invalid JSON") from None
    if not isinstance(parsed, dict) or set(parsed) != {"items"}:
        raise ValueError("OpenAI response root must be an object containing only 'items'")
    return validate_items(
        parsed["items"],
        expected_count,
        min_importance_score=min_importance_score,
        review_floor_score=review_floor_score,
    )
