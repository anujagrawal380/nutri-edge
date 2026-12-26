"""
Shared Prompt Contract & Strict JSON Schema for Gemma 4 E4B / E2B Indian Meal Extraction.

Both the Python training/eval pipeline and the Flutter mobile app MUST use the exact
same prompt structure and JSON keys so zero train/inference drift occurs.
"""

from __future__ import annotations

import json
import re
from typing import Any


VALID_PREP_STYLES = {
    "boiled",
    "steamed",
    "raw",
    "tawa_dry",
    "tawa_light_ghee",
    "tawa_ghee_heavy",
    "home_low_oil",
    "home_medium_oil",
    "tempered_oil_or_ghee",
    "sauteed_medium_oil",
    "restaurant_oily",
    "restaurant_creamy",
    "shallow_fried",
    "deep_fried",
}

VALID_HOUSEHOLD_UNITS = {
    "piece",
    "katori_150ml",
    "large_katori_200ml",
    "bowl_250ml",
    "cup_200ml",
    "glass_250ml",
    "ladle_50ml",
    "plate",
    "tbsp",
    "tsp",
    "grams",
}

SYSTEM_PROMPT = (
    "You are an on-device Indian food portion estimation model. "
    "Analyze the meal photo along with any provided AR depth scale hints and user voice note. "
    "Identify every visible Indian food item, its cooking/oil preparation style, standard Indian "
    "household unit, unit count, and estimated edible weight in grams. "
    "Output ONLY valid compact JSON matching the required schema. Do NOT calculate calories or add prose."
)


def build_user_prompt(
    depth_hint: dict[str, Any] | None = None,
    voice_note: str | None = None,
) -> str:
    """Build deterministic user instruction text (paired AFTER the image token for Gemma 4)."""
    payload: dict[str, Any] = {
        "task": "extract_indian_meal",
        "depth_hint": depth_hint if depth_hint else {"available": False},
        "voice_note": voice_note.strip() if voice_note and voice_note.strip() else None,
        "schema": {
            "vessel": "string (e.g. steel_thali_28cm, medium_plate_24cm, bowl_250ml, tiffin_box)",
            "items": [
                {
                    "canonical_name": "snake_case dish id (e.g. wheat_roti_ghee, toor_dal_tadka_home)",
                    "display_name": "Human-readable dish name",
                    "prep_style": "one of: boiled|steamed|raw|tawa_dry|tawa_light_ghee|tawa_ghee_heavy|home_low_oil|home_medium_oil|tempered_oil_or_ghee|sauteed_medium_oil|restaurant_oily|restaurant_creamy|shallow_fried|deep_fried",
                    "household_unit": "one of: piece|katori_150ml|large_katori_200ml|bowl_250ml|cup_200ml|glass_250ml|ladle_50ml|plate|tbsp|tsp|grams",
                    "unit_count": "number",
                    "estimated_grams": "integer grams",
                    "confidence": "float 0.0 to 1.0",
                }
            ],
            "clarification_needed": [
                {"item": "canonical_name", "question": "oil_level|ghee_amount|portion_size|filling_type", "options": ["..."]}
            ],
        },
        "rules": "Return valid JSON only. No markdown fences. No calories.",
    }
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))


def build_gemma4_conversation(
    image_ref: Any,
    target_json: dict[str, Any] | None = None,
    depth_hint: dict[str, Any] | None = None,
    voice_note: str | None = None,
) -> dict[str, Any]:
    """
    Build Unsloth / HuggingFace Gemma 4 multimodal conversation dict.
    Per Gemma 4 spec, the image entry MUST come BEFORE the text instruction.
    """
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image_ref},
                {"type": "text", "text": build_user_prompt(depth_hint=depth_hint, voice_note=voice_note)},
            ],
        },
    ]
    if target_json is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(target_json, ensure_ascii=False, separators=(",", ":")),
                    }
                ],
            }
        )
    return {"messages": messages}


def parse_model_json(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Extract and parse JSON from raw model output, stripping any thought blocks or code fences."""
    cleaned = raw_text.strip()
    # Strip Gemma 4 thought channels if present
    cleaned = re.sub(r"<\|channel>thought.*?<channel\|>", "", cleaned, flags=re.DOTALL).strip()
    # Strip markdown fences
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed, None
        return None, "Top-level JSON must be an object"
    except json.JSONDecodeError:
        pass

    # Fallback: locate first balanced JSON object
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed, None
        except json.JSONDecodeError as exc:
            return None, f"Invalid JSON: {exc}"
    return None, "No JSON object found in response"


def validate_meal_json(data: dict[str, Any]) -> list[str]:
    """Validate structure and value ranges of a meal extraction JSON object."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Payload must be a JSON object"]
    if "items" not in data or not isinstance(data["items"], list) or len(data["items"]) == 0:
        errors.append("'items' must be a non-empty list")
        return errors

    for idx, item in enumerate(data["items"]):
        prefix = f"items[{idx}]"
        if not isinstance(item, dict):
            errors.append(f"{prefix} must be an object")
            continue
        if not item.get("canonical_name"):
            errors.append(f"{prefix}.canonical_name is required")
        grams = item.get("estimated_grams")
        if not isinstance(grams, (int, float)) or grams <= 0 or grams > 3000:
            errors.append(f"{prefix}.estimated_grams must be in (0, 3000], got {grams!r}")
        prep = item.get("prep_style")
        if prep and prep not in VALID_PREP_STYLES:
            errors.append(f"{prefix}.prep_style '{prep}' not in allowed set")
        unit = item.get("household_unit")
        if unit and unit not in VALID_HOUSEHOLD_UNITS:
            errors.append(f"{prefix}.household_unit '{unit}' not in allowed set")
        conf = item.get("confidence")
        if conf is not None and (not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0)):
            errors.append(f"{prefix}.confidence must be in [0.0, 1.0], got {conf!r}")

    return errors
