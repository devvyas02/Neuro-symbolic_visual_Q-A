from __future__ import annotations

import re
from dataclasses import dataclass

from src.any_image.symbolic.question_normalizer import normalize_question
from src.any_image.symbolic.question_utils import normalize_object_phrase

COLOR_WORDS = "black and white|light brown|dark brown|light gray|dark gray|dark blue|light blue|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver|teal|navy|colorful"
MATERIAL_WORDS = "wooden|wood|metal|metallic|plastic|glass|cloth|leather|cement|concrete|aluminum|wire|iron|chrome|stone|brick|paper|ceramic|rubber"
APPEARANCE_WORDS = "clear|open|closed|full|empty|rough|smooth|soft|hard|clean|dirty|wet|dry|bright|dark|dark colored|light|high|low|tall|short|long|wide|narrow|old|young|adult|new|huge|tiny|little|big|large|small|dense|sparse|plaid|striped|sleeveless|long sleeved|short sleeved|baked|cooked|snowy|paved|mowed|smiling|happy|unhappy|sad|ugly|beautiful|shiny|dull|deep|shallow|flat|round|square|rectangular|triangular|octagonal|thick|thin|real|fake|fat|skinny|fluffy|tasty|illuminated|reflective|comfortable|wavy|peeled|unpeeled|crouching|sitting|standing|walking|looking|curved|rocky|still|military|warm|cushioned"
WEATHER_WORDS = "cloudy|overcast|sunny|clear|rainy|snowy"
ACTIVITY_WORDS = "standing|sitting|running|walking|jumping|skating|riding|skiing|surfing|playing|eating|drinking|holding|wearing|looking up|looking down|looking at|looking|staring|posing|sleeping|pulling|throwing|catching|hitting|leaning|slicing|carrying|growing|flying|crouching|waiting|resting|talking|reading|watching"
ATTRIBUTE_WORDS = f"{COLOR_WORDS}|{MATERIAL_WORDS}|{APPEARANCE_WORDS}"
SIZE_WORDS = {"small", "medium", "large", "big", "huge", "tiny", "little"}
SHAPE_WORDS = {"rectangular", "round", "square", "triangular", "octagonal"}
DESCRIPTOR_WORDS = f"(?:{ATTRIBUTE_WORDS})"
RELATION_WORDS = "(?:in front of|left of|right of|on top of|next to|above|below|behind|before|inside|in|near|underneath|under|beneath|beside|around|on)"
SIDE_WORDS = "(?:left|right|top|bottom|center|middle)"
PERSON_WORDS = "(?:person|man|woman|boy|girl)"
ARTICLE = r"(?:(?:the|a|an)\s+)?"


def _rel(value: str) -> str:
    relation = value.strip().lower()
    if relation in {"in front of", "before"}:
        return "below"
    if relation == "behind":
        return "behind"
    if relation in {"inside", "in"}:
        return "inside"
    if relation in {"next to", "beside", "around"}:
        return "near"
    if relation in {"beneath", "underneath"}:
        return "under"
    if relation == "on top of":
        return "on"
    return relation.replace(" ", "_")


def _inverse_relation(value: str) -> str:
    relation = _rel(value)
    return {
        "above": "below",
        "below": "above",
        "left_of": "right_of",
        "right_of": "left_of",
        "near": "near",
        "on": "under",
        "under": "on",
        "behind": "below",
        "inside": "inside",
    }[relation]


def _normalize_relation_subject(value: str) -> str:
    cleaned = re.sub(r"\b(?:standing|sitting|lying|flying)\b", "", value.strip(), flags=re.I)
    cleaned = re.sub(r"^\s*(?:that|this)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bleaning\s+against\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bhanging\b", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bworn\b", "", cleaned, flags=re.I)
    cleaned = re.sub(rf"\s+(?:to\s+the\s+)?(?:{RELATION_WORDS})\s+(?:the\s+)?[a-z0-9 _-]+$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bthat\s+(?:is|are)\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bwatching\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\blook(?:s)?\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bcovered\s+by\b.*$", "", cleaned, flags=re.I)
    return normalize_object_phrase(cleaned)


def _normalize_relation_anchor(value: str) -> str:
    cleaned = re.sub(
        rf"\s+(?:{RELATION_WORDS})\s+(?:the\s+)?[a-z0-9 _-]+$",
        "",
        value.strip(),
        flags=re.I,
    )
    cleaned = re.sub(r"\bthat\s+(?:is|are)\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"^\s*(?:that|this)\s+", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bwatching\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\blook(?:s)?\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bcalled\b", "", cleaned, flags=re.I)
    return normalize_object_phrase(cleaned) or "unknown_anchor"


def _normalize_interaction_subject(value: str) -> str:
    return _normalize_relation_subject(value)


def _normalize_interaction_object(value: str) -> str:
    cleaned = re.sub(r"\bthat\s+(?:is|are)\b.*$", "", value.strip(), flags=re.I)
    cleaned = re.sub(r"\bthat\b.*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bmade(?:\s+of)?\s+[a-z0-9 _-]+\s*$", "", cleaned, flags=re.I)
    cleaned = re.sub(r"\bon the (left|right|top|bottom|center|middle)(?: side)?(?: of the (?:photo|picture|image|scene))?\s*$", "", cleaned, flags=re.I)
    cleaned = re.sub(
        r"\s+the\s+[a-z0-9 _-]+\s+is\s+(?:on|under|above|below|near|left of|right of)\b.*$",
        "",
        cleaned,
        flags=re.I,
    )
    return normalize_object_phrase(cleaned)


def _side(value: str) -> str:
    token = value.strip().lower()
    if token == "middle":
        token = "center"
    return f"image_{token}"


def _attribute_predicate(label: str, attribute: str) -> str:
    normalized_label = normalize_object_phrase(label)
    normalized_attribute = _normalize_attribute_phrase(attribute)
    if normalized_attribute in SIZE_WORDS:
        return f"label_has_size({normalized_label}, {normalized_attribute})"
    if normalized_attribute in SHAPE_WORDS:
        return f"label_has_shape({normalized_label}, {normalized_attribute})"
    if re.fullmatch(COLOR_WORDS, attribute.strip(), flags=re.I):
        return f"label_has_color({normalized_label}, {normalized_attribute})"
    if re.fullmatch(MATERIAL_WORDS, attribute.strip(), flags=re.I):
        return f"label_has_material({normalized_label}, {normalized_attribute})"
    return f"label_has_attribute({normalized_label}, {normalized_attribute})"


def _colored_either_predicate(color: str, label_a: str, label_b: str) -> str:
    normalized_color = normalize_object_phrase(color)
    return (
        f"(exists_colored_label({normalized_color}, {normalize_object_phrase(label_a)}); "
        f"exists_colored_label({normalized_color}, {normalize_object_phrase(label_b)}))"
    )


def _category_attribute_query(category: str, attribute: str) -> str:
    normalized_category = normalize_object_phrase(_normalize_category_phrase(category))
    normalized_attribute = _normalize_attribute_phrase(attribute)
    if normalized_attribute in SIZE_WORDS:
        return f"query_specific_label_for_category_with_size({normalized_category}, {normalized_attribute}, Label)"
    if normalized_attribute in SHAPE_WORDS:
        return f"query_specific_label_for_category_with_shape({normalized_category}, {normalized_attribute}, Label)"
    if re.fullmatch(COLOR_WORDS, attribute.strip(), flags=re.I):
        return f"query_specific_label_for_category_with_color({normalized_category}, {normalized_attribute}, Label)"
    if re.fullmatch(MATERIAL_WORDS, attribute.strip(), flags=re.I):
        return f"query_specific_label_for_category_with_material({normalized_category}, {normalized_attribute}, Label)"
    return f"query_specific_label_for_category_with_attribute({normalized_category}, {normalized_attribute}, Label)"


def _normalize_category_phrase(value: str) -> str:
    cleaned = value.strip().lower()
    cleaned = re.sub(r"\b(?:item|piece|kind|type|name)\s+of\s+", "", cleaned)
    cleaned = re.sub(r"\b(?:item|piece|kind|type|name)\s*$", "", cleaned)
    return cleaned.strip()


def _normalize_attribute_phrase(value: str) -> str:
    cleaned = re.sub(r"[^a-z0-9 _-]", "", value.strip().lower())
    cleaned = re.sub(r"\bgrey\b", "gray", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    aliases = {
        "light brown": "brown",
        "dark brown": "brown",
        "light gray": "gray",
        "dark gray": "gray",
        "light blue": "blue",
        "dark blue": "blue",
        "silver": "gray",
        "gold": "yellow",
    }
    cleaned = aliases.get(cleaned, cleaned)
    return cleaned.replace(" ", "_")


def _choose_attribute_query(label: str, attr_a: str, attr_b: str) -> str:
    normalized_label = normalize_object_phrase(label)
    normalized_a = _normalize_attribute_phrase(attr_a)
    normalized_b = _normalize_attribute_phrase(attr_b)
    if normalized_a in SIZE_WORDS and normalized_b in SIZE_WORDS:
        return f"choose_size_for_label({normalized_label}, {normalized_a}, {normalized_b}, Choice)"
    if normalized_a in SHAPE_WORDS and normalized_b in SHAPE_WORDS:
        return f"choose_shape_for_label({normalized_label}, {normalized_a}, {normalized_b}, Choice)"
    if re.fullmatch(COLOR_WORDS, attr_a.strip(), flags=re.I) and re.fullmatch(COLOR_WORDS, attr_b.strip(), flags=re.I):
        return f"choose_color_for_label({normalized_label}, {normalized_a}, {normalized_b}, C)"
    if re.fullmatch(MATERIAL_WORDS, attr_a.strip(), flags=re.I) and re.fullmatch(MATERIAL_WORDS, attr_b.strip(), flags=re.I):
        return f"choose_material_for_label({normalized_label}, {normalized_a}, {normalized_b}, Choice)"
    return f"choose_attribute_for_label({normalized_label}, {normalized_a}, {normalized_b}, Choice)"


def _query_attribute_for_label(label: str, attribute_hint: str | None = None) -> str:
    normalized_label = normalize_object_phrase(label)
    if attribute_hint and attribute_hint.strip().lower() in {"big", "large", "small", "tall", "short"}:
        return f"query_size_for_label({normalized_label}, S)"
    return f"query_attribute_for_label({normalized_label}, A)"


def _action_relation(value: str) -> str:
    action = value.strip().lower()
    if action in {"standing at", "standing against", "sitting near", "standing near", "resting near"}:
        return "near"
    if action in {"hanging from", "hang from", "parked alongside", "waiting for", "staring at"}:
        return "near"
    if action in {"sitting on", "standing on", "resting on", "hanging on", "sitting atop", "standing atop", "resting atop", "sit on", "sits on", "walking on", "skating on"}:
        return "on"
    if action == "hanging above":
        return "above"
    return "near"


def _relation_or_action(value: str) -> str:
    phrase = value.strip().lower()
    action_phrases = {
        "sitting on",
        "standing on",
        "resting on",
        "hanging on",
        "hanging above",
        "hanging from",
        "hang from",
        "standing at",
        "standing against",
        "sitting near",
        "standing near",
        "resting near",
        "sit on",
        "sits on",
        "walking on",
        "skating on",
        "parked alongside",
        "waiting for",
        "staring at",
    }
    if phrase in action_phrases:
        return _action_relation(phrase)
    return _rel(phrase)


@dataclass(frozen=True)
class ParsedQuery:
    query: str
    answer_kind: str

QUESTION_PATTERNS: list[tuple[re.Pattern[str], callable]] = [
    (
        re.compile(r"^\s*what (?!is\b)([a-z0-9 _-]+)\s+is\s+(?:running|walking|standing|sitting|flying|going)\s+(?:across|through|on|in|inside|over|under)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category({normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, near, {normalize_object_phrase(m.group(2))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*who is\s+(?:running|walking|standing|sitting|flying|going)\s+(?:across|through|on|in|inside|over|under)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category(person, near, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what ([a-z0-9 _-]+)\s+is (?:it|this)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_label_for_category({normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what is (?:the\s+)?((?:(?!\b(?:{RELATION_WORDS}|that)\b)[a-z0-9 _-])+?)\s+called\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_label_for_category({normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|walking on|skating on)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_labels({_action_relation(m.group(1))}, {normalize_object_phrase(m.group(2))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(r"^\s*(?:which|what) (?:place|room|kind of place) (?:is|is pictured|is shown|is this|is it)(?:\s+pictured|\s+shown)?(?:,\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?))?\??\s*$", re.I),
        lambda m: ParsedQuery(
            (
                f"choose_visible_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, Choice)"
                if m.group(1) and m.group(2)
                else "query_place(Place)"
            ),
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*is (?:this|the) (?:photo|picture|image|scene|photograph) showing\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"place_is({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*(?:is this|what is this),?\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_visible_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*(?:are these|what are these),?\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_visible_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+is this,\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_visible_label({normalize_object_phrase(m.group(2))}, {normalize_object_phrase(m.group(3))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+is (?:it|this)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_label_for_category({normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what is (?:the\s+)?({DESCRIPTOR_WORDS})\s+(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)(?:\s+called)?\??\s*$", re.I),
        lambda m: ParsedQuery(_category_attribute_query(m.group(2), m.group(1)), "symbol"),
    ),
    (
        re.compile(rf"^\s*what is (?:the\s+)?(?:name of the\s+)?({DESCRIPTOR_WORDS})\s+(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(_category_attribute_query(m.group(2), m.group(1)), "symbol"),
    ),
    (
        re.compile(rf"^\s*(?:what|which) (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+(?:is|isn't|is not|are not|is made of|made of)\s+({DESCRIPTOR_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(rf"^\s*(?:is|was)\s+(?:it|the weather)\s+({WEATHER_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(f"weather_has_attribute({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(rf"^\s*(?:is|was)\s+the weather\s+({WEATHER_WORDS})\s+or\s+({WEATHER_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_weather({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what(?:'s| is)\s+the\s+([a-z0-9 _-]+?)\s+doing\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_activity_for_label({normalize_object_phrase(m.group(1))}, A)", "symbol"),
    ),
    (
        re.compile(r"^\s*what do you think is\s+(?:that|the)\s+([a-z0-9 _-]+?)\s+doing\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_activity_for_label({normalize_object_phrase(m.group(1))}, A)", "symbol"),
    ),
    (
        re.compile(r"^\s*what is\s+(?:he|she)\s+doing\??\s*$", re.I),
        lambda m: ParsedQuery("query_activity_for_label(person, A)", "symbol"),
    ),
    (
        re.compile(rf"^\s*what is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+doing,\s+({ACTIVITY_WORDS})\s+or\s+({ACTIVITY_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_activity_for_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, {normalize_object_phrase(m.group(3))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*who is\s+({ACTIVITY_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_label_with_activity({normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(rf"^\s*who(?:\s+in\s+this\s+(?:photo|picture|image|scene|photograph))?\s+is\s+({ACTIVITY_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_label_with_activity({normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(rf"^\s*(?:what|which) material (?:is|are|makes up)\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+made of)?\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_material_for_label({normalize_object_phrase(m.group(1))}, M)", "symbol"),
    ),
    (
        re.compile(rf"^\s*what is the material of\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_material_for_label({normalize_object_phrase(m.group(1))}, M)", "symbol"),
    ),
    (
        re.compile(rf"^\s*(?:which material makes up|what makes up)\s+(?:the\s+)?([a-z0-9 _-]+?),\s+({MATERIAL_WORDS})\s+or\s+({MATERIAL_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_material_for_label({normalize_object_phrase(m.group(1))}, {_normalize_attribute_phrase(m.group(2))}, {_normalize_attribute_phrase(m.group(3))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what (?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+made of,\s+({MATERIAL_WORDS})\s+or\s+({MATERIAL_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_material_for_label({normalize_object_phrase(m.group(1))}, {_normalize_attribute_phrase(m.group(2))}, {_normalize_attribute_phrase(m.group(3))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what (?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+made of\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_material_for_label({normalize_object_phrase(m.group(1))}, M)", "symbol"),
    ),
    (
        re.compile(rf"^\s*(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+made of\s+({MATERIAL_WORDS})\s+or\s+({MATERIAL_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"choose_material_for_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))}, {normalize_object_phrase(m.group(3))}, Choice)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*(?:was|is)\s+({MATERIAL_WORDS})\s+used to make\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"label_has_material({normalize_object_phrase(m.group(2))}, {normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(rf"^\s*(?:is|are|do|does)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:look|looks|appear to be|appears to be|seem to be|seems to be)?\s*({DESCRIPTOR_WORDS})\s+or\s+(?:maybe\s+|is it\s+)?({DESCRIPTOR_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(_choose_attribute_query(m.group(1), m.group(2), m.group(3)), "symbol"),
    ),
    (
        re.compile(rf"^\s*how\s+({APPEARANCE_WORDS})\s+(?:is|are|do you think is)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(_query_attribute_for_label(m.group(2), m.group(1)), "symbol"),
    ),
    (
        re.compile(rf"^\s*how\s+(?:does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+look(?: like)?,\s*({DESCRIPTOR_WORDS})\s+or\s+(?:maybe\s+)?({DESCRIPTOR_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(_choose_attribute_query(m.group(1), m.group(2), m.group(3)), "symbol"),
    ),
    (
        re.compile(rf"^\s*(?!.*\b(?:{RELATION_WORDS})\b)(?:of what color|what color|which color)\s+(?:is|are|do you think)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(rf"^\s*what (?:tone|gender|height|length|width|shape)\s+(?:does|do|is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:have|is|are)?\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_attribute_for_label({normalize_object_phrase(m.group(1))}, A)", "symbol"),
    ),
    (
        re.compile(r"^\s*(?:is|does)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:have\s+)?(?:the\s+)?same color as(?: that of| the color of)?\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"compare_label_color({normalize_object_phrase(m.group(1))}, same, {normalize_object_phrase(m.group(2))})", "boolean"),
    ),
    (
        re.compile(r"^\s*(?:is|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:have\s+)?(?:a\s+)?different colors?(?: than| from)(?: the color of)?\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"compare_label_color({normalize_object_phrase(m.group(1))}, different, {normalize_object_phrase(m.group(2))})", "boolean"),
    ),
    (
        re.compile(r"^\s*(?:are|is)\s+(?:both\s+)?(?:the\s+)?([a-z0-9 _-]+?)\s+and\s+(?:the\s+)?([a-z0-9 _-]+?)\s+made of\s+the same material\??\s*$", re.I),
        lambda m: ParsedQuery(f"compare_material({normalize_object_phrase(m.group(1))}, same, {normalize_object_phrase(m.group(2))})", "boolean"),
    ),
    (
        re.compile(r"^\s*(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:made of\s+)?the same material as\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"compare_material({normalize_object_phrase(m.group(1))}, same, {normalize_object_phrase(m.group(2))})", "boolean"),
    ),
    (
        re.compile(rf"^\s*(?:do|does|is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:look|looks|appear to be|appears to be|seem to be|seems to be|have|has)?\s*({DESCRIPTOR_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(_attribute_predicate(m.group(1), m.group(4)), "boolean"),
    ),
    (
        re.compile(rf"^\s*(?:do|does|is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:look|looks|appear to be|appears to be|seem to be|seems to be|have|has)?\s*({DESCRIPTOR_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(_attribute_predicate(m.group(1), m.group(2)), "boolean"),
    ),
    (
        re.compile(r"^\s*(?:who|what)\s+(?:wears|is wearing)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_subject_for_related_object(wearing, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what(?:'s| is| does| do).*\b(?:wearing|wear)\??\s*$", re.I),
        lambda m: ParsedQuery("query_related_object_label(wearing, person, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what (?:is|are|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:wearing|wear)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_related_object_label(wearing, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what(?:'s| is| does| do).*\b(?:holding|hold)\??\s*$", re.I),
        lambda m: ParsedQuery("query_related_object_label(holding, person, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what (?:is|are|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:holding|hold)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_related_object_label(holding, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what (?:does|do|is)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:eat|eating|hit|hitting|slice|slicing|ride on|riding|lean against|leaning against|carry|carrying|pull|pulling)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_anchor_for_related_subject(near, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*to what is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+.*mounted\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_anchor_for_related_subject(near, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(rf"^\s*what (?:is|are|sits|sitting|located|is located)\s+({RELATION_WORDS})\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"related_labels({_rel(m.group(1))}, {normalize_object_phrase(m.group(2))}, Labels)", "list"),
    ),
    (
        re.compile(r"^\s*what is\s+(?:filled with|full of)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_anchor_for_related_subject(inside, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what(?:'s| is)?\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:jumping off of|about to hit|mounted to|full of)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_anchor_for_related_subject(near, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what is (?:located\s+)?(?:on|above)\s+(?:top of\s+)?(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"related_labels(on, {normalize_object_phrase(m.group(1))}, Labels)", "list"),
    ),
    (
        re.compile(r"^\s*what (?:does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:sit on|sits on|stand on|stands on|rest on|rests on)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_anchor_for_related_subject(on, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*how is (?:the )?(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)\s+that is\s+({DESCRIPTOR_WORDS})\s+called\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*what is the name of (?:the )?(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)\s+that is\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:what|which) (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+(?:that )?is\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:how does|how do)\s+(?:that|the)\s+([a-z0-9 _-]+?)\s+look(?: like)?,\s*({DESCRIPTOR_WORDS})\s+or\s+(?:maybe\s+)?({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_choose_attribute_query(m.group(1), m.group(2), m.group(3)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:which|what) color (?:is|are)\s+the\s+([a-z0-9 _-]+?)(?:\s+made of\s+[a-z0-9 _-]+?)?,\s*({COLOR_WORDS})\s+or\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_color_for_label({normalize_object_phrase(m.group(1))}, "
            f"{_normalize_relation_anchor(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:what|which) (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+is\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*what ([a-z0-9 _-]+)\s+is\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*which ([a-z0-9 _-]+)\s+is\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_category_attribute_query(m.group(1), m.group(2)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*what color is the ([a-z0-9 _-]+?),\s*({COLOR_WORDS})\s+or\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_color_for_label({normalize_object_phrase(m.group(1))}, "
            f"{_normalize_relation_anchor(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+({DESCRIPTOR_WORDS})\s+or\s+(?:is it\s+)?({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_choose_attribute_query(m.group(1), m.group(2), m.group(3)), "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:which side is|which side of the (?:photo|picture|image|scene) is|on which side of the (?:photo|picture|image|scene) is|where in the (?:photo|picture|image|scene) is|in which part is|which part of the (?:photo|picture|image|scene) is)\s+the\s+([a-z0-9 _-]+?)(?:\s+in|\s+on)?,?\s+(?:the\s+)?(left|right|top|bottom)\s+or\s+(?:the\s+)?(left|right|top|bottom)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            (
                f"query_vertical_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
                if {m.group(2).lower(), m.group(3).lower()} <= {"top", "bottom"}
                else f"query_horizontal_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
            ),
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*where is\s+the\s+([a-z0-9 _-]+?),?\s+(?:in|on)\s+the\s+(left|right|top|bottom)\s+or\s+(?:in|on)\s+the\s+(left|right|top|bottom)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            (
                f"query_vertical_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
                if {m.group(2).lower(), m.group(3).lower()} <= {"top", "bottom"}
                else f"query_horizontal_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
            ),
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:are|is)\s+the\s+([a-z0-9 _-]+?)\s+(?:in|on)\s+the\s+(bottom|top|left|right)(?: part)?\s+or\s+(?:in|on)\s+the\s+(bottom|top|left|right)(?: of the (?:photo|picture|image|scene))?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            (
                f"query_vertical_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
                if {m.group(2).lower(), m.group(3).lower()} <= {"top", "bottom"}
                else f"query_horizontal_side_for_label({normalize_object_phrase(m.group(1))}, Side)"
            ),
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:is|are)\s+{ARTICLE}([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+or\s+(?:to\s+the\s+)?({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_relation_for_labels({_normalize_relation_subject(m.group(1))}, {_rel(m.group(2))}, {_rel(m.group(3))}, {_normalize_relation_anchor(m.group(4))}, R)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*(?:what is )?(?:the )?total number of ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"count_label({normalize_object_phrase(m.group(1))}, N)", "count"),
    ),
    (
        re.compile(r"^\s*(?:what is )?(?:the )?number of ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"count_label({normalize_object_phrase(m.group(1))}, N)", "count"),
    ),
    (
        re.compile(r"^\s*how many ([a-z0-9 _-]+)\s+are there\??\s*$", re.I),
        lambda m: ParsedQuery(f"count_label({normalize_object_phrase(m.group(1))}, N)", "count"),
    ),
    (
        re.compile(r"^\s*how many ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"count_label({normalize_object_phrase(m.group(1))}, N)", "count"),
    ),
    (
        re.compile(
            rf"^\s*how many ([a-z0-9 _-]+)\s+are\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"count_related_label("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}, "
            f"N"
            f")",
            "count",
        ),
    ),
    (
        re.compile(r"^\s*are there more ([a-z0-9 _-]+)\s+than\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"count_compare({normalize_object_phrase(m.group(1))}, >, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there fewer ([a-z0-9 _-]+)\s+than\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"count_compare({normalize_object_phrase(m.group(1))}, <, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            r"^\s*are there (?:the )?same number of ([a-z0-9 _-]+)\s+as\s+([a-z0-9 _-]+)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"count_compare({normalize_object_phrase(m.group(1))}, =:=, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*do you see (?:a|an|any)\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*do you see (?!both\b|either\b)([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*do you see both ([a-z0-9 _-]+)\s+and\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_both_labels({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there both (?:a|an)?\s*([a-z0-9 _-]+?)\s+and\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_both_labels({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*do you see either (?:any )?([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*do you see (?:a|an)?\s*([a-z0-9 _-]+)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there either (?:any )?([a-z0-9 _-]+?)\s+or\s+(?:any )?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there either (?:a|an|any)\s+([a-z0-9 _-]+?)\s+or\s+(?:a|an|any)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there either ([a-z0-9 _-]+?)\s+or\s+(?:a|an|any)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)(?:\s+in\s+(?:the|this)\s+(?:photo|picture|image|scene|photograph))?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there either (?:any )?([a-z0-9 _-]+?)\s+or\s+(?:any )?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:are there any|is there any|do you see any)\s+({COLOR_WORDS})\s+([a-z0-9 _-]+?)\s+or\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_colored_either_predicate(m.group(1), m.group(2), m.group(3)), "boolean"),
    ),
    (
        re.compile(r"^\s*are there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there any ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*is any ([a-z0-9 _-]+?)\s+observable\s*\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(
            rf"^\s*is there (?:a|an)\s+([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"exists_related_label("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*are there any ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"exists_related_label("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*are there any ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"exists_related_label_on_side("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}, "
            f"{_side(m.group(4))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(rf"^\s*are there any ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there any ([a-z0-9 _-]+?)\s+on the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*are there any ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*are there ([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(rf"^\s*is there (?:a|an)\s+([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+?)\s+on the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(
            rf"^\s*is there (?:a|an)\s+({ATTRIBUTE_WORDS})\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            (
                f"label_has_size({normalize_object_phrase(m.group(2))}, {normalize_object_phrase(m.group(1))})"
                if m.group(1).strip().lower() in SIZE_WORDS
                else f"exists_colored_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})"
            ),
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"exists_label({normalize_object_phrase(m.group(1))})", "boolean"),
    ),
    (
        re.compile(r"^\s*which color is the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(r"^\s*(?:what|which) shape is the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_shape_for_label({normalize_object_phrase(m.group(1))}, S)", "symbol"),
    ),
    (
        re.compile(r"^\s*the ([a-z0-9 _-]+?) has (?:what|which) shape\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_shape_for_label({normalize_object_phrase(m.group(1))}, S)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*which color is the ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what is the color of the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(r"^\s*color of the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(r"^\s*who is wearing (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_subject_for_related_object(wearing, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*who is holding (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_subject_for_related_object(holding, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what is the\s+({PERSON_WORDS})\s+wearing\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_related_object_label(wearing, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what is the\s+({PERSON_WORDS})\s+holding\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_related_object_label(holding, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*is the\s+({PERSON_WORDS})\s+wearing (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(wearing, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is the\s+([a-z0-9 _-]+?)\s+wearing (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(wearing, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*does the\s+([a-z0-9 _-]+?)\s+wear (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(wearing, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(rf"^\s*is the\s+({PERSON_WORDS})\s+holding (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(holding, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is the\s+([a-z0-9 _-]+?)\s+holding (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(holding, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*does the\s+([a-z0-9 _-]+?)\s+hold (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_to_object(holding, {_normalize_interaction_subject(m.group(1))}, {_normalize_interaction_object(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*what color are the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(r"^\s*which color are the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*what color is the (?:object|thing)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_related("
            f"{_rel(m.group(1))}, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"C"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what size is the (?:object|thing)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_size_for_related("
            f"{_rel(m.group(1))}, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"S"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what color is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_related_label("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}, "
            f"C"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what size is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_size_for_related_label("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"S"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:is\s+)?the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\s+has (?:what|which) shape\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_shape_for_related_label("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"S"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what color is the ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_color_for_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*what size is the ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_size_for_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))}, S)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what color is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_related_label_on_side("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"{_side(m.group(4))}, "
            f"C"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what size is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_size_for_related_label_on_side("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"{_side(m.group(4))}, "
            f"S"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*what color is the ([a-z0-9 _-]+?)\s+on the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(
            r"^\s*what size is the ([a-z0-9 _-]+?)\s+on the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_size_for_label({normalize_object_phrase(m.group(1))}, S)", "symbol"),
    ),
    (
        re.compile(r"^\s*what color is the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_color_for_label({normalize_object_phrase(m.group(1))}, C)", "symbol"),
    ),
    (
        re.compile(r"^\s*what size is the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_size_for_label({normalize_object_phrase(m.group(1))}, S)", "symbol"),
    ),
    (
        re.compile(r"^\s*how (?:big|large) is the ([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_size_for_label({normalize_object_phrase(m.group(1))}, S)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+on the\s+({SIDE_WORDS})(?: side)?(?: of the (?:photo|picture|image|scene))?\s*\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?) on the (right|left)(?: side| part)?\s+or\s+(?:on the\s+)?(right|left)(?: side| part)?(?: of the (?:photo|picture|image|scene))?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_horizontal_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+both\s+({DESCRIPTOR_WORDS})\s+and\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"{_attribute_predicate(m.group(1), m.group(2))}, {_attribute_predicate(m.group(1), m.group(3))}",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+({DESCRIPTOR_WORDS})\s+and\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"{_attribute_predicate(m.group(1), m.group(2))}, {_attribute_predicate(m.group(1), m.group(3))}",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\s+({COLOR_WORDS})\s+or\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_color_for_related_label({normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"{normalize_object_phrase(m.group(4))}, "
            f"{normalize_object_phrase(m.group(5))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+({COLOR_WORDS})\s+or\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_color_for_label({normalize_object_phrase(m.group(1))}, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(rf"^\s*is the ([a-z0-9 _-]+?)\s+({ATTRIBUTE_WORDS})\??\s*$", re.I),
        lambda m: ParsedQuery(
            (
                f"label_has_size({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})"
                if m.group(2).strip().lower() in SIZE_WORDS
                else f"label_has_color({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})"
            ),
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:is|are)\s+{ARTICLE}([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related("
            f"{_normalize_relation_subject(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*what is\s+(above|below|near|on|under)\s+the\s+([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related_labels_on_side({_rel(m.group(1))}, "
            f"{normalize_object_phrase(m.group(2))}, {_side(m.group(3))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(rf"^\s*what is\s+(above|below|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_labels({_rel(m.group(1))}, {normalize_object_phrase(m.group(2))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(
            r"^\s*what is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|walking on|skating on)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related_labels({_action_relation(m.group(1))}, {normalize_object_phrase(m.group(2))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(
            r"^\s*what is ([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|walking on|skating on|sit on|sits on)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_action_relation(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*who is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|walking on|skating on)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category(person, {_action_relation(m.group(1))}, {normalize_object_phrase(m.group(2))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*what (?!is\b)([a-z0-9 _-]+)\s+is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|walking on|skating on)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_action_relation(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*what (?:kind|type|name) of (?:the )?(?:piece of )?([a-z0-9 _-]+)\s+is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|left of|right of|above|below|near|on|under|in front of)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_inverse_relation(_relation_or_action(m.group(3)))}, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what is the (?:name of the |item of |piece of )?([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what is the ([a-z0-9 _-]+?)\s+that is\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*(?:the\s+)?([a-z0-9 _-]+?)\s+(?:is\s+)?(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\s+what\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_action_relation(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            r"^\s*where is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_action_relation(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what is in front of the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related_labels(below, {normalize_object_phrase(m.group(1))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(rf"^\s*what is the ([a-z0-9 _-]+?)\s+(on|under|above|below|near)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_labels({_inverse_relation(m.group(2))}, {normalize_object_phrase(m.group(1))}, Labels)",
            "list",
        ),
    ),
    (
        re.compile(
            rf"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is the\s+([a-z0-9 _-]+?)\s+in front of\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(m.group(1))}, "
            f"above, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"query_specific_label_for_category({normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*which (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what ([a-z0-9 _-]+)\s+is\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what items of ([a-z0-9 _-]+)\s+are\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what ([a-z0-9 _-]+)\s+are\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_related_label_for_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_specific_label_for_category_on_side("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_side(m.group(2))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*on which side of the (?:photo|picture|image|scene)\s+is the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:which side|on which side)\s+are\s+the\s+([a-z0-9 _-]+?)\s+on\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*on which side is the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*which side of the (?:photo|picture|image|scene)\s+is the\s+([a-z0-9 _-]+?)\s+on\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(rf"^\s*which side is the\s+([a-z0-9 _-]+?)\s+on\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(rf"^\s*where is the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            r"^\s*is the color of the ([a-z0-9 _-]+?)\s+the same as the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"compare_label_color({normalize_object_phrase(m.group(1))}, same, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            r"^\s*is the color of the ([a-z0-9 _-]+?)\s+different than the color of the\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"compare_label_color({normalize_object_phrase(m.group(1))}, different, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the color of the ([a-z0-9 _-]+?)\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"label_has_color({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(rf"^\s*what is\s+({RELATION_WORDS})\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"related_labels({_rel(m.group(1))}, {normalize_object_phrase(m.group(2))}, Labels)",
            "list",
        ),
    ),
]

PRIORITY_PATTERNS: list[tuple[re.Pattern[str], callable]] = [
    (
        re.compile(
            rf"^\s*does (?:the\s+)?([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+(?:the\s+)?([a-z0-9 _-]+?)\s+have\s+({COLOR_WORDS})\s+color\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_related_label({_normalize_relation_subject(m.group(1))}, {_rel(m.group(2))}, {_normalize_relation_anchor(m.group(3))}, C), C = {_normalize_attribute_phrase(m.group(4))}",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*(?:which|what) (?:type of )?material was used to make\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+that\s+looks\s+[a-z0-9 _-]+)?\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_material_for_label({normalize_object_phrase(m.group(1))}, M)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*what color is (?:the\s+)?([a-z0-9 _-]+?)\s+that (?:the\s+)?([a-z0-9 _-]+?)\s+is\s+(?:to\s+the\s+)?({RELATION_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_related_label({_normalize_relation_subject(m.group(1))}, {_inverse_relation(m.group(3))}, {_normalize_relation_anchor(m.group(2))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(r"^\s*which tone is (?:the\s+)?([a-z0-9 _-]+?),\s*(light|dark)\s+or\s+(light|dark)\??\s*$", re.I),
        lambda m: ParsedQuery(_choose_attribute_query(m.group(1), m.group(2), m.group(3)), "symbol"),
    ),
    (
        re.compile(r"^\s*what (?:is|are|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:wearing|wear)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_related_object_label(wearing, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what (?:is|are|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:holding|hold)\??\s*$", re.I),
        lambda m: ParsedQuery(f"query_related_object_label(holding, {normalize_object_phrase(m.group(1))}, Label)", "symbol"),
    ),
    (
        re.compile(r"^\s*what is (?:located\s+)?(?:on|above)\s+(?:top of\s+)?(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(f"related_labels(on, {normalize_object_phrase(m.group(1))}, Labels)", "list"),
    ),
    (
        re.compile(
            rf"^\s*(?:is|are)\s+{ARTICLE}([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+or\s+(?:to\s+the\s+)?({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_relation_for_labels({_normalize_relation_subject(m.group(1))}, {_rel(m.group(2))}, {_rel(m.group(3))}, {_normalize_relation_anchor(m.group(4))}, R)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:in which part(?: of the (?:photo|picture|image|scene|photograph))?|which part)\s+(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+in)?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:on which side|which side(?: of the (?:photo|picture|image|scene|photograph))?)\s+(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+on\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(
            rf"^\s*(?:what|who) (?:is|are)\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+({RELATION_WORDS})\s+of\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_rel(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:what|who) (?:is|are)\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+({RELATION_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_rel(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+(?:is|are)?\s*({RELATION_WORDS})\s+what\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject({_rel(m.group(2))}, {normalize_object_phrase(m.group(1))}, Label)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what (?!kind\b|type\b|name\b|item\b|piece\b)([a-z0-9 _-]+)\s+is\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+({RELATION_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_anchor_for_related_subject_with_category("
            f"{normalize_object_phrase(_normalize_category_phrase(m.group(1)))}, "
            f"{_rel(m.group(3))}, "
            f"{normalize_object_phrase(m.group(2))}, "
            f"Label"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:does|do|is|are)\s+(?:this\s+)?(?:the\s+)?([a-z0-9 _-]+?)\s+(?:look|looks|appear to be|appears to be|seem to be|seems to be|have|has)?\s+({DESCRIPTOR_WORDS})\s+and\s+({DESCRIPTOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"{_attribute_predicate(m.group(1), m.group(2))}, {_attribute_predicate(m.group(1), m.group(3))}",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\s+({COLOR_WORDS})\s+or\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"choose_color_for_related_label({normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"{normalize_object_phrase(m.group(4))}, "
            f"{normalize_object_phrase(m.group(5))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:is\s+)?the ([a-z0-9 _-]+)\s+({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\s+has (?:what|which) shape\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_shape_for_related_label("
            f"{normalize_object_phrase(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{normalize_object_phrase(m.group(3))}, "
            f"S"
            f")",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?!.*\bor\s+on\b)(?!.*\b(?:wearing|holding|carrying|covered by)\b)(?:is|are)\s+{ARTICLE}([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+{ARTICLE}([a-z0-9 _-]+?)\s+on the\s+({SIDE_WORDS})(?: side)?(?: of the (?:photo|picture|image|scene))?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related("
            f"{_normalize_relation_subject(m.group(1))}, "
            f"{_rel(m.group(2))}, "
            f"{_normalize_relation_anchor(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+(?:{RELATION_WORDS})\s+the\s+[a-z0-9 _-]+?\s+(wearing|holding|carrying|covered by)\s+(?:an|the|a)?\s*([a-z0-9 _-]+?)(?:\s+on the\s+{SIDE_WORDS}(?: side)?(?: of the (?:photo|picture|image|scene))?)?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related_to_object("
            f"{'wearing' if m.group(2).strip().lower() == 'wearing' else 'holding'}, "
            f"{_normalize_interaction_subject(m.group(1))}, "
            f"{_normalize_interaction_object(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+(wearing|holding|carrying|covered by)\s+(?:an|the|a)?\s*([a-z0-9 _-]+?)(?:\s+on the\s+{SIDE_WORDS}(?: side)?(?: of the (?:photo|picture|image|scene))?)?\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"related_to_object("
            f"{'wearing' if m.group(2).strip().lower() == 'wearing' else 'holding'}, "
            f"{_normalize_interaction_subject(m.group(1))}, "
            f"{_normalize_interaction_object(m.group(3))}"
            f")",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?) on the (right|left)(?: side| part)?\s+or\s+(?:on the\s+)?(right|left)(?: side| part)?(?: of the (?:photo|picture|image|scene))?\s*\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(f"query_horizontal_side_for_label({normalize_object_phrase(m.group(1))}, Side)", "symbol"),
    ),
    (
        re.compile(r"^\s*are there either (?:any )?([a-z0-9 _-]+?)\s+or\s+(?:any )?([a-z0-9 _-]+?)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*(?:are there any|is there any|do you see any)\s+({COLOR_WORDS})\s+([a-z0-9 _-]+?)\s+or\s+([a-z0-9 _-]+?)\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(_colored_either_predicate(m.group(1), m.group(2), m.group(3)), "boolean"),
    ),
    (
        re.compile(r"^\s*do you see (?:a|an)?\s*([a-z0-9 _-]+)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*are there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(r"^\s*is there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
        lambda m: ParsedQuery(
            f"exists_either_label({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*what color is the ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_color_for_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))}, C)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*what size is the ([a-z0-9 _-]+)\s+on the\s+({SIDE_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"query_size_for_label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))}, S)",
            "symbol",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the ([a-z0-9 _-]+?)\s+on the\s+({SIDE_WORDS})(?: side)?(?: of the (?:photo|picture|image|scene))?\s*\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"label_on_side({normalize_object_phrase(m.group(1))}, {_side(m.group(2))})",
            "boolean",
        ),
    ),
    (
        re.compile(
            rf"^\s*is the color of the ([a-z0-9 _-]+?)\s+({COLOR_WORDS})\??\s*$",
            re.I,
        ),
        lambda m: ParsedQuery(
            f"label_has_color({normalize_object_phrase(m.group(1))}, {normalize_object_phrase(m.group(2))})",
            "boolean",
        ),
    ),
]


def _fallback_query(question: str) -> ParsedQuery:
    if re.match(r"^\s*(?:is|are|do|does|did|was|were|has|have|can|could|will|would)\b", question, re.I):
        return ParsedQuery("open_boolean_unknown", "boolean")
    return ParsedQuery("query_open_unknown(Answer)", "symbol")


def parse_question(question: str) -> ParsedQuery:
    normalized = " ".join(normalize_question(question).canonical.strip().split())
    normalized = re.sub(r"^\s*is the (does|do|is|are)\b", r"\1", normalized, flags=re.I)
    normalized = re.sub(r"^\s*is the (what|which)\b", r"\1", normalized, flags=re.I)
    normalized = re.sub(rf"^\s*what color is the does the ([a-z0-9 _-]+?) have ({COLOR_WORDS})\??\s*$", r"does the \1 have \2 color?", normalized, flags=re.I)
    normalized = re.sub(r"\bwhat is the person\b", "what is the person", normalized, flags=re.I)
    normalized = re.sub(r"\bwhat is the woman\b", "what is the woman", normalized, flags=re.I)
    normalized = re.sub(r"\bwhat is the man\b", "what is the man", normalized, flags=re.I)
    normalized = re.sub(r"\bthat\s+(?:is|are)\s+not\s+[a-z0-9_-]+\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bthat\s+looks\s+(?:not\s+)?[a-z0-9_-]+\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bthat\s+look\s+(?:not\s+)?[a-z0-9_-]+\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bholding onto\b", "holding", normalized, flags=re.I)
    normalized = re.sub(r"\bhold onto\b", "hold", normalized, flags=re.I)
    normalized = re.sub(r"\bcarrying\b", "holding", normalized, flags=re.I)
    normalized = re.sub(r"\bon top of\b", "on", normalized, flags=re.I)
    normalized = re.sub(r"\bsitting atop\b", "sitting on", normalized, flags=re.I)
    normalized = re.sub(r"\bstanding atop\b", "standing on", normalized, flags=re.I)
    normalized = re.sub(r"\bresting atop\b", "resting on", normalized, flags=re.I)
    normalized = re.sub(r"\bhang from\b", "hanging from", normalized, flags=re.I)
    normalized = re.sub(r"\bparked alongside\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bwaiting for\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bstaring at\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bunderneath\b", "under", normalized, flags=re.I)
    normalized = re.sub(r"\bbeneath\b", "under", normalized, flags=re.I)
    normalized = re.sub(r"\baround\b", "near", normalized, flags=re.I)
    normalized = re.sub(
        r"\bon the (left|right|top|bottom|center|middle) of the (scene|photo|image|picture|photograph)\b",
        r"on the \1",
        normalized,
        flags=re.I,
    )
    normalized = re.sub(
        rf"\bmade(?:\s+of)?\s+[a-z0-9 _-]+?\s+(?=(?:{DESCRIPTOR_WORDS})\s+or\b)",
        "",
        normalized,
        flags=re.I,
    )
    normalized = re.sub(r"\bmade(?:\s+of)?\s+[a-z0-9 _-]+?\s+(?=look|looks|appear|appears|seem|seems)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bto the (left|right)\s+or\s+to the (left|right) of\b", r"\1 of or \2 of", normalized, flags=re.I)
    normalized = re.sub(r"\bto the (left|right)\s+or\s+the (left|right) of\b", r"\1 of or \2 of", normalized, flags=re.I)
    normalized = re.sub(r"\bto the (left of|right of)\b", r"\1", normalized, flags=re.I)
    normalized = re.sub(r"\bnext to\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bbeside\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bhe\b", "man", normalized, flags=re.I)
    normalized = re.sub(r"\bshe\b", "woman", normalized, flags=re.I)
    normalized = re.sub(r"\bin the middle of the (image|photo|picture|scene)\b", "on the middle", normalized, flags=re.I)
    normalized = re.sub(r"\bin the center of the (image|photo|picture|scene)\b", "on the center", normalized, flags=re.I)
    normalized = re.sub(r"\bin the middle\b", "on the middle", normalized, flags=re.I)
    normalized = re.sub(r"\bin the center\b", "on the center", normalized, flags=re.I)
    normalized = re.sub(r"\bin this (image|photo|picture|scene|photograph)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bin the (image|photo|picture|scene|photograph)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bof the (image|photo|picture|scene|photograph)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bthere\??\s*$", "", normalized, flags=re.I)
    normalized = " ".join(normalized.split())
    for pattern, builder in PRIORITY_PATTERNS:
        match = pattern.match(normalized)
        if match:
            return builder(match)
    for pattern, builder in QUESTION_PATTERNS:
        match = pattern.match(normalized)
        if match:
            return builder(match)
    return _fallback_query(normalized)
