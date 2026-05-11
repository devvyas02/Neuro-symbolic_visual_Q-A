from __future__ import annotations

from dataclasses import dataclass
import re


RELATION_WORDS = "left of|right of|above|below|near|on|under|in front of"
SIDE_WORDS = "left|right|top|bottom|center|middle"
COLOR_WORDS = "light brown|dark brown|light gray|dark gray|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver"
SIZE_WORDS = "small|medium|large"
SCENE_WORDS = "image|photo|picture|scene|photograph"


@dataclass(frozen=True)
class NormalizedQuestion:
    original: str
    canonical: str
    changed: bool
    reason: str


def _clean_question(question: str) -> str:
    text = " ".join(question.strip().split())
    text = text.replace("’", "'")
    text = re.sub(r"\bwhat's\b", "what is", text, flags=re.I)
    text = re.sub(r"\bwhats\b", "what is", text, flags=re.I)
    text = re.sub(r"\bwhere's\b", "where is", text, flags=re.I)
    text = re.sub(r"\bwheres\b", "where is", text, flags=re.I)
    text = re.sub(r"\bhow many\s+([a-z0-9 _-]+?)\s+do you see\??\s*$", r"how many \1 are there?", text, flags=re.I)
    text = re.sub(r"\bcan you (?:tell me|say|find|identify)\b", "", text, flags=re.I)
    text = re.sub(r"\bdo you think\b", "", text, flags=re.I)
    text = re.sub(r"\bplease\b", "", text, flags=re.I)
    text = re.sub(
        rf"\bin\s+(?:the\s+)?({SIDE_WORDS})\s+part\s+of\s+(?:this|the)\s+(?:{SCENE_WORDS})\b",
        r"on the \1",
        text,
        flags=re.I,
    )
    text = re.sub(r"\b(in|from|inside)\s+(?:this|the)\s+(?:image|photo|picture|scene|photograph)\b", "", text, flags=re.I)
    text = re.sub(r"\bof\s+(?:this|the)\s+(?:image|photo|picture|scene|photograph)\b", "", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\s+\?", "?", text)
    return text


def _article_object(value: str) -> str:
    value = " ".join(value.strip(" ?").split())
    value = re.sub(r"^(?:the|a|an|this|that|these|those)\s+", "", value, flags=re.I)
    return value


def _question(text: str) -> str:
    text = " ".join(text.strip().split())
    return text if text.endswith("?") else f"{text}?"


def _rewrite_common_form(cleaned: str) -> tuple[str, str] | None:
    lowered = cleaned.lower().strip(" ?")

    match = re.match(r"^on which side(?: of (?:the |this |that )?(?:image|photo|picture|scene|photograph))?\s+(?:is|are)\s+(?:the |a |an |this |that |these |those )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"which side is the {_article_object(match.group(1))} on"), "side query shorthand"

    match = re.match(r"^(?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+has\s+(?:what|which)\s+color$", lowered, re.I)
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "has-color shorthand"

    match = re.match(
        rf"^(?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+(?:to\s+the\s+)?({RELATION_WORDS})\s+(?:the |a |an )?([a-z0-9 _-]+?)\s+has\s+(?:what|which)\s+color$",
        lowered,
        re.I,
    )
    if match:
        subject = _article_object(match.group(1))
        relation = match.group(2)
        target = _article_object(match.group(3))
        return _question(f"what color is the {subject} {relation} the {target}"), "related has-color shorthand"

    match = re.match(
        r"^(?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+on\s+(?:the |a |an )?[a-z0-9 _-]+?\s+is\s+of\s+(?:what|which)\s+color$",
        lowered,
        re.I,
    )
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "contextual color shorthand"

    match = re.match(
        rf"^what color does (?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+(?:next to|beside|near)\s+(?:the |a |an )?([a-z0-9 _-]+?)\s+have$",
        lowered,
        re.I,
    )
    if match:
        return _question(
            f"what color is the {_article_object(match.group(1))} near the {_article_object(match.group(2))}"
        ), "related color-have shorthand"

    match = re.match(r"^what color does (?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+have$", lowered, re.I)
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "color-have shorthand"

    match = re.match(r"^(?:what is )?(?:the )?color of (?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "color shorthand"

    match = re.match(r"^what color is (?:the |a |an )?striped rug on top of (?:the |a |an )?carpet$", lowered, re.I)
    if match:
        return "what color is the rug?", "rug-carpet color shorthand"

    match = re.match(r"^what color\s+(?:is\s+)?(?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "color shorthand"

    match = re.match(r"^(?:what is )?(?:the )?([a-z0-9 _-]+?) color$", lowered, re.I)
    if match:
        return _question(f"what color is the {_article_object(match.group(1))}"), "possessive color shorthand"

    match = re.match(r"^(?:what is )?(?:the )?size of (?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"what size is the {_article_object(match.group(1))}"), "size shorthand"

    match = re.match(r"^(?:what is )?(?:the )?([a-z0-9 _-]+?) size$", lowered, re.I)
    if match:
        return _question(f"what size is the {_article_object(match.group(1))}"), "possessive size shorthand"

    match = re.match(r"^(?:count|number of|total number of)\s+([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"how many {_article_object(match.group(1))} are there"), "count shorthand"

    match = re.match(r"^(?:any|do you see any|is there any|are there any)\s+([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"are there any {_article_object(match.group(1))}"), "existence shorthand"

    match = re.match(r"^(?:is there|are there)\s+(?!both\b|either\b)([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"are there any {_article_object(match.group(1))}"), "existence shorthand"

    match = re.match(r"^(?:where|where is)\s+(?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        return _question(f"where is the {_article_object(match.group(1))}"), "location shorthand"

    match = re.match(rf"^(?:what is |what's )?({RELATION_WORDS})\s+(?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        if re.search(r"\bwhich\s+side\b", lowered, re.I):
            return None
        return _question(f"what is {match.group(1)} the {_article_object(match.group(2))}"), "relation target shorthand"

    match = re.match(rf"^([a-z0-9 _-]+?)\s+({RELATION_WORDS})\s+(?:the |a |an )?([a-z0-9 _-]+)$", lowered, re.I)
    if match:
        subject = _article_object(match.group(1))
        if re.search(r"\b(?:what|which|who|how|are|is|items of)\b", subject, re.I):
            return None
        relation = match.group(2)
        target = _article_object(match.group(3))
        return _question(f"is the {subject} {relation} the {target}"), "spatial relation shorthand"

    match = re.match(
        rf"^does\s+(?:the |a |an |this |that )?([a-z0-9 _-]+?)\s+look\s+(?:bright\s+(?:and\s+)?)?({COLOR_WORDS}|{SIZE_WORDS})$",
        lowered,
        re.I,
    )
    if match:
        return _question(f"is the {_article_object(match.group(1))} {match.group(2)}"), "look-attribute shorthand"

    match = re.match(rf"^(?:is\s+)?(?:the |a |an )?([a-z0-9 _-]+?)\s+({COLOR_WORDS}|{SIZE_WORDS})$", lowered, re.I)
    if match:
        if _article_object(match.group(1)) in {"it", "this", "that", "there"}:
            return None
        return _question(f"is the {_article_object(match.group(1))} {match.group(2)}"), "attribute shorthand"

    match = re.match(rf"^([a-z0-9 _-]+?)\s+on\s+(?:the\s+)?({SIDE_WORDS})(?:\s+side)?$", lowered, re.I)
    if match:
        return _question(f"is the {_article_object(match.group(1))} on the {match.group(2)}"), "side shorthand"

    match = re.match(r"^([a-z0-9 _-]+)$", lowered, re.I)
    if match and len(match.group(1).split()) <= 3:
        if re.match(r"^(?:is|are|do|does|did|can|could|would|should|what|where|who|which|how)\b", match.group(1), re.I):
            return None
        return _question(f"are there any {_article_object(match.group(1))}"), "bare object shorthand"

    return None


def normalize_question(question: str) -> NormalizedQuestion:
    original = question.strip()
    cleaned = _clean_question(original)
    rewrite = _rewrite_common_form(cleaned)
    if rewrite:
        canonical, reason = rewrite
    else:
        canonical, reason = _question(cleaned), "format cleanup"

    changed = canonical.lower().strip() != original.lower().strip()
    return NormalizedQuestion(
        original=original,
        canonical=canonical,
        changed=changed,
        reason=reason if changed else "unchanged",
    )
