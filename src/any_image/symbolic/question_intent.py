from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import re

from src.any_image.symbolic.question_normalizer import normalize_question
from src.any_image.symbolic.query_parser import parse_question


class IntentRoute(str, Enum):
    SYMBOLIC = "symbolic"
    NEEDS_RELATION_SCENE_GRAPH = "needs_relation_scene_graph"
    NEEDS_ATTRIBUTE_REASONING = "needs_attribute_reasoning"
    NEEDS_VLM_FALLBACK = "needs_vlm_fallback"
    UNSUPPORTED_UNKNOWN = "unsupported_unknown"


@dataclass(frozen=True)
class IntentDecision:
    route: IntentRoute
    supported: bool
    original_question: str
    canonical_question: str
    normalization_reason: str
    normalization_changed: bool
    answer_kind: str
    parsed_query: str
    intent: str
    reason: str
    suggestions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["route"] = self.route.value
        return payload


class UnsupportedQuestionIntent(ValueError):
    def __init__(self, decision: IntentDecision):
        self.decision = decision
        suggestions = ""
        if decision.suggestions:
            suggestions = " Try: " + " | ".join(decision.suggestions)
        super().__init__(f"{decision.reason}{suggestions}")


def _symbolic_intent(answer_kind: str, query: str) -> str:
    if query.startswith("count_"):
        return "count"
    if "color" in query:
        return "color"
    if "size" in query:
        return "size"
    if "side" in query:
        return "side"
    if "related" in query or any(rel in query for rel in ("left_of", "right_of", "above", "below", "near", "on", "under")):
        return "relation"
    if answer_kind == "boolean":
        return "verification"
    return answer_kind


def _unsupported_route(canonical: str, parser_error: str) -> tuple[IntentRoute, str, str, tuple[str, ...]]:
    text = canonical.lower()
    if re.search(r"\b(weather|overcast|sunny|cloudy|raining|rainy|snowing|daytime|nighttime|indoors|outdoors)\b", text):
        return (
            IntentRoute.NEEDS_VLM_FALLBACK,
            "global_scene",
            "This asks for global scene or weather semantics, which need a VLM fallback.",
            (
                "is there a cloud?",
                "what color is the sky?",
                "are there any umbrellas?",
            ),
        )
    if re.search(r"\b(why|how did|what happened|doing|activity|playing|working|waiting|watching|walking|running|smiling)\b", text):
        return (
            IntentRoute.NEEDS_VLM_FALLBACK,
            "activity_or_commonsense",
            "This asks for activity, event, or commonsense interpretation, which needs a VLM fallback.",
            (
                "is there a person?",
                "who is holding the umbrella?",
                "what is near the person?",
            ),
        )
    if re.search(r"\b(kind|type|category|called|name)\b", text):
        return (
            IntentRoute.NEEDS_VLM_FALLBACK,
            "open_category",
            "This asks for open-ended category naming, which needs a VLM fallback.",
            (
                "what is on the table?",
                "are there any clothes?",
                "what color is the shirt?",
            ),
        )
    if re.search(r"\b(material|wooden|metal|plastic|glass|fabric|leather|made of|texture|rough|smooth|clear|open|closed|clean|dirty)\b", text):
        return (
            IntentRoute.NEEDS_ATTRIBUTE_REASONING,
            "attribute_reasoning",
            "This asks for material, texture, state, or fine-grained attributes not supported by the symbolic attributes yet.",
            (
                "what color is the object?",
                "what size is the object?",
                "is the object red?",
            ),
        )
    if re.search(r"\b(behind|between|around|inside|through|against|next behind)\b", text):
        return (
            IntentRoute.NEEDS_RELATION_SCENE_GRAPH,
            "unsupported_relation",
            "This asks for a relation that needs richer scene-graph geometry than the current symbolic relation set.",
            (
                "is the car near the person?",
                "is the sign above the door?",
                "what is on the table?",
            ),
        )
    relation_mentions = len(re.findall(r"\b(left of|right of|above|below|near|on|under|in front of)\b", text))
    if relation_mentions > 1:
        return (
            IntentRoute.NEEDS_RELATION_SCENE_GRAPH,
            "chained_relation",
            "This chains multiple spatial relations; the current symbolic executor supports simple relations only.",
            (
                "is the object left of the person?",
                "what is near the car?",
                "how many people are near the car?",
            ),
        )
    return (
        IntentRoute.UNSUPPORTED_UNKNOWN,
        "unknown",
        parser_error,
        (
            "how many cars are there?",
            "what color is the car?",
            "is the car left of the person?",
        ),
    )


def interpret_question(question: str) -> IntentDecision:
    normalized = normalize_question(question)
    try:
        parsed = parse_question(normalized.canonical)
    except ValueError as exc:
        route, intent, reason, suggestions = _unsupported_route(normalized.canonical, str(exc))
        return IntentDecision(
            route=route,
            supported=False,
            original_question=normalized.original,
            canonical_question=normalized.canonical,
            normalization_reason=normalized.reason,
            normalization_changed=normalized.changed,
            answer_kind="unsupported",
            parsed_query="",
            intent=intent,
            reason=reason,
            suggestions=suggestions,
        )

    return IntentDecision(
        route=IntentRoute.SYMBOLIC,
        supported=True,
        original_question=normalized.original,
        canonical_question=normalized.canonical,
        normalization_reason=normalized.reason,
        normalization_changed=normalized.changed,
        answer_kind=parsed.answer_kind,
        parsed_query=parsed.query,
        intent=_symbolic_intent(parsed.answer_kind, parsed.query),
        reason="supported_symbolic_intent",
        suggestions=(),
    )


def require_supported_question(question: str) -> IntentDecision:
    decision = interpret_question(question)
    if not decision.supported:
        raise UnsupportedQuestionIntent(decision)
    return decision
