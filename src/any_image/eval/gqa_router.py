from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum

from src.any_image.eval.build_gqa_manifest import (
    _contains_unsupported_construct,
    is_supported_question,
)
from src.any_image.symbolic.query_parser import parse_question


class GqaRoute(str, Enum):
    SYMBOLIC_SUPPORTED = "symbolic_supported"
    SYMBOLIC_PARSEABLE_MISSING_PERCEPTION = "symbolic_parseable_missing_perception"
    NEEDS_RELATION_SCENE_GRAPH = "needs_relation_scene_graph"
    NEEDS_ATTRIBUTE_REASONING = "needs_attribute_reasoning"
    NEEDS_VLM_FALLBACK = "needs_vlm_fallback"
    UNSUPPORTED_UNKNOWN = "unsupported_unknown"


RELATION_DETAILED_HINTS = (
    "rel",
    "position",
)
ATTRIBUTE_DETAILED_HINTS = (
    "attr",
    "color",
    "material",
    "weather",
    "place",
    "two",
    "choose",
    "direct",
    "verify",
)
VLM_DETAILED_HINTS = (
    "activity",
    "category",
    "room",
    "scene",
)
ATTRIBUTE_OPERATION_HINTS = (
    "filter",
    "verify",
    "choose",
    "query",
    "same",
    "different",
)
ATTRIBUTE_ARGUMENT_HINTS = (
    "color",
    "height",
    "hposition",
    "vposition",
    "size",
    "shape",
    "material",
    "weather",
    "cleanliness",
    "room",
)
VLM_OPERATION_HINTS = (
    "activity",
    "pose",
    "gender",
    "query name",
)


@dataclass(frozen=True)
class GqaRouteDecision:
    route: GqaRoute
    reason: str
    current_supported: bool
    parser_parseable: bool
    detailed_type: str
    semantic_type: str
    structural_type: str

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["route"] = self.route.value
        return payload


def _type_value(item: dict, key: str) -> str:
    return str(item.get("types", {}).get(key, "")).strip()


def _semantic_ops(item: dict) -> list[str]:
    return [
        str(step.get("operation", "")).strip().lower()
        for step in item.get("semantic", [])
        if isinstance(step, dict)
    ]


def _semantic_args(item: dict) -> list[str]:
    return [
        str(step.get("argument", "")).strip().lower()
        for step in item.get("semantic", [])
        if isinstance(step, dict)
    ]


def _has_relation_program(item: dict) -> bool:
    detailed = _type_value(item, "detailed").lower()
    semantic = _type_value(item, "semantic").lower()
    ops = _semantic_ops(item)
    return (
        semantic == "rel"
        or "rel" in detailed
        or any("relate" in op or op == "verify rel" for op in ops)
    )


def _has_attribute_program(item: dict) -> bool:
    detailed = _type_value(item, "detailed").lower()
    semantic = _type_value(item, "semantic").lower()
    ops = _semantic_ops(item)
    args = _semantic_args(item)
    if semantic == "attr":
        return True
    if any(hint in detailed for hint in ATTRIBUTE_DETAILED_HINTS):
        return True
    if any(hint in op for op in ops for hint in ATTRIBUTE_OPERATION_HINTS):
        return any(hint in op or hint in arg for hint in ATTRIBUTE_ARGUMENT_HINTS for op, arg in zip(ops, args))
    return False


def _needs_vlm(item: dict) -> bool:
    detailed = _type_value(item, "detailed").lower()
    semantic = _type_value(item, "semantic").lower()
    structural = _type_value(item, "structural").lower()
    ops = _semantic_ops(item)
    if semantic in {"global", "cat"}:
        return True
    if structural in {"query", "choose"} and semantic not in {"obj", "attr", "rel"}:
        return True
    if any(hint in detailed for hint in VLM_DETAILED_HINTS):
        return True
    return any(hint in op for op in ops for hint in VLM_OPERATION_HINTS)


def route_gqa_question(item: dict) -> GqaRouteDecision:
    question = str(item.get("question", "")).strip()
    detailed = _type_value(item, "detailed")
    semantic = _type_value(item, "semantic")
    structural = _type_value(item, "structural")
    current_supported = is_supported_question(question, item)

    parser_parseable = False
    parser_reason = ""
    try:
        parse_question(question)
        parser_parseable = True
    except ValueError as exc:
        parser_reason = str(exc)

    if current_supported:
        return GqaRouteDecision(
            route=GqaRoute.SYMBOLIC_SUPPORTED,
            reason="passes_current_symbolic_support_gate",
            current_supported=True,
            parser_parseable=parser_parseable,
            detailed_type=detailed,
            semantic_type=semantic,
            structural_type=structural,
        )

    if parser_parseable:
        reason = "parser_handles_question_but_current_gate_excludes_it"
        if _contains_unsupported_construct(question):
            reason = "parser_handles_question_but_construct_is_flagged_unsupported"
        return GqaRouteDecision(
            route=GqaRoute.SYMBOLIC_PARSEABLE_MISSING_PERCEPTION,
            reason=reason,
            current_supported=False,
            parser_parseable=True,
            detailed_type=detailed,
            semantic_type=semantic,
            structural_type=structural,
        )

    if _has_relation_program(item):
        return GqaRouteDecision(
            route=GqaRoute.NEEDS_RELATION_SCENE_GRAPH,
            reason="gqa_semantic_program_contains_relation",
            current_supported=False,
            parser_parseable=False,
            detailed_type=detailed,
            semantic_type=semantic,
            structural_type=structural,
        )

    if _needs_vlm(item):
        return GqaRouteDecision(
            route=GqaRoute.NEEDS_VLM_FALLBACK,
            reason="requires_global_or_open_ended_semantics",
            current_supported=False,
            parser_parseable=False,
            detailed_type=detailed,
            semantic_type=semantic,
            structural_type=structural,
        )

    if _has_attribute_program(item):
        return GqaRouteDecision(
            route=GqaRoute.NEEDS_ATTRIBUTE_REASONING,
            reason="gqa_semantic_program_contains_attribute_reasoning",
            current_supported=False,
            parser_parseable=False,
            detailed_type=detailed,
            semantic_type=semantic,
            structural_type=structural,
        )

    return GqaRouteDecision(
        route=GqaRoute.UNSUPPORTED_UNKNOWN,
        reason=parser_reason or "no_current_route",
        current_supported=False,
        parser_parseable=False,
        detailed_type=detailed,
        semantic_type=semantic,
        structural_type=structural,
    )
