import pytest

from src.any_image.symbolic.question_intent import (
    IntentRoute,
    UnsupportedQuestionIntent,
    interpret_question,
    require_supported_question,
)


def test_supported_casual_question_gets_symbolic_intent():
    decision = interpret_question("car color")

    assert decision.supported is True
    assert decision.route == IntentRoute.SYMBOLIC
    assert decision.intent == "color"
    assert decision.canonical_question == "what color is the car?"
    assert decision.parsed_query == "query_color_for_label(car, C)"


def test_weather_question_gets_symbolic_intent_after_support_expansion():
    decision = interpret_question("Is it overcast?")

    assert decision.supported is True
    assert decision.route == IntentRoute.SYMBOLIC
    assert decision.parsed_query == "weather_has_attribute(overcast)"


def test_material_question_gets_symbolic_intent_after_support_expansion():
    decision = interpret_question("Is the table made of wood?")

    assert decision.supported is True
    assert decision.route == IntentRoute.SYMBOLIC
    assert decision.parsed_query == "label_has_material(table, wood)"


def test_depth_relation_gets_symbolic_intent_after_support_expansion():
    decision = interpret_question("Is the car behind the person?")

    assert decision.supported is True
    assert decision.route == IntentRoute.SYMBOLIC
    assert decision.parsed_query == "related(car, behind, person)"


def test_require_supported_question_returns_fallback_intent_for_open_question():
    decision = require_supported_question("Why is the person smiling?")

    assert decision.supported is True
    assert decision.route == IntentRoute.SYMBOLIC
    assert decision.parsed_query == "query_open_unknown(Answer)"
