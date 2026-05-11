from src.any_image.eval.gqa_router import GqaRoute, route_gqa_question


def _item(question, detailed, semantic, structural, program=None):
    return {
        "question": question,
        "answer": "yes",
        "types": {
            "detailed": detailed,
            "semantic": semantic,
            "structural": structural,
        },
        "semantic": program or [],
    }


def test_router_marks_current_supported_symbolic_question():
    decision = route_gqa_question(
        _item(
            "Do you see any cats?",
            "exist",
            "obj",
            "verify",
            [{"operation": "select", "argument": "cat (1)"}, {"operation": "exist", "argument": "?"}],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_marks_compound_attribute_questions_supported_after_parse_gate_expansion():
    decision = route_gqa_question(
        _item(
            "Is the window rectangular and white?",
            "verifyAttrs",
            "attr",
            "logical",
            [
                {"operation": "select", "argument": "window (1)"},
                {"operation": "verify shape", "argument": "rectangular"},
                {"operation": "verify color", "argument": "white"},
            ],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_marks_simple_relation_query_supported_after_parse_gate_expansion():
    decision = route_gqa_question(
        _item(
            "What device is above the keyboard?",
            "categoryRelS",
            "rel",
            "query",
            [
                {"operation": "select", "argument": "keyboard (3)"},
                {"operation": "relate", "argument": "device,above,s (1)"},
                {"operation": "query", "argument": "name"},
            ],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_allows_constructs_under_full_pool_gate():
    decision = route_gqa_question(
        _item(
            "What color is the shirt that the man is wearing?",
            "directOf",
            "attr",
            "query",
            [
                {"operation": "select", "argument": "shirt (1)"},
                {"operation": "relate", "argument": "man,wearing,o (1)"},
                {"operation": "query", "argument": "color"},
            ],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_marks_direct_color_query_supported_after_gate_expansion():
    decision = route_gqa_question(
        _item(
            "The table has which color?",
            "directWhich",
            "attr",
            "query",
            [{"operation": "select", "argument": "table (1)"}, {"operation": "query", "argument": "color"}],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_marks_direct_color_queries_supported_after_gate_expansion():
    decision = route_gqa_question(
        _item(
            "What color are the pants?",
            "directOf",
            "attr",
            "query",
            [{"operation": "select", "argument": "pants (3)"}, {"operation": "query", "argument": "color"}],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.current_supported is True
    assert decision.parser_parseable is True


def test_router_marks_newly_supported_relation_programs_symbolic():
    decision = route_gqa_question(
        _item(
            "What is around the open window?",
            "relS",
            "rel",
            "query",
            [
                {"operation": "select", "argument": "window (0)"},
                {"operation": "relate", "argument": "_,around,s (12)"},
                {"operation": "query", "argument": "name"},
            ],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.parser_parseable is True
    assert decision.current_supported is True


def test_router_marks_newly_supported_attribute_programs_symbolic():
    decision = route_gqa_question(
        _item(
            "Does the sweater look open and blue?",
            "verifyAttrs",
            "attr",
            "logical",
            [
                {"operation": "select", "argument": "sweater (11)"},
                {"operation": "verify color", "argument": "blue"},
                {"operation": "verify", "argument": "open"},
            ],
        )
    )

    assert decision.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert decision.parser_parseable is True
    assert decision.current_supported is True


def test_router_marks_newly_supported_global_and_category_questions_symbolic():
    weather = route_gqa_question(
        _item(
            "Is it overcast?",
            "weatherVerifyC",
            "global",
            "verify",
            [{"operation": "select", "argument": "scene"}, {"operation": "verify weather", "argument": "overcast"}],
        )
    )
    category = route_gqa_question(
        _item(
            "What kind of clothing is sleeveless?",
            "categoryThat",
            "cat",
            "query",
            [{"operation": "select", "argument": "clothing (1)"}, {"operation": "filter", "argument": "sleeveless"}],
        )
    )

    assert weather.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert category.route == GqaRoute.SYMBOLIC_SUPPORTED
    assert weather.parser_parseable is True
    assert category.parser_parseable is True
