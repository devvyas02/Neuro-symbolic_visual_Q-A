from src.any_image.perception.prompt_builder import prompts_from_question
from src.any_image.symbolic.question_normalizer import normalize_question
from src.any_image.symbolic.query_parser import parse_question
from src.any_image.symbolic.question_utils import aliases_for_detection_label


def test_parse_total_number_of_people_as_count_query():
    parsed = parse_question("total number of people")

    assert parsed.answer_kind == "count"
    assert parsed.query == "count_label(person, N)"


def test_parse_what_is_the_total_number_of_people_as_count_query():
    parsed = parse_question("What is the total number of people?")

    assert parsed.answer_kind == "count"
    assert parsed.query == "count_label(person, N)"


def test_prompts_include_person_for_total_number_question():
    prompts = prompts_from_question("What is the total number of people?")

    assert "person" in prompts


def test_color_of_object_shorthand():
    parsed = parse_question("color of the car?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_color_for_label(car, C)"
    assert "car" in prompts_from_question("color of the car?")


def test_normalizer_maps_common_user_phrasings_to_supported_forms():
    cases = {
        "car color": "what color is the car?",
        "what color car": "what color is the car?",
        "count people": "how many people are there?",
        "any cars": "are there any cars?",
        "where car": "where is the car?",
        "what's on table": "what is on the table?",
        "car left of person": "is the car left of the person?",
        "is car red": "is the car red?",
        "car on left": "is the car on the left?",
        "car": "are there any car?",
    }
    for user_text, canonical in cases.items():
        normalized = normalize_question(user_text)
        parsed = parse_question(user_text)
        prompts = prompts_from_question(user_text)

        assert normalized.canonical == canonical
        assert parsed.query
        assert prompts


def test_gqa_side_query_keeps_side_intent_after_normalization():
    parsed = parse_question("On which side of the picture is the leather bag?")
    prompts = prompts_from_question("On which side of the picture is the leather bag?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_side_for_label(bag, Side)"
    assert "bag" in prompts


def test_gqa_has_which_color_forms_normalize_to_color_queries():
    direct = parse_question("The table has which color?")
    related = parse_question("The electronic device to the left of the notebook has what color?")
    direct_does_have = parse_question("What color does the artwork have?")
    prompts = prompts_from_question("The electronic device to the left of the notebook has what color?")

    assert direct.query == "query_color_for_label(table, C)"
    assert related.query == "query_color_for_related_label(device, left_of, notebook, C)"
    assert direct_does_have.query == "query_color_for_label(artwork, C)"
    assert "device" in prompts
    assert "notebook" in prompts


def test_gqa_artwork_drink_and_cloth_prompts_are_cleaned():
    artwork_prompts = prompts_from_question("What color does the artwork have?")
    drink_prompts = prompts_from_question("What color is the drink in the bottom part of the picture?")

    assert "artwork" in artwork_prompts
    assert "does artwork have" not in artwork_prompts
    assert "drink" in drink_prompts
    assert parse_question("The cloth shirt has what color?").query == "query_color_for_label(shirt, C)"


def test_gqa_compound_color_and_contextual_color_forms():
    chair = parse_question("Is the chair light brown?")
    bin_query = parse_question("The trash bin on the beach is of which color?")
    rug = parse_question("What color is the striped rug on top of the carpet?")

    assert chair.query == "label_has_color(chair, brown)"
    assert prompts_from_question("Is the chair light brown?") == ["chair"]
    assert bin_query.query == "query_color_for_label(trash_bin, C)"
    assert rug.query == "query_color_for_label(rug, C)"


def test_gqa_modifier_and_action_context_cleanup():
    assert parse_question("On which side of the image are the metal cars?").query == "query_side_for_label(car, Side)"
    assert parse_question("What color is the skateboard the man is using?").query == "query_color_for_label(skateboard, C)"
    assert prompts_from_question("What color is the skateboard the man is using?") == ["skateboard"]
    assert "suitcase" in prompts_from_question("Are there suitcases or carts?")
    assert parse_question("Does the napkin look red?").query == "label_has_color(napkin, red)"
    assert "paper napkin" in prompts_from_question("Does the napkin look red?")
    assert parse_question("On which side of the picture is the happy gentleman?").query == "query_side_for_label(gentleman, Side)"
    assert prompts_from_question("On which side of the picture is the happy gentleman?")[0] == "gentleman"
    assert "soap holder" in prompts_from_question("What color is the soap dish?")
    assert "game controller" in prompts_from_question("Which side of the image is the controller on?")
    assert "white cups" in prompts_from_question("On which side of the picture are the white cups?")
    assert "head hair" in prompts_from_question("What color is the hair?")
    assert "soccer ball" in prompts_from_question("Is the soccer ball on the right side or on the left?")
    assert "plush toy" in prompts_from_question("Are there cats or toys?")


def test_where_activity_prompts_include_surfaces():
    prompts = prompts_from_question("Where is the person near the plants running?")

    assert "person" in prompts
    assert "plant" in prompts
    assert "lawn" in prompts
    assert "grass" in prompts


def test_gqa_modifier_and_question_prefix_cleanup_for_perception_queries():
    assert parse_question("What is in front of the huge building?").query == "related_labels(below, building, Labels)"
    assert parse_question("Do you think the uniform is blue?").query == "label_has_color(uniform, blue)"
    assert parse_question("On which side is the adult man?").query == "query_side_for_label(man, Side)"


def test_gqa_related_color_have_and_inverse_category_relation_forms():
    color = parse_question("What color does the cabbage next to the cauliflower have?")
    category = parse_question("What type of furniture is the bed in front of?")
    prompts = prompts_from_question("What color does the cabbage next to the cauliflower have?")

    assert color.query == "query_color_for_related_label(cabbage, near, cauliflower, C)"
    assert category.query == "query_specific_related_label_for_category(furniture, above, bed, Label)"
    assert "cabbage" in prompts
    assert "cauliflower" in prompts


def test_gqa_parse_gate_expansion_relation_articles_shapes_and_size_queries():
    relation = parse_question("Is the man to the left of a ball?")
    plural_relation = parse_question("Are the mugs to the right of the plastic utensils?")
    open_relation = parse_question("What is beneath the microwave?")
    shape = parse_question("The window near the switch has which shape?")
    size = parse_question("How big is the sink?")

    assert relation.query == "related(man, left_of, ball)"
    assert plural_relation.query == "related(mug, right_of, utensil)"
    assert open_relation.query == "related_labels(under, microwave, Labels)"
    assert shape.query == "query_shape_for_related_label(window, near, switch, S)"
    assert size.query == "query_size_for_label(sink, S)"
    assert "ball" in prompts_from_question("Is the man to the left of a ball?")
    assert "switch" in prompts_from_question("The window near the switch has which shape?")


def test_gqa_more_support_expansion_category_action_and_position_choices():
    assert parse_question("Which kind of clothing is blue?").query == (
        "query_specific_label_for_category_with_color(clothing, blue, Label)"
    )
    assert parse_question("What food is red?").query == (
        "query_specific_label_for_category_with_color(food, red, Label)"
    )
    assert parse_question("Is the jacket made of cotton large or small?").query == (
        "choose_size_for_label(jacket, large, small, Choice)"
    )
    assert parse_question("Where in the photograph is the umbrella, in the top or in the bottom?").query == (
        "query_vertical_side_for_label(umbrella, Side)"
    )
    assert parse_question("What is sitting on the floor?").query == "related_labels(on, floor, Labels)"
    assert parse_question("Who is standing at the table?").query == (
        "query_specific_related_label_for_category(person, near, table, Label)"
    )
    assert parse_question("The framed picture is hanging above what?").query == (
        "query_anchor_for_related_subject(above, frame, Label)"
    )
    assert "clothing" in prompts_from_question("Which kind of clothing is blue?")
    assert "table" in prompts_from_question("Who is standing at the table?")


def test_gqa_support_expansion_wearing_called_choices_and_plural_side():
    assert parse_question("Who is wearing the dress?").query == (
        "query_subject_for_related_object(wearing, dress, Label)"
    )
    assert parse_question("Is the kid wearing shorts?").query == (
        "related_to_object(wearing, kid, shorts)"
    )
    assert parse_question("Which side are the white houses on?").query == (
        "query_side_for_label(house, Side)"
    )
    assert parse_question("How does that car look like, orange or maybe white?").query == (
        "choose_color_for_label(car, orange, white, C)"
    )
    assert parse_question("Which color is the frisbee, red or yellow?").query == (
        "choose_color_for_label(frisbee, red, yellow, C)"
    )
    assert parse_question("How is the clothing item that is pink called?").query == (
        "query_specific_label_for_category_with_color(clothing, pink, Label)"
    )
    assert parse_question("What is the vehicle that is in front of the flag?").query == (
        "query_specific_related_label_for_category(vehicle, below, flag, Label)"
    )
    assert parse_question("Does the table look brown and rectangular?").query == (
        "label_has_color(table, brown), label_has_shape(table, rectangular)"
    )
    assert "dress" in prompts_from_question("Who is wearing the dress?")
    assert "house" in prompts_from_question("Which side are the white houses on?")
    assert "car" in prompts_from_question("How does that car look like, orange or maybe white?")


def test_gqa_support_expansion_position_and_inverse_relation_forms():
    assert parse_question("In which part of the picture is the computer monitor?").query == (
        "query_side_for_label(monitor, Side)"
    )
    assert parse_question("Which part is the umpire in?").query == (
        "query_side_for_label(umpire, Side)"
    )
    assert parse_question("The parked vehicles are waiting for what?").query == (
        "query_anchor_for_related_subject(near, vehicle, Label)"
    )
    assert parse_question("What animal is the woman staring at?").query == (
        "query_anchor_for_related_subject_with_category(animal, near, woman, Label)"
    )
    assert parse_question("What is that monitor in front of?").query == (
        "query_anchor_for_related_subject(below, monitor, Label)"
    )
    assert "monitor" in prompts_from_question("In which part of the picture is the computer monitor?")
    assert "vehicle" in prompts_from_question("The parked vehicles are waiting for what?")


def test_parse_is_there_a_or_a_as_either_query():
    parsed = parse_question("Is there a giraffe or a cow in the picture?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_either_label(giraffe, cow)"


def test_prompts_split_is_there_a_or_a_question():
    prompts = prompts_from_question("Is there an ottoman or a bed in the image?")

    assert "ottoman" in prompts
    assert "bed" in prompts
    assert "ottoman or bed" not in prompts


def test_countertop_detection_aliases_cover_counter_variants():
    assert "countertop" in aliases_for_detection_label("counter top")
    assert "countertop" in aliases_for_detection_label("kitchen counter")
    assert "napkin" in aliases_for_detection_label("paper napkin")
    assert "soap_dish" in aliases_for_detection_label("soap holder")
    assert "controller" in aliases_for_detection_label("video game controller")
    assert "hair" in aliases_for_detection_label("head hair")
    assert "ball" in aliases_for_detection_label("sports ball")
    assert "toy" in aliases_for_detection_label("plush toy")


def test_plural_ties_normalizes_to_tie():
    parsed = parse_question("Are there any black ties or glasses?")

    assert parsed.answer_kind == "boolean"
    assert "ty" not in parsed.query
    assert "tie" in parsed.query


def test_colored_or_question_preserves_color_constraint():
    parsed = parse_question("Are there any orange skis or snowboards in the photo?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "(exists_colored_label(orange, ski); exists_colored_label(orange, snowboard))"


def test_left_right_choice_question_returns_side_symbol():
    parsed = parse_question("Is the girl on the left side or on the right?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_horizontal_side_for_label(girl, Side)"


def test_left_right_choice_part_wording_returns_horizontal_side_symbol():
    parsed = parse_question("Is the bowl on the left part or on the right?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_horizontal_side_for_label(bowl, Side)"


def test_relation_color_choice_question_keeps_relation():
    parsed = parse_question("Is the tie above the garbage black or tan?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "choose_color_for_related_label(tie, above, garbage, black, tan, C)"


def test_are_there_without_any_parses_as_existence_query():
    parsed = parse_question("Are there pots?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_label(pot)"


def test_are_there_or_without_any_parses_as_either_query():
    parsed = parse_question("Are there glasses or women?")
    prompts = prompts_from_question("Are there glasses or women?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_either_label(glasses, woman)"
    assert "glasses" in prompts
    assert "woman" in prompts


def test_are_there_in_this_image_trailing_context_is_ignored():
    parsed = parse_question("Are there toothbrushes in this image?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_label(toothbrush)"


def test_relation_counter_does_not_match_on_inside_object_words():
    parsed = parse_question("Are there both a television and a phone in the photo?")
    prompts = prompts_from_question("Are there both a television and a phone in the photo?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_both_labels(television, phone)"
    assert "television" in prompts
    assert "phone" in prompts


def test_both_and_either_forms_do_not_fall_through_to_generic_existence():
    both = parse_question("Do you see both sheep and goats?")
    either = parse_question("Are there either any benches or helmets?")

    assert both.query == "exists_both_labels(sheep, goat)"
    assert prompts_from_question("Do you see both sheep and goats?")[:2] == ["sheep", "goat"]
    assert either.query == "exists_either_label(bench, helmet)"
    assert prompts_from_question("Are there either any benches or helmets?")[:2] == ["bench", "helmet"]


def test_do_you_see_without_article_parses_as_existence_query():
    parsed = parse_question("Do you see refrigerators in the photo?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_label(refrigerator)"


def test_is_there_either_without_article_parses_as_either_query():
    parsed = parse_question("Is there either rice or lettuce in this picture?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_either_label(rice, lettuce)"


def test_is_there_or_without_article_parses_as_either_query():
    parsed = parse_question("Is there food or ice in the photo?")
    prompts = prompts_from_question("Is there food or ice in the photo?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_either_label(food, ice)"
    assert "food" in prompts
    assert "ice" in prompts


def test_observable_existence_form_parses():
    parsed = parse_question("Is any desk observable in this photograph?")
    prompts = prompts_from_question("Is any desk observable in this photograph?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "exists_label(desk)"
    assert "desk" in prompts


def test_category_relation_query_parses():
    parsed = parse_question("What device is above the keyboard?")
    prompts = prompts_from_question("What device is above the keyboard?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_specific_related_label_for_category(device, above, keyboard, Label)"
    assert "keyboard" in prompts
    assert "laptop" in prompts


def test_plural_category_relation_query_parses():
    parsed = parse_question("What items of furniture are to the left of the boy?")
    prompts = prompts_from_question("What items of furniture are to the left of the boy?")

    assert parsed.answer_kind == "symbol"
    assert parsed.query == "query_specific_related_label_for_category(furniture, left_of, boy, Label)"
    assert "boy" in prompts
    assert "chair" in prompts


def test_non_person_word_wearing_relation_parses():
    parsed = parse_question("Is the kid wearing shorts?")
    prompts = prompts_from_question("Is the kid wearing shorts?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(wearing, kid, shorts)"
    assert "kid" in prompts
    assert "shorts" in prompts


def test_does_wear_relation_parses():
    parsed = parse_question("Does the person wear jeans?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(wearing, person, jeans)"


def test_does_hold_relation_parses():
    parsed = parse_question("Does the player hold a bat?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(holding, player, bat)"


def test_in_front_of_relation_maps_to_supported_depth_proxy():
    parsed = parse_question("Is the tree in front of the brush?")
    prompts = prompts_from_question("Is the tree in front of the brush?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(tree, below, brush)"
    assert "tree" in prompts
    assert "brush" in prompts


def test_on_top_relation_prompts_are_focused():
    parsed = parse_question("Is the pillow on top of the couch?")
    prompts = prompts_from_question("Is the pillow on top of the couch?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(pillow, on, couch)"
    assert "pillow" in prompts
    assert "couch" in prompts


def test_action_descriptor_relation_uses_primary_objects():
    parsed = parse_question("Is the sweet dessert sitting beside the food in front of the tape?")
    prompts = prompts_from_question("Is the sweet dessert sitting beside the food in front of the tape?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(dessert, near, food)"
    assert "dessert" in prompts
    assert "food" in prompts


def test_relation_anchor_relative_clause_is_ignored():
    parsed = parse_question("Is the building in front of the trees that are not short?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(building, below, tree)"


def test_filtered_person_wearing_relation_uses_primary_subject():
    parsed = parse_question("Is the person to the right of the tennis racket wearing a hat?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(wearing, person, hat)"


def test_visual_modifier_person_holding_relation_uses_primary_object():
    parsed = parse_question("Is the Caucasian person holding the bag that is made of plastic?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(holding, person, bag)"


def test_action_suffix_spatial_relation_uses_primary_anchor():
    parsed = parse_question("Is the soccer player in front of the goal watching the ball?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(player, below, goal)"


def test_that_looks_suffix_does_not_turn_spatial_query_into_attribute_check():
    parsed = parse_question("Is the player to the right of the frisbee that looks white?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related(player, right_of, frisbee)"


def test_snow_shoe_normalizes_to_shoe_for_wearing_relation():
    parsed = parse_question("Is the male person wearing a snow shoe?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(wearing, person, shoe)"


def test_locative_context_is_removed_from_interaction_subject():
    parsed = parse_question("Is the skater in the parking lot wearing shoes?")
    prompts = prompts_from_question("Is the skater in the parking lot wearing shoes?")

    assert parsed.answer_kind == "boolean"
    assert parsed.query == "related_to_object(wearing, skater, shoe)"
    assert "skater" in prompts
    assert "skater parking lot" not in prompts


def test_person_aliases_cover_common_gqa_roles():
    aliases = aliases_for_detection_label("person")

    assert "kid" in aliases
    assert "snowboarder" in aliases
    assert "player" in aliases
    assert "pitcher" in aliases


def test_furniture_aliases_cover_gqa_synonyms():
    assert "cupboard" in aliases_for_detection_label("cabinet")
    assert "coffee_table" in aliases_for_detection_label("table")


def test_field_aliases_cover_lawn_and_grass():
    assert "field" in aliases_for_detection_label("lawn")
    assert "field" in aliases_for_detection_label("grass")


def test_wearable_aliases_cover_common_gqa_items():
    assert "clothing" in aliases_for_detection_label("goggles")
    assert "clothing" in aliases_for_detection_label("watch")
    assert "shoe" in aliases_for_detection_label("sandal")
    assert "shoe" in aliases_for_detection_label("snow shoe")
    assert "face_mask" in aliases_for_detection_label("helmet")


def test_surface_and_container_aliases_cover_gqa_relation_targets():
    assert "desk" in aliases_for_detection_label("table")
    assert "trash_can" in aliases_for_detection_label("trash bin")
    assert "basket" in aliases_for_detection_label("container")
