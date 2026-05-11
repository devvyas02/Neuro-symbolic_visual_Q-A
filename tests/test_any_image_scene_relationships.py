from src.any_image.perception.build_scene_graph import _compute_relationships
from src.any_image.perception.types import Detection, SceneGraph
from src.any_image.symbolic.run_prolog import answer_question


def _det(label, bbox, score=1.0):
    x1, y1, x2, y2 = bbox
    return Detection(
        object_id=label,
        label=label,
        score=score,
        bbox=list(bbox),
        center=((x1 + x2) / 2, (y1 + y2) / 2),
        area_ratio=((x2 - x1) * (y2 - y1)) / (640 * 480),
    )


def _relations(n, **items):
    names = (
        "left_of",
        "right_of",
        "above",
        "below",
        "behind",
        "inside",
        "near",
        "on",
        "under",
        "wearing",
        "holding",
    )
    relations = {name: [[] for _ in range(n)] for name in names}
    for name, adjacency in items.items():
        relations[name] = adjacency
    return relations


def test_object_contained_on_furniture_counts_as_on_relation():
    detections = [
        _det("pillow", (400, 130, 640, 350)),
        _det("couch", (0, 0, 640, 430)),
    ]

    relations = _compute_relationships(detections, (640, 480), near_distance_ratio=0.18)

    assert relations["on"][0] == [1]


def test_overlapping_side_by_side_regions_count_as_near():
    detections = [
        _det("lawn", (1, 485, 479, 639)),
        _det("gravel", (415, 551, 479, 639)),
    ]

    relations = _compute_relationships(detections, (640, 640), near_distance_ratio=0.18)

    assert relations["near"][0] == [1]


def test_object_on_floor_counts_as_above_surface():
    detections = [
        _det("net", (0, 400, 288, 499)),
        _det("floor", (0, 337, 333, 499)),
    ]

    relations = _compute_relationships(detections, (640, 500), near_distance_ratio=0.18)

    assert relations["on"][0] == [1]
    assert relations["above"][0] == [1]


def test_object_on_rug_alias_counts_as_surface_support():
    detections = [
        _det("suitcase", (206, 391, 480, 628)),
        _det("mat", (0, 417, 480, 639)),
    ]

    relations = _compute_relationships(detections, (640, 640), near_distance_ratio=0.18)

    assert relations["on"][0] == [1]


def test_lower_body_clothing_counts_as_worn():
    detections = [
        _det("person", (12, 129, 638, 432)),
        _det("shorts", (405, 368, 586, 433)),
    ]

    relations = _compute_relationships(detections, (640, 480), near_distance_ratio=0.18)

    assert relations["wearing"][0] == [1]


def test_under_relation_allows_below_overlapping_objects():
    detections = [
        _det("trash", (120, 451, 238, 580)),
        _det("sink", (0, 319, 220, 422)),
    ]

    relations = _compute_relationships(detections, (640, 640), near_distance_ratio=0.18)

    assert relations["under"][0] == [1]


def test_person_word_falls_back_to_best_generic_person_for_relations():
    detections = [
        _det("person", (0, 0, 100, 300), score=0.9),
        _det("boy", (150, 0, 250, 300), score=0.6),
        _det("watch", (40, 120, 55, 140)),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3, wearing=[[2], [], []]),
    )

    assert answer_question(scene_graph, "Is the man wearing a watch?") == "yes"


def test_role_person_label_can_fall_back_to_generic_person_for_relations():
    detections = [
        _det("pitcher", (300, 0, 420, 300), score=0.7),
        _det("person", (0, 0, 100, 300), score=0.9),
        _det("shoe", (40, 240, 55, 280), score=0.7),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3, wearing=[[], [2], []]),
    )

    assert answer_question(scene_graph, "Does the pitcher wear a shoe?") == "yes"


def test_specific_person_word_can_use_generic_person_relation_when_exact_label_misses():
    detections = [
        _det("man", (0, 0, 100, 300), score=0.9),
        _det("person", (150, 0, 250, 300), score=0.6),
        _det("hat", (170, 20, 210, 60), score=0.7),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3, wearing=[[], [2], []]),
    )

    assert answer_question(scene_graph, "Is the man wearing a hat?") == "yes"


def test_who_behind_fallback_returns_person_not_wearable():
    detections = [
        _det("man", (180, 80, 300, 400), score=0.8),
        _det("woman", (220, 220, 350, 430), score=0.7),
        _det("wetsuit", (185, 120, 295, 390), score=0.95),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3, behind=[[1, 2], [], []], near=[[1, 2], [0], [0]]),
    )

    assert answer_question(scene_graph, "Who is the man walking behind of?") == "woman"


def test_wearing_fallback_uses_nearest_specific_person_when_relation_missing():
    detections = [
        _det("girl", (100, 80, 240, 430), score=0.7),
        _det("person", (390, 90, 520, 420), score=0.95),
        _det("skirt", (125, 250, 220, 390), score=0.8),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3),
    )

    assert answer_question(scene_graph, "Who is wearing the skirt?") == "girl"


def test_missing_on_relation_falls_back_to_nearest_furniture_support():
    detections = [
        _det("picture frame", (220, 120, 320, 230), score=0.8),
        _det("shelf", (160, 210, 420, 260), score=0.7),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(2),
    )

    assert answer_question(scene_graph, "What item of furniture does the picture frame sit on?") == "shelf"


def test_missing_picture_frame_can_use_visible_bookshelf_support_as_shelf():
    detections = [
        _det("bookshelf", (70, 0, 335, 635), score=0.8),
        _det("book", (160, 205, 254, 401), score=0.6),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(480, 640),
        objects=detections,
        relationships=_relations(2),
    )

    assert answer_question(scene_graph, "What item of furniture does the picture frame sit on?") == "shelf"


def test_embedded_relation_where_question_uses_surface_support():
    detections = [
        _det("person", (220, 120, 320, 410), score=0.9),
        _det("plants", (340, 170, 430, 410), score=0.7),
        _det("lawn", (0, 350, 640, 480), score=0.8),
    ]
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(640, 480),
        objects=detections,
        relationships=_relations(3, near=[[1], [0], []], on=[[2], [], []]),
    )

    assert answer_question(scene_graph, "Where is the person near the plants running?") == "lawn"


def test_terracotta_pot_brown_can_answer_orange_choice():
    detections = [
        _det("flower pot", (355, 245, 389, 312), score=0.7),
        _det("shelf", (340, 16, 379, 95), score=0.6),
    ]
    detections[0].attributes["color"] = "brown"
    detections[1].attributes["color"] = "gray"
    for idx, detection in enumerate(detections):
        detection.object_id = f"o{idx}"
    scene_graph = SceneGraph(
        image_path="synthetic.jpg",
        image_size=(427, 640),
        objects=detections,
        relationships=_relations(2, on=[[1], []]),
    )

    assert answer_question(scene_graph, "Is the flower pot on the shelf gray or orange?") == "orange"
