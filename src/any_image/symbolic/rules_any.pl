:- dynamic object/2.
:- dynamic label/2.
:- dynamic color/2.
:- dynamic size/2.
:- dynamic shape/2.
:- dynamic material/2.
:- dynamic attribute/2.
:- dynamic activity/2.
:- dynamic weather/1.
:- dynamic place/1.
:- dynamic score/2.
:- dynamic bbox/5.
:- dynamic center/3.
:- dynamic center_ratio/3.
:- dynamic left_of/2.
:- dynamic right_of/2.
:- dynamic above/2.
:- dynamic below/2.
:- dynamic behind/2.
:- dynamic inside/2.
:- dynamic near/2.
:- dynamic on/2.
:- dynamic under/2.
:- dynamic wearing/2.
:- dynamic holding/2.
:- dynamic image_left/1.
:- dynamic image_right/1.
:- dynamic image_top/1.
:- dynamic image_bottom/1.
:- dynamic image_center/1.

open_boolean_unknown :-
    fail.

query_open_unknown(unknown).

label_object(Label, Obj) :-
    object(Obj, Label).

best_label(Label, Obj) :-
    findall(Score-Object, (object(Object, Label), score(Object, Score)), Pairs),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

person_like_label(person).
person_like_label(man).
person_like_label(woman).
person_like_label(boy).
person_like_label(girl).

role_person_like_label(player).
role_person_like_label(skier).
role_person_like_label(snowboarder).
role_person_like_label(surfer).
role_person_like_label(driver).
role_person_like_label(catcher).
role_person_like_label(performer).
role_person_like_label(pitcher).
role_person_like_label(umpire).
role_person_like_label(skater).
role_person_like_label(athlete).
role_person_like_label(coach).

single_person_object(Obj) :-
    findall(PersonObj, object(PersonObj, person), RawObjects),
    sort(RawObjects, [Obj]).

best_person_object(Obj) :-
    findall(Score-Object, (object(Object, person), score(Object, Score)), Pairs),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

best_label_or_single_person(Label, Obj) :-
    best_label(Label, Obj).

best_label_or_single_person(Label, Obj) :-
    person_like_label(Label),
    \+ object(_, Label),
    single_person_object(Obj).

best_label_or_single_person(Label, Obj) :-
    person_like_label(Label),
    \+ object(_, Label),
    best_person_object(Obj).

object_or_single_person(Label, Obj) :-
    object(Obj, Label).

object_or_single_person(Label, Obj) :-
    person_like_label(Label),
    \+ object(_, Label),
    single_person_object(Obj).

object_or_single_person(Label, Obj) :-
    person_like_label(Label),
    \+ object(_, Label),
    best_person_object(Obj).

object_or_single_person(Label, Obj) :-
    person_like_label(Label),
    object(Obj, person).

object_or_single_person(Label, Obj) :-
    role_person_like_label(Label),
    best_person_object(Obj).

related_object(Relation, AnchorLabel, Obj) :-
    label_object(AnchorLabel, AnchorObj),
    Goal =.. [Relation, Obj, AnchorObj],
    call(Goal).

best_related_object(Relation, AnchorLabel, Obj) :-
    findall(Score-Object, (related_object(Relation, AnchorLabel, Object), score(Object, Score)), Pairs),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

first_related_object_label(TargetLabel, Relation, AnchorLabel, Obj) :-
    label_object(AnchorLabel, AnchorObj),
    object(Obj, TargetLabel),
    Goal =.. [Relation, Obj, AnchorObj],
    call(Goal),
    !.

best_related_object_label(TargetLabel, Relation, AnchorLabel, Obj) :-
    findall(
        Score-Object,
        (
            label_object(AnchorLabel, AnchorObj),
            object(Object, TargetLabel),
            Goal =.. [Relation, Object, AnchorObj],
            call(Goal),
            score(Object, Score)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

first_label_on_side(Label, SidePredicate, Obj) :-
    object(Obj, Label),
    Goal =.. [SidePredicate, Obj],
    call(Goal).

first_label_on_side(Label, SidePredicate, Obj) :-
    person_like_label(Label),
    \+ object(_, Label),
    single_person_object(Obj),
    Goal =.. [SidePredicate, Obj],
    call(Goal).

best_label_on_side(Label, SidePredicate, Obj) :-
    findall(
        Score-Object,
        (
            first_label_on_side(Label, SidePredicate, Object),
            score(Object, Score)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

first_related_label_on_side(Relation, AnchorLabel, SidePredicate, Obj) :-
    first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
    Goal =.. [Relation, Obj, AnchorObj],
    call(Goal).

first_related_object_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Obj) :-
    first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
    object(Obj, TargetLabel),
    Goal =.. [Relation, Obj, AnchorObj],
    call(Goal),
    !.

best_related_object_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Obj) :-
    findall(
        Score-Object,
        (
            first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
            object(Object, TargetLabel),
            Goal =.. [Relation, Object, AnchorObj],
            call(Goal),
            score(Object, Score)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Obj|_]).

count_label(Label, Count) :-
    findall(Obj, object(Obj, Label), RawObjects),
    sort(RawObjects, Objects),
    length(Objects, Count).

exists_label(Label) :-
    object(_, Label).

exists_related_label(Label, Relation, AnchorLabel) :-
    count_related_label(Label, Relation, AnchorLabel, Count),
    Count > 0.

exists_label_on_side(Label, SidePredicate) :-
    first_label_on_side(Label, SidePredicate, _).

exists_related_label_on_side(Label, Relation, AnchorLabel, SidePredicate) :-
    count_related_label_on_side(Label, Relation, AnchorLabel, SidePredicate, Count),
    Count > 0.

exists_both_labels(LabelA, LabelB) :-
    exists_label(LabelA),
    exists_label(LabelB).

exists_both_labels(LabelA, LabelB) :-
    person_like_label(LabelA),
    person_like_label(LabelB),
    count_label(person, Count),
    Count >= 2.

exists_both_labels(LabelA, LabelB) :-
    person_like_label(LabelA),
    exists_label(LabelB),
    count_label(person, Count),
    Count >= 1.

exists_both_labels(LabelA, LabelB) :-
    exists_label(LabelA),
    person_like_label(LabelB),
    count_label(person, Count),
    Count >= 1.

exists_either_label(LabelA, LabelB) :-
    exists_label(LabelA);
    exists_label(LabelB).

count_related_label(Label, Relation, AnchorLabel, Count) :-
    findall(
        Obj,
        (
            object(Obj, Label),
            related_object(Relation, AnchorLabel, Obj)
        ),
        RawObjects
    ),
    sort(RawObjects, Objects),
    length(Objects, Count).

count_related_label_on_side(Label, Relation, AnchorLabel, SidePredicate, Count) :-
    findall(
        Obj,
        (
            object(Obj, Label),
            first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
            Goal =.. [Relation, Obj, AnchorObj],
            call(Goal)
        ),
        RawObjects
    ),
    sort(RawObjects, Objects),
    length(Objects, Count).

count_compare(LabelA, Op, LabelB) :-
    count_label(LabelA, CountA),
    count_label(LabelB, CountB),
    Goal =.. [Op, CountA, CountB],
    call(Goal).

exists_colored_label(Color, Label) :-
    object(Obj, Label),
    color(Obj, Color).

label_has_color(Label, Color) :-
    best_label(Label, Obj),
    color(Obj, Color).

compare_label_color(LabelA, Op, LabelB) :-
    query_color_for_label(LabelA, ColorA),
    query_color_for_label(LabelB, ColorB),
    (
        Op = same -> ColorA = ColorB
    ;
        Op = different -> ColorA \= ColorB
    ).

label_has_size(Label, Size) :-
    best_label(Label, Obj),
    size(Obj, Size).

label_has_shape(Label, Shape) :-
    best_label(Label, Obj),
    shape(Obj, Shape).

label_has_material(Label, Material) :-
    best_label(Label, Obj),
    material(Obj, Material).

label_has_attribute(Label, Attribute) :-
    label_has_color(Label, Attribute).

label_has_attribute(Label, Attribute) :-
    label_has_size(Label, Attribute).

label_has_attribute(Label, Attribute) :-
    label_has_shape(Label, Attribute).

label_has_attribute(Label, Attribute) :-
    label_has_material(Label, Attribute).

label_has_attribute(Label, Attribute) :-
    best_label(Label, Obj),
    attribute(Obj, Attribute).

query_color_for_label(Label, Color) :-
    best_label(Label, Obj),
    color(Obj, Color).

query_size_for_label(Label, Size) :-
    best_label(Label, Obj),
    size(Obj, Size).

query_shape_for_label(Label, Shape) :-
    best_label(Label, Obj),
    shape(Obj, Shape).

query_material_for_label(Label, Material) :-
    best_label(Label, Obj),
    material(Obj, Material).

query_attribute_for_label(Label, Attribute) :-
    query_color_for_label(Label, Attribute).

query_attribute_for_label(Label, Attribute) :-
    query_size_for_label(Label, Attribute).

query_attribute_for_label(Label, Attribute) :-
    query_shape_for_label(Label, Attribute).

query_attribute_for_label(Label, Attribute) :-
    query_material_for_label(Label, Attribute).

query_attribute_for_label(Label, Attribute) :-
    best_label(Label, Obj),
    attribute(Obj, Attribute).

query_specific_label_for_category(Category, Label) :-
    best_label(Category, Obj),
    label(Obj, Label).

query_specific_label_for_category_with_color(Category, Color, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            color(Obj, Color),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_label_for_category_with_size(Category, Size, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            size(Obj, Size),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_label_for_category_with_shape(Category, Shape, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            shape(Obj, Shape),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_label_for_category_with_material(Category, Material, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            material(Obj, Material),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_label_for_category_with_attribute(Category, Attribute, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            (
                color(Obj, Attribute);
                size(Obj, Attribute);
                shape(Obj, Attribute);
                material(Obj, Attribute);
                attribute(Obj, Attribute)
            ),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_related_label_for_category(Category, Relation, AnchorLabel, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            object(Obj, Category),
            related_object(Relation, AnchorLabel, Obj),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_related_label_for_category_on_side(Category, Relation, AnchorLabel, SidePredicate, Label) :-
    findall(
        Score-ResolvedLabel,
        (
            first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
            object(Obj, Category),
            Goal =.. [Relation, Obj, AnchorObj],
            call(Goal),
            score(Obj, Score),
            label(Obj, ResolvedLabel)
        ),
        Pairs
    ),
    keysort(Pairs, Sorted),
    reverse(Sorted, [_-Label|_]).

query_specific_label_for_category_on_side(Category, SidePredicate, Label) :-
    first_label_on_side(Category, SidePredicate, Obj),
    label(Obj, Label).

query_color_for_related(Relation, AnchorLabel, Color) :-
    best_related_object(Relation, AnchorLabel, Obj),
    color(Obj, Color).

query_size_for_related(Relation, AnchorLabel, Size) :-
    best_related_object(Relation, AnchorLabel, Obj),
    size(Obj, Size).

query_color_for_related_label(TargetLabel, Relation, AnchorLabel, Color) :-
    best_related_object_label(TargetLabel, Relation, AnchorLabel, Obj),
    color(Obj, Color).

query_color_for_related_label(TargetLabel, _Relation, _AnchorLabel, Color) :-
    best_label(TargetLabel, Obj),
    color(Obj, Color).

query_size_for_related_label(TargetLabel, Relation, AnchorLabel, Size) :-
    best_related_object_label(TargetLabel, Relation, AnchorLabel, Obj),
    size(Obj, Size).

query_shape_for_related_label(TargetLabel, Relation, AnchorLabel, Shape) :-
    best_related_object_label(TargetLabel, Relation, AnchorLabel, Obj),
    shape(Obj, Shape).

query_shape_for_related_label(TargetLabel, _Relation, _AnchorLabel, Shape) :-
    best_label(TargetLabel, Obj),
    shape(Obj, Shape).

query_color_for_label_on_side(Label, SidePredicate, Color) :-
    first_label_on_side(Label, SidePredicate, Obj),
    color(Obj, Color).

query_size_for_label_on_side(Label, SidePredicate, Size) :-
    first_label_on_side(Label, SidePredicate, Obj),
    size(Obj, Size).

query_color_for_related_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Color) :-
    best_related_object_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Obj),
    color(Obj, Color).

query_size_for_related_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Size) :-
    best_related_object_label_on_side(TargetLabel, Relation, AnchorLabel, SidePredicate, Obj),
    size(Obj, Size).

related(LabelA, Relation, LabelB) :-
    label_object(LabelA, ObjA),
    label_object(LabelB, ObjB),
    Goal =.. [Relation, ObjA, ObjB],
    call(Goal).

related_to_object(Relation, SubjectLabel, ObjectLabel) :-
    object_or_single_person(SubjectLabel, SubjectObj),
    label_object(ObjectLabel, ObjectObj),
    Goal =.. [Relation, SubjectObj, ObjectObj],
    call(Goal).

query_subject_for_related_object(Relation, ObjectLabel, SubjectLabel) :-
    best_label(ObjectLabel, ObjectObj),
    Goal =.. [Relation, SubjectObj, ObjectObj],
    call(Goal),
    label(SubjectObj, SubjectLabel),
    !.

query_related_object_label(Relation, SubjectLabel, ObjectLabel) :-
    object_or_single_person(SubjectLabel, SubjectObj),
    Goal =.. [Relation, SubjectObj, ObjectObj],
    call(Goal),
    label(ObjectObj, ObjectLabel),
    !.

query_anchor_for_related_subject(Relation, SubjectLabel, AnchorLabel) :-
    object_or_single_person(SubjectLabel, SubjectObj),
    Goal =.. [Relation, SubjectObj, AnchorObj],
    call(Goal),
    label(AnchorObj, AnchorLabel),
    !.

query_anchor_for_related_subject_with_category(Category, Relation, SubjectLabel, AnchorLabel) :-
    object_or_single_person(SubjectLabel, SubjectObj),
    object(AnchorObj, Category),
    Goal =.. [Relation, SubjectObj, AnchorObj],
    call(Goal),
    label(AnchorObj, AnchorLabel),
    !.

label_on_side(Label, SidePredicate) :-
    first_label_on_side(Label, SidePredicate, _).

query_side_for_label(Label, Side) :-
    best_label_or_single_person(Label, Obj),
    (
        image_left(Obj) -> Side = left
    ;
        image_right(Obj) -> Side = right
    ;
        center_ratio(Obj, XRatio, _),
        ( XRatio < 0.5 -> Side = left ; Side = right )
    ;
        image_center(Obj) -> Side = center
    ;
        image_top(Obj) -> Side = top
    ;
        image_bottom(Obj) -> Side = bottom
    ).

query_horizontal_side_for_label(Label, Side) :-
    best_label_or_single_person(Label, Obj),
    center_ratio(Obj, XRatio, _),
    ( XRatio < 0.5 -> Side = left ; Side = right ).

query_vertical_side_for_label(Label, Side) :-
    best_label_or_single_person(Label, Obj),
    center_ratio(Obj, _, YRatio),
    ( YRatio < 0.5 -> Side = top ; Side = bottom ).

choose_color_for_label(Label, ColorA, ColorB, Choice) :-
    query_color_for_label(Label, Color),
    (
        Color = ColorA -> Choice = ColorA
    ;
        Color = ColorB -> Choice = ColorB
    ).

choose_size_for_label(Label, SizeA, SizeB, Choice) :-
    query_size_for_label(Label, Size),
    (
        Size = SizeA -> Choice = SizeA
    ;
        Size = SizeB -> Choice = SizeB
    ).

choose_shape_for_label(Label, ShapeA, ShapeB, Choice) :-
    query_shape_for_label(Label, Shape),
    (
        Shape = ShapeA -> Choice = ShapeA
    ;
        Shape = ShapeB -> Choice = ShapeB
    ).

choose_material_for_label(Label, MaterialA, MaterialB, Choice) :-
    query_material_for_label(Label, Material),
    (
        Material = MaterialA -> Choice = MaterialA
    ;
        Material = MaterialB -> Choice = MaterialB
    ).

choose_attribute_for_label(Label, AttributeA, AttributeB, Choice) :-
    query_attribute_for_label(Label, Attribute),
    (
        Attribute = AttributeA -> Choice = AttributeA
    ;
        Attribute = AttributeB -> Choice = AttributeB
    ).

weather_has_attribute(Attribute) :-
    weather(Attribute).

choose_weather(AttributeA, AttributeB, Choice) :-
    weather(Attribute),
    (
        Attribute = AttributeA -> Choice = AttributeA
    ;
        Attribute = AttributeB -> Choice = AttributeB
    ).

query_activity_for_label(Label, Activity) :-
    best_label_or_single_person(Label, Obj),
    activity(Obj, Activity).

choose_activity_for_label(Label, ActivityA, ActivityB, Choice) :-
    query_activity_for_label(Label, Activity),
    (
        Activity = ActivityA -> Choice = ActivityA
    ;
        Activity = ActivityB -> Choice = ActivityB
    ).

query_label_with_activity(Activity, Label) :-
    activity(Obj, Activity),
    label(Obj, Label),
    !.

relation_choice_answer(left_of, left).
relation_choice_answer(right_of, right).
relation_choice_answer(above, above).
relation_choice_answer(below, below).
relation_choice_answer(behind, behind).
relation_choice_answer(inside, inside).
relation_choice_answer(on, on).
relation_choice_answer(under, under).
relation_choice_answer(near, near).

choose_relation_for_labels(LabelA, RelationA, RelationB, LabelB, Choice) :-
    label_object(LabelA, ObjA),
    label_object(LabelB, ObjB),
    GoalA =.. [RelationA, ObjA, ObjB],
    GoalB =.. [RelationB, ObjA, ObjB],
    (
        call(GoalA) -> relation_choice_answer(RelationA, Choice)
    ;
        call(GoalB) -> relation_choice_answer(RelationB, Choice)
    ).

choose_visible_label(LabelA, LabelB, Choice) :-
    (
        exists_label(LabelA) -> Choice = LabelA
    ;
        exists_label(LabelB) -> Choice = LabelB
    ).

query_place(Place) :-
    place(Place).

place_is(Place) :-
    place(Place).

compare_material(LabelA, Op, LabelB) :-
    query_material_for_label(LabelA, MaterialA),
    query_material_for_label(LabelB, MaterialB),
    (
        Op = same -> MaterialA = MaterialB
    ;
        Op = different -> MaterialA \= MaterialB
    ).

compare_attribute(LabelA, Op, LabelB) :-
    query_attribute_for_label(LabelA, AttributeA),
    query_attribute_for_label(LabelB, AttributeB),
    (
        Op = same -> AttributeA = AttributeB
    ;
        Op = different -> AttributeA \= AttributeB
    ).

choose_color_for_related_label(Label, Relation, AnchorLabel, ColorA, ColorB, Choice) :-
    query_color_for_related_label(Label, Relation, AnchorLabel, Color),
    (
        Color = ColorA -> Choice = ColorA
    ;
        Color = ColorB -> Choice = ColorB
    ).

related_labels(Relation, AnchorLabel, Labels) :-
    findall(
        Label,
        (
            related_object(Relation, AnchorLabel, Obj),
            label(Obj, Label)
        ),
        RawLabels
    ),
    sort(RawLabels, Labels).

related_labels_on_side(Relation, AnchorLabel, SidePredicate, Labels) :-
    first_label_on_side(AnchorLabel, SidePredicate, AnchorObj),
    findall(
        Label,
        (
            Goal =.. [Relation, Obj, AnchorObj],
            call(Goal),
            label(Obj, Label)
        ),
        RawLabels
    ),
    sort(RawLabels, Labels).
