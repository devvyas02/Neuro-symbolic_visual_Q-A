from __future__ import annotations

import re

from src.any_image.perception.config import DEFAULT_OBJECT_PROMPTS
from src.any_image.symbolic.question_normalizer import normalize_question
from src.any_image.symbolic.question_utils import normalize_object_phrase, prompt_variants_for_label

ATTRIBUTE_WORDS = {
    "color",
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "brown",
    "gray",
    "grey",
    "black",
    "white",
    "pink",
    "purple",
    "tan",
    "beige",
    "gold",
    "silver",
    "teal",
    "navy",
    "dark blue",
    "light blue",
    "small",
    "medium",
    "large",
}

SUPPORTED_RELATIONS = {
    "left of",
    "right of",
    "above",
    "below",
    "near",
    "on",
    "under",
    "in front of",
    "behind",
    "inside",
    "in",
    "next to",
    "beside",
    "beneath",
    "underneath",
    "around",
    "on top of",
}
PERSON_TERMS = {
    "person",
    "man",
    "woman",
    "boy",
    "girl",
    "people",
    "athlete",
    "player",
    "batter",
    "catcher",
    "pitcher",
    "skater",
    "skateboarder",
}
GLOBAL_SCENE_TERMS = {"photo", "picture", "image", "scene", "photograph"}
DESCRIPTOR_WORDS = ATTRIBUTE_WORDS | {
    "clear",
    "soft",
    "old",
    "young",
    "adult",
    "closed",
    "cooked",
    "tall",
    "short",
    "long",
    "wide",
    "rectangular",
    "round",
    "square",
    "wood",
    "wooden",
    "metal",
    "plastic",
    "sweet",
    "young",
    "sitting",
    "standing",
    "reading",
    "watching",
    "caucasian",
    "male",
    "female",
    "wet",
    "soccer",
    "leaning",
    "against",
    "top",
    "bottom",
    "mowed",
    "smiling",
    "heavy",
    "huge",
    "happy",
    "bright",
    "shallow",
    "concrete",
    "cloth",
    "plastic",
    "high",
    "clean",
    "dirty",
    "transparent",
    "sleeveless",
    "sleeved",
    "long sleeved",
    "other",
    "wrist",
    "parking",
    "parked",
    "lot",
    "sitting on",
    "standing on",
    "resting on",
    "running",
    "walking",
    "flying",
    "going",
    "through",
    "across",
    "inside",
    "behind",
    "front",
    "before",
    "hanging on",
    "hanging above",
    "hanging from",
    "standing at",
    "standing against",
    "sitting near",
    "standing near",
    "resting near",
}
OPEN_ENDED_CONTEXT_PROMPTS = [
    "person",
    "car",
    "truck",
    "bus",
    "train",
    "bicycle",
    "motorcycle",
    "chair",
    "table",
    "couch",
    "bed",
    "shelf",
    "plant",
    "tree",
    "sign",
    "mirror",
    "lamp",
    "rug",
    "mat",
    "fire hydrant",
    "cell phone",
    "keyboard",
    "monitor",
    "tennis racket",
    "flag",
    "fence",
    "ladder",
    "toy",
    "basket",
    "mud",
    "ground",
    "dirt",
    "vegetable",
    "cabbage",
    "cauliflower",
    "uniform",
    "skirt",
    "coach",
    "athlete",
    "player",
    "skater",
    "skateboarder",
    "gentleman",
    "baseball player",
    "artwork",
    "painting",
    "drink",
    "beverage",
]
ACTIVITY_SURFACE_PROMPTS = [
    "lawn",
    "grass",
    "field",
    "ground",
    "road",
    "street",
    "sidewalk",
    "floor",
    "beach",
    "sand",
    "snow",
]

QUESTION_PATTERNS = [
    re.compile(
        r"^\s*(?:in which part(?: of the (?:photo|picture|image|scene|photograph))?|which part)\s+(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+in)?\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:on which side|which side(?: of the (?:photo|picture|image|scene|photograph))?)\s+(?:is|are)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+on\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:what|who) (?:is|are)\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+(left of|right of|above|below|near|on|under|in front of)\s+of\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:what|who) (?:is|are)\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+(left of|right of|above|below|near|on|under|in front of)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+(?:is|are)?\s*(left of|right of|above|below|near|on|under|in front of)\s+what\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what (?!kind\b|type\b|name\b|item\b|piece\b)([a-z0-9 _-]+)\s+is\s+(?:(?:the|that)\s+)?((?:(?!\b(?:left of|right of|above|below|near|on|under|in front of)\b)[a-z0-9 _-])+?)\s+(left of|right of|above|below|near|on|under|in front of)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*how is (?:the )?(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)\s+that is\s+([a-z0-9 _-]+?)\s+called\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is the name of (?:the )?(?:item|piece|kind|type)?\s*(?:of\s+)?([a-z0-9 _-]+?)\s+that is\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:how does|how do)\s+(?:that|the)\s+([a-z0-9 _-]+?)\s+look(?: like)?,\s+([a-z0-9 _-]+)\s+or\s+(?:maybe\s+)?([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:which|what) color (?:is|are)\s+the\s+([a-z0-9 _-]+?)(?:\s+made of\s+[a-z0-9 _-]+?)?,\s+([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:does|do|is|are)\s+(?:this\s+)?(?:the\s+)?([a-z0-9 _-]+?)\s+(?:look|looks|appear to be|appears to be|seem to be|seems to be|have|has)\s+([a-z0-9 _-]+)\s+and\s+([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:what|which) (?:kind|type|piece|item) of ([a-z0-9 _-]+)\s+is\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what ([a-z0-9 _-]+)\s+is\s+(light brown|dark brown|light gray|dark gray|dark blue|light blue|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver|teal|small|medium|large|rectangular|round|square)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*which ([a-z0-9 _-]+)\s+is\s+(light brown|dark brown|light gray|dark gray|dark blue|light blue|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver|teal|small|medium|large|rectangular|round|square)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what color is the ([a-z0-9 _-]+?),\s*([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*is the ([a-z0-9 _-]+?)\s+([a-z0-9 _-]+)\s+or\s+(?:is it\s+)?([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(
        r"^\s*(?:which side is|which side of the (?:photo|picture|image|scene) is|on which side of the (?:photo|picture|image|scene) is|where in the (?:photo|picture|image|scene) is|in which part is|which part of the (?:photo|picture|image|scene) is)\s+the\s+([a-z0-9 _-]+?)(?:\s+in|\s+on)?,?\s+(?:the\s+)?(left|right|top|bottom)\s+or\s+(?:the\s+)?(left|right|top|bottom)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*where is\s+the\s+([a-z0-9 _-]+?),?\s+(?:in|on)\s+the\s+(left|right|top|bottom)\s+or\s+(?:in|on)\s+the\s+(left|right|top|bottom)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:are|is)\s+the\s+([a-z0-9 _-]+?)\s+(?:in|on)\s+the\s+(bottom|top|left|right)(?: part)?\s+or\s+(?:in|on)\s+the\s+(bottom|top|left|right)(?: of the (?:photo|picture|image|scene))?\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*(?:what is )?(?:the )?total number of ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*(?:what is )?(?:the )?number of ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*how many ([a-z0-9 _-]+)\s+are there\??\s*$", re.I),
    re.compile(r"^\s*how many ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(
        r"^\s*how many ([a-z0-9 _-]+)\s+are\s+(left of|right of|above|below|near)\s+the\s+([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*are there any ([a-z0-9 _-]+)\s+(left of|right of|above|below|near)\s+the\s+([a-z0-9 _-]+)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*are there more ([a-z0-9 _-]+)\s+than\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there fewer ([a-z0-9 _-]+)\s+than\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there (?:the )?same number of ([a-z0-9 _-]+)\s+as\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(
        r"^\s*are there any ([a-z0-9 _-]+)\s+(left of|right of|above|below|near)\s+the\s+([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*are there any ([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$", re.I),
    re.compile(r"^\s*are there any ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*is there any ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*do you see (?:a|an|any)\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*do you see (?!both\b|either\b)([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*do you see both ([a-z0-9 _-]+)\s+and\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there both (?:a|an)?\s*([a-z0-9 _-]+?)\s+and\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*do you see either (?:any )?([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*do you see (?:a|an)?\s*([a-z0-9 _-]+)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there either (?:any )?([a-z0-9 _-]+?)\s+or\s+(?:any )?([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is there either (?:a|an|any)\s+([a-z0-9 _-]+?)\s+or\s+(?:a|an|any)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is there either ([a-z0-9 _-]+?)\s+or\s+(?:a|an|any)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*are there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there ([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*is there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*is there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*is any ([a-z0-9 _-]+?)\s+observable\s*\??\s*$", re.I),
    re.compile(
        r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+)\s+(left of|right of|above|below|near)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$", re.I),
    re.compile(r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*is there (?:a|an)\s+"
        r"(red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|small|medium|large)\s+"
        r"([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*what color is the ([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$", re.I),
    re.compile(r"^\s*which color is the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*(?:what|which) shape is the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*the ([a-z0-9 _-]+?) has (?:what|which) shape\??\s*$", re.I),
    re.compile(r"^\s*what is the color of the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*color of the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what color are the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*which color are the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*who is wearing (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*who is holding (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what is the\s+(person|man|woman|boy|girl)\s+wearing\??\s*$", re.I),
    re.compile(r"^\s*what is the\s+(person|man|woman|boy|girl)\s+holding\??\s*$", re.I),
    re.compile(r"^\s*is the\s+(person|man|woman|boy|girl)\s+wearing (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is the\s+([a-z0-9 _-]+?)\s+wearing (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*does the\s+([a-z0-9 _-]+?)\s+wear (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is the\s+(person|man|woman|boy|girl)\s+holding (?:the|a|an)\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is the\s+([a-z0-9 _-]+?)\s+holding (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*does the\s+([a-z0-9 _-]+?)\s+hold (?:the|a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what size is the ([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$", re.I),
    re.compile(
        r"^\s*what color is the (?:object|thing)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what size is the (?:object|thing)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what color is the ([a-z0-9 _-]+)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what size is the ([a-z0-9 _-]+)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what color is the ([a-z0-9 _-]+)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what size is the ([a-z0-9 _-]+)\s+(above|below|left of|right of|near|on|under)\s+the\s+([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*what color is the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what size is the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*how (?:big|large) is the ([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what is\s+(above|below|near|on|under)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*what is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is ([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*who is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what ([a-z0-9 _-]+)\s+is\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is the (?:name of the |item of |piece of )?([a-z0-9 _-]+?)\s+(left of|right of|above|below|near|on|under|in front of)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is the ([a-z0-9 _-]+?)\s+that is\s+(left of|right of|above|below|near|on|under|in front of)\s+the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what (?:kind|type|name) of (?:the )?(?:piece of )?([a-z0-9 _-]+)\s+is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near|left of|right of|above|below|near|on|under|in front of)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what (?!is\b)([a-z0-9 _-]+)\s+is\s+(?:running|walking|standing|sitting|flying|going)\s+(?:across|through|on|in|inside|over|under)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*what is this,?\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*are these,?\s+(?:a|an)?\s*([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what ([a-z0-9 _-]+)\s+is (?:it|this)\??\s*$", re.I),
    re.compile(r"^\s*what is (?:the\s+)?([a-z0-9 _-]+?)\s+called\??\s*$", re.I),
    re.compile(r"^\s*what(?:'s| is)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+made of\??\s*$", re.I),
    re.compile(r"^\s*(?:which|what) (?:type of )?material (?:was used to make|is|are|makes up)\s+(?:the\s+)?([a-z0-9 _-]+?)(?:\s+that\s+looks\s+[a-z0-9 _-]+)?\??\s*$", re.I),
    re.compile(r"^\s*what (?:is|are|does|do)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(?:holding|hold|wearing|wear)\??\s*$", re.I),
    re.compile(r"^\s*what is (?:located\s+)?(?:on|above)\s+(?:top of\s+)?(?:the\s+)?([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*who is\s+(?:running|walking|standing|sitting|flying|going)\s+(?:across|through|on|in|inside|over|under)\s+(?:the\s+)?([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:the\s+)?([a-z0-9 _-]+?)\s+(?:is\s+)?(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\s+what\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*where is\s+(?:the\s+)?([a-z0-9 _-]+?)\s+(sitting on|standing on|resting on|hanging on|hanging above|hanging from|standing at|standing against|sitting near|standing near|resting near)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is\s+(above|below|near|on|under)\s+the\s+([a-z0-9 _-]+)\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*what is in front of the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what is the ([a-z0-9 _-]+?)\s+(on|under|above|below|near)\??\s*$", re.I),
    re.compile(r"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+(above|below|left of|right of|near)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*which (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+(above|below|left of|right of|near)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what ([a-z0-9 _-]+)\s+is\s+(above|below|left of|right of|near|on|under|in front of)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what items of ([a-z0-9 _-]+)\s+are\s+(above|below|left of|right of|near|on|under|in front of)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what ([a-z0-9 _-]+)\s+are\s+(above|below|left of|right of|near|on|under|in front of)\s+the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*what (?:kind|type) of ([a-z0-9 _-]+)\s+is\s+on the\s+(left|right|top|bottom|center|middle)\??\s*$", re.I),
    re.compile(
        r"^\s*on which side of the (photo|picture|image|scene)\s+is the\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*(?:which side|on which side)\s+are\s+the\s+([a-z0-9 _-]+?)\s+on\??\s*$", re.I),
    re.compile(r"^\s*on which side is the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*which side of the (photo|picture|image|scene)\s+is the\s+([a-z0-9 _-]+?)\s+on\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*which side is the\s+([a-z0-9 _-]+?)\s+on\??\s*$", re.I),
    re.compile(r"^\s*where is the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*is the color of the ([a-z0-9 _-]+?)\s+"
        r"(light brown|dark brown|light gray|dark gray|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?) on the (right|left)(?: side)?\s+or\s+on the (right|left)(?: side)?(?: of the (?:photo|picture|image|scene))?\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*is the color of the ([a-z0-9 _-]+?)\s+the same as the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*is the color of the ([a-z0-9 _-]+?)\s+different than the color of the\s+([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?)\s+"
        r"(light brown|dark brown|light gray|dark gray|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver|small|medium|large)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?)\s+on the\s+(left|right|top|bottom|center|middle)(?: side)?(?: of the (?:photo|picture|image|scene))?\s*\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:is|are)\s+(?:(?:the|a|an)\s+)?([a-z0-9 _-]+?) (left of|right of|above|below|near|on|under|in front of|next to|beside|beneath|underneath|around) (?:(?:the|a|an)\s+)?([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*what is (above|below|left of|right of|near) the ([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
]

PRIORITY_QUESTION_PATTERNS = [
    re.compile(
        r"^\s*what color is (?:the\s+)?([a-z0-9 _-]+?)\s+that (?:the\s+)?([a-z0-9 _-]+?)\s+is\s+(?:to\s+the\s+)?(left of|right of|above|below|behind|inside|in|near|on|under|in front of)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*does (?:the\s+)?([a-z0-9 _-]+?)\s+(left of|right of|above|below|behind|inside|in|near|on|under|in front of)\s+(?:the\s+)?([a-z0-9 _-]+?)\s+have\s+[a-z0-9 _-]+?\s+color\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*which tone is (?:the\s+)?([a-z0-9 _-]+?),\s*(light|dark)\s+or\s+(light|dark)\??\s*$", re.I),
    re.compile(r"^\s*how\s+(wide|narrow)\s+(?:is|are|do you think is)\s+(?:that|the)?\s*([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(
        r"^\s*(?:is\s+)?the ([a-z0-9 _-]+)\s+(left of|right of|above|below|near|on|under|in front of|next to|beside|beneath|underneath|around)\s+(?:(?:the|a|an)\s+)?([a-z0-9 _-]+?)\s+has (?:what|which) shape\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?!.*\bor\s+on\b)(?!.*\b(?:wearing|holding|carrying|covered by)\b)(?:is|are)\s+(?:(?:the|a|an)\s+)?([a-z0-9 _-]+?)\s+(?:left of|right of|above|below|near|on|under|in front of|next to|beside|beneath|underneath|around)\s+(?:(?:the|a|an)\s+)?([a-z0-9 _-]+?)\s+on the\s+(?:left|right|top|bottom|center|middle)(?: side)?(?: of the (?:photo|picture|image|scene))?\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?)\s+(?:left of|right of|above|below|near|on|under|in front of)\s+the\s+[a-z0-9 _-]+?\s+(?:wearing|holding|carrying|covered by)\s+(?:an|the|a)?\s*([a-z0-9 _-]+?)(?:\s+on the\s+(?:left|right|top|bottom|center|middle)(?: side)?(?: of the (?:photo|picture|image|scene))?)?\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?)\s+(?:wearing|holding|carrying|covered by)\s+(?:an|the|a)?\s*([a-z0-9 _-]+?)(?:\s+on the\s+(?:left|right|top|bottom|center|middle)(?: side)?(?: of the (?:photo|picture|image|scene))?)?\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*(?:are there any|is there any|do you see any)\s+"
        r"(red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan)\s+"
        r"([a-z0-9 _-]+?)\s+or\s+([a-z0-9 _-]+?)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+)\s+(left of|right of|above|below|near|on|under)\s+the\s+([a-z0-9 _-]+?)\s+"
        r"(red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan)\s+or\s+"
        r"(red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan)\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*are there either (?:any )?([a-z0-9 _-]+?)\s+or\s+(?:any )?([a-z0-9 _-]+?)\??\s*$", re.I),
    re.compile(r"^\s*do you see (?:a|an)?\s*([a-z0-9 _-]+)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(
        r"^\s*is there (?:a|an)\s+([a-z0-9 _-]+?)\s+or\s+(?:a|an)?\s*([a-z0-9 _-]+?)(?:\s+in\s+(?:the|this)\s+(?:photo|picture|image|scene|photograph))?\??\s*$",
        re.I,
    ),
    re.compile(r"^\s*are there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*are there ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(r"^\s*is there any ([a-z0-9 _-]+)\s+or\s+([a-z0-9 _-]+)\??\s*$", re.I),
    re.compile(
        r"^\s*is the color of the ([a-z0-9 _-]+?)\s+"
        r"(red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan)\??\s*$",
        re.I,
    ),
    re.compile(
        r"^\s*is the ([a-z0-9 _-]+?) on the (right|left)(?: side)?\s+or\s+on the (right|left)(?: side)?(?: of the (?:photo|picture|image|scene))?\s*\??\s*$",
        re.I,
    ),
]

def _to_prompt_label(group: str) -> str:
    group = group.strip().lower()
    if not group:
        return ""
    if group in ATTRIBUTE_WORDS or normalize_object_phrase(group) in ATTRIBUTE_WORDS:
        return ""
    if group in {"to the left", "to the right", "left of", "right of"}:
        return ""
    group = re.sub(r"\bsnow\s+shoe\b", "shoe", group).strip()
    group = re.sub(r"\bframed\s+picture\b", "picture frame", group).strip()
    group = re.sub(r"\bcalled\b", "", group).strip()
    group = re.sub(r"^(?:in\s+)?front\s+", "", group).strip()
    group = re.sub(r"^before\s+", "", group).strip()
    group = re.sub(r"\b(?:running|walking|standing|sitting|flying|going)\s+(?:across|through|on|in|inside|over|under)\b.*$", "", group).strip()
    group = re.sub(r"\b(?:item|piece|kind|type|name)\s+of\s+", "", group).strip()
    group = re.sub(r"\b(?:item|piece|kind|type|name)\s*$", "", group).strip()
    group = re.sub(r"\bholding onto\b", "holding", group).strip()
    group = re.sub(r"\bhold onto\b", "hold", group).strip()
    group = re.sub(r"\bcarrying\b", "holding", group).strip()
    group = re.sub(r"\bleaning\s+against\b.*$", "", group).strip()
    group = re.sub(r"\bwatching\b.*$", "", group).strip()
    group = re.sub(r"\blook(?:s)?\b.*$", "", group).strip()
    group = re.sub(r"\bhanging\b", "", group).strip()
    group = re.sub(r"\bworn\b", "", group).strip()
    group = re.sub(r"\s+(?:the\s+)?(?:person|man|woman|boy|girl)\s+(?:is\s+)?(?:using|riding)\b.*$", "", group).strip()
    group = re.sub(r"\bcovered\s+by\b.*$", "", group).strip()
    group = re.sub(
        r"\s+in\s+the\s+(?:parking\s+lot|background|foreground|field|street|road|grass|snow|sand|water|sky)\b.*$",
        "",
        group,
    ).strip()
    group = re.sub(
        r"\s+the\s+[a-z0-9 _-]+\s+is\s+(?:on|under|above|below|near|left of|right of)\b.*$",
        "",
        group,
    ).strip()
    group = re.sub(r"\s+(?:person|man|woman|boy|girl)\s+(?:is\s+)?wearing\s*$", "", group).strip()
    group = re.sub(r"\bon top of\b", "on", group).strip()
    group = re.sub(r"\s+(?:called|named)\s*$", "", group).strip()
    group = re.sub(r"\bunderneath\b", "under", group).strip()
    group = re.sub(r"\bnext to\b", "near", group).strip()
    group = re.sub(
        r"\bon the (left|right|top|bottom|center|middle) of the (?:scene|photo|image|picture|photograph)\b",
        r"on the \1",
        group,
    ).strip()
    group = re.sub(r"\b(in|on)\s+this\s+(scene|photo|image|picture|photograph)\b.*$", "", group).strip()
    group = re.sub(r"\bon\s+the\s+(right|left)\s+of\s+the\s+(photo|picture|image|photograph)\b.*$", "", group).strip()
    group = re.sub(r"\bmade(?:\s+of)?\s+[a-z0-9 _-]+\s*$", "", group).strip()
    group = re.sub(r"\bthat\s+(is|are)\b.*$", "", group).strip()
    group = re.sub(r"\bthat\b.*$", "", group).strip()
    words = [word for word in group.split() if word not in {"both", "either"}]
    if not words:
        return ""
    if words[0] in {"object", "thing"} and len(words) > 1:
        words = words[1:]
    if words and words[0] == "color" and len(words) > 1:
        words = words[1:]
    if words and words[-1] in {"and", "or"}:
        words = words[:-1]
    while len(words) > 1 and words[-1] in DESCRIPTOR_WORDS:
        words = words[:-1]
    if words and words[0] in ATTRIBUTE_WORDS and len(words) > 1:
        words = words[1:]
    while len(words) > 1 and words[0] in DESCRIPTOR_WORDS:
        words = words[1:]
    if not words:
        return ""
    return normalize_object_phrase(" ".join(words)).replace("_", " ")


def _attribute_qualified_prompts(group: str) -> list[str]:
    cleaned = " ".join(group.strip().lower().split())
    if not cleaned:
        return []
    color_match = re.match(
        r"^(light brown|dark brown|light gray|dark gray|dark blue|light blue|red|green|blue|yellow|orange|brown|gray|grey|black|white|pink|purple|tan|beige|gold|silver|teal|navy)\s+(.+)$",
        cleaned,
        re.I,
    )
    if not color_match:
        return []
    color = color_match.group(1).lower().replace("grey", "gray")
    label = color_match.group(2).strip()
    if not label:
        return []
    base = normalize_object_phrase(label).replace("_", " ")
    prompts = [f"{color} {label}"]
    if base and base != label:
        prompts.append(f"{color} {base}")
    return prompts


def _add_prompt_label(prompts: list[str], group: str) -> None:
    prompt = _to_prompt_label(group)
    if not prompt or prompt in GLOBAL_SCENE_TERMS:
        return
    for qualified in _attribute_qualified_prompts(group):
        if qualified and qualified not in prompts:
            prompts.append(qualified)
    for variant in prompt_variants_for_label(prompt):
        if variant and variant not in prompts:
            prompts.append(variant)
    normalized = normalize_object_phrase(group)
    if normalized in PERSON_TERMS:
        for variant in ("person", "man", "woman", "boy", "girl"):
            if variant not in prompts:
                prompts.append(variant)


def _add_object_pair_prompts(prompts: list[str], phrase: str) -> bool:
    phrase = " ".join(phrase.strip().split()).lower()
    match = re.match(
        r"^(.+?)\s+(?:left of|right of|above|below|behind|inside|in|near|on|under|in front of|next to|beside|beneath|underneath|around)\s+(?:(?:the|a|an)\s+)?(.+?)$",
        phrase,
    )
    if not match:
        return False
    left = _to_prompt_label(match.group(1))
    right = _to_prompt_label(match.group(2))
    if not left or not right:
        return False
    if right in {"left", "right", "top", "bottom"}:
        return False
    if left.replace("_", " ") in {"object", "thing"}:
        return False
    if right.replace("_", " ") in SUPPORTED_RELATIONS:
        return False
    _add_prompt_label(prompts, left)
    if right not in GLOBAL_SCENE_TERMS:
        _add_prompt_label(prompts, right)
    return True


def prompts_from_question(question: str) -> list[str]:
    normalized = " ".join(normalize_question(question).canonical.strip().split())
    normalized = re.sub(r"^\s*is the (what|which)\b", r"\1", normalized, flags=re.I)
    normalized = re.sub(
        r"^\s*what color is the does the ([a-z0-9 _-]+?) have ([a-z0-9 _-]+?)\??\s*$",
        r"does the \1 have \2 color?",
        normalized,
        flags=re.I,
    )
    normalized = re.sub(r"\bhe\b", "man", normalized, flags=re.I)
    normalized = re.sub(r"\bshe\b", "woman", normalized, flags=re.I)
    normalized = re.sub(r"\bthat\s+looks\s+(?:not\s+)?[a-z0-9_-]+\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bthat\s+look\s+(?:not\s+)?[a-z0-9_-]+\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bholding onto\b", "holding", normalized, flags=re.I)
    normalized = re.sub(r"\bhold onto\b", "hold", normalized, flags=re.I)
    normalized = re.sub(r"\bcarrying\b", "holding", normalized, flags=re.I)
    normalized = re.sub(r"\bbefore\b", "in front of", normalized, flags=re.I)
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
    normalized = re.sub(r"\bmade(?:\s+of)?\s+[a-z0-9 _-]+?\s+(?=look|looks|appear|appears|seem|seems)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bmade(?:\s+of)?\s+[a-z0-9 _-]+?\s+(?=[a-z0-9 _-]+\s+or\b)", "", normalized, flags=re.I)
    normalized = re.sub(
        r"\bon the (left|right|top|bottom|center|middle) of the (scene|photo|image|picture|photograph)\b",
        r"on the \1",
        normalized,
        flags=re.I,
    )
    normalized = re.sub(r"\bto the (left of|right of)\b", r"\1", normalized, flags=re.I)
    normalized = re.sub(r"\bnext to\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bbeside\b", "near", normalized, flags=re.I)
    normalized = re.sub(r"\bin the middle of the (image|photo|picture|scene)\b", "on the middle", normalized, flags=re.I)
    normalized = re.sub(r"\bin the center of the (image|photo|picture|scene)\b", "on the center", normalized, flags=re.I)
    normalized = re.sub(r"\bin this (image|photo|picture|scene|photograph)\b", "", normalized, flags=re.I)
    normalized = re.sub(r"\bin the (image|photo|picture|scene|photograph)\b", "", normalized, flags=re.I)
    prompts: list[str] = []

    for pattern in PRIORITY_QUESTION_PATTERNS + QUESTION_PATTERNS:
        match = pattern.match(normalized)
        if not match:
            continue
        groups = match.groups()
        for group in groups:
            group = group.strip().lower()
            if group in {
                *SUPPORTED_RELATIONS,
                "left",
                "right",
                "top",
                "bottom",
                "center",
                "middle",
                *GLOBAL_SCENE_TERMS,
            }:
                continue
            if group in DESCRIPTOR_WORDS:
                continue
            if _add_object_pair_prompts(prompts, group):
                continue
            _add_prompt_label(prompts, group)
        break

    if not prompts:
        return list(DEFAULT_OBJECT_PROMPTS)
    lowered = normalized.lower()
    if lowered.startswith("what is ") or lowered.startswith("who is "):
        for prompt in OPEN_ENDED_CONTEXT_PROMPTS:
            if prompt not in prompts:
                prompts.append(prompt)
    if lowered.startswith("where is ") and re.search(r"\b(?:running|walking|standing|sitting|resting)\b", lowered):
        for prompt in ACTIVITY_SURFACE_PROMPTS:
            if prompt not in prompts:
                prompts.append(prompt)
    return prompts
