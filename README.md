# Neuro-Symbolic Visual Q/A

This repository contains a neuro-symbolic visual question answering system for real images. It combines neural perception with symbolic reasoning: open-vocabulary detection extracts objects from an image, scene graph construction turns those objects into structured facts, and Prolog-style reasoning answers natural-language visual questions.

The system was developed from a CLEVR-inspired symbolic reasoning foundation and extended into an any-image pipeline for GQA-style visual question answering. The main goal is interpretability: the application exposes detected objects, attributes, relations, generated facts, reasoning traces, and the final answer.

## What the System Does

- Accepts an image and a natural-language visual question.
- Builds question-guided prompts for object detection.
- Uses GroundingDINO for open-vocabulary object detection.
- Optionally supports SAM2 segmentation when available.
- Extracts visual attributes such as color, size, material, and state.
- Builds a scene graph with objects, relations, activities, and metadata.
- Converts the scene graph into Prolog-style symbolic facts.
- Parses supported questions into symbolic queries.
- Runs SWI-Prolog reasoning and targeted scene fallback logic.
- Displays the answer, overlay image, object inventory, facts, and trace in a web UI.

## Repository Layout

```text
.
├── data/
│   └── .gitkeep
├── src/
│   └── any_image/
│       ├── eval/          # Benchmark and GQA support audit tools
│       ├── interface/     # Custom web UI server
│       ├── perception/    # Detection, prompt building, attributes, scene graph
│       ├── symbolic/      # Query parser, facts writer, Prolog runner, rules
│       └── run_any_image.py
├── tests/                 # Focused regression tests for the any-image system
├── requirements.txt
└── README.md
```

Datasets, model weights, reports, slide decks, generated overlays, caches, and environment files are intentionally excluded from the repository.

## Requirements

Python 3.10+ is recommended.

System dependency:

- SWI-Prolog, available as `swipl`

Python dependencies are listed in `requirements.txt`. The perception stack uses Hugging Face model loading for GroundingDINO. By default, the code uses local model cache only:

```bash
ANY_IMAGE_LOCAL_FILES_ONLY=1
```

If the model is not already cached and network access is available, set:

```bash
export ANY_IMAGE_LOCAL_FILES_ONLY=0
```

## Setup

```bash
cd neurosymbolicvqasys
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install SWI-Prolog separately if needed. On macOS with Homebrew:

```bash
brew install swi-prolog
```

Verify that Prolog is available:

```bash
swipl --version
```

## Run the Web Interface

```bash
python -m src.any_image.interface.app_web --host 127.0.0.1 --port 7860
```

Then open:

```text
http://127.0.0.1:7860/
```

The interface lets you upload an image, ask a question, run the pipeline, and inspect the final answer, detection overlay, object inventory, facts, and reasoning trace.

## Run from the Command Line

```bash
python -m src.any_image.run_any_image /path/to/image.jpg "Which side of the image is the cup on?" --overlay-out /tmp/overlay.png --show-facts
```

## Run Tests

```bash
python -m pytest -q tests
```

These tests focus on question parsing, GQA routing, symbolic intent handling, and scene relationship reasoning.

## GQA Evaluation Utilities

The repository does not include the GQA dataset. Place local datasets under `data/` or pass absolute paths.

Support audit:

```bash
python -m src.any_image.eval.audit_gqa_coverage data/gqa/testdev_balanced_questions.json --out /tmp/gqa_support_audit.json
```

Random GQA benchmark checkpoint:

```bash
python -m src.any_image.eval.run_gqa_benchmark data/gqa/testdev_balanced_questions.json data/gqa/images --report-out /tmp/gqa_25_random.json
```

Run a JSON manifest benchmark:

```bash
python -m src.any_image.eval.run_benchmark src/any_image/eval/sample_benchmark.json --report-out /tmp/any_image_report.json
```

## Supported Question Families

The system supports broad GQA-style question routing, including:

- object counting
- object existence
- either/or and both/and existence questions
- color lookup and color choice questions
- size questions
- material questions
- shape, state, and attribute questions
- left, right, top, and bottom position questions
- spatial relation verification
- relation choice questions
- category, kind, type, and name questions
- same/different attribute comparisons
- person, role, and activity questions
- wearing and holding questions
- support-surface questions, such as what an object is on
- place and weather questions
- embedded relation questions

Symbolic support coverage and answer accuracy are different. The parser and fallback layers can route many GQA-style questions, but real-image answer quality depends heavily on detection, attributes, and relation grounding.

## Configuration

Useful environment variables:

```bash
export ANY_IMAGE_GDINO_MODEL_ID=IDEA-Research/grounding-dino-tiny
export ANY_IMAGE_SAM2_MODEL_ID=facebook/sam2.1-hiera-tiny
export ANY_IMAGE_USE_SAM2=0
export ANY_IMAGE_LOCAL_FILES_ONLY=1
export ANY_IMAGE_BOX_THRESHOLD=0.30
export ANY_IMAGE_TEXT_THRESHOLD=0.25
export ANY_IMAGE_MAX_DETECTIONS=64
export ANY_IMAGE_FOCUSED_PROMPT_LIMIT=64
```

SAM2 is optional. If it is not installed or configured, the system can still run using bounding-box based perception.

## Notes for GitHub Use

- Do not commit `.env` files, datasets, model weights, generated benchmark reports, overlays, or local virtual environments.
- Keep large image datasets outside Git and document their expected paths.
- If publishing demo screenshots, place only selected small assets under a dedicated docs or examples folder.
