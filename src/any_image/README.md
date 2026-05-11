# Any-Image Neuro-Symbolic QA

This is a new parallel project inside the repo. It does not replace the CLEVR pipeline.

Planned runtime flow:

1. `Grounding DINO` detects open-vocabulary objects from image + prompt list.
2. `SAM 2` optionally refines object masks.
3. Attribute extraction computes color, relative size, and geometry.
4. A scene graph is converted into Prolog facts.
5. A constrained question parser maps supported natural-language questions into Prolog goals.
6. `swipl` executes the symbolic query and returns the answer.

Current scope:

- Supported questions:
  - `How many dogs are there?`
  - `Are there any dogs?`
  - `Are there more cars than buses?`
  - `Are there fewer chairs than tables?`
  - `Are there the same number of dogs as cats?`
  - `Is there a person?`
  - `What color is the car?`
  - `Is the car red?`
  - `Is the dog left of the person?`
  - `What size is the chair?`
  - `What is above the table?`
- The old CLEVR code under `src/perception`, `src/program`, and `src/symbolic` is unchanged.

Suggested first run:

```bash
source ~/venvs/neurosymqa/bin/activate
cd /Users/devvyas16/Documents/CPSC597PROJECT
python -m src.any_image.eval.eval_manual /path/to/image.jpg "How many dogs are there?" --overlay-out /tmp/any_image_overlay.png
```

Custom web UI:

```bash
python -m src.any_image.interface.app_web --host 127.0.0.1 --port 7860
```

Benchmark runs:

```bash
python -m src.any_image.eval.run_benchmark src/any_image/eval/sample_benchmark.json
```

GQA manifest builder:

```bash
python -m src.any_image.eval.build_gqa_manifest /path/to/gqa_questions.json /path/to/gqa_images --out /tmp/gqa_manifest.json --limit 200
```

Direct GQA evaluation once the dataset is local:

```bash
python -m src.any_image.eval.run_gqa_benchmark /path/to/gqa_questions.json /path/to/gqa_images --limit 200 --report-out /tmp/gqa_report.json
```
