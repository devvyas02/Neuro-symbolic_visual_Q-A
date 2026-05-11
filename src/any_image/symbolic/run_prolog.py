from __future__ import annotations

import subprocess
import tempfile
import re
from pathlib import Path

from src.any_image.symbolic.facts_writer import write_facts_file
from src.any_image.symbolic.query_parser import ParsedQuery, parse_question
from src.any_image.symbolic.scene_fallback import fallback_answer


RULES_PATH = Path("src/any_image/symbolic/rules_any.pl")


def _build_goal(parsed: ParsedQuery) -> str:
    if parsed.answer_kind == "count":
        return f"(({parsed.query}) -> writeln(N) ; writeln(unknown))"
    if parsed.answer_kind == "symbol":
        variables = re.findall(r"\b[A-Z][A-Za-z0-9_]*\b", parsed.query)
        variable = variables[-1] if variables else "unknown"
        return f"(({parsed.query}) -> writeln({variable}) ; writeln(unknown))"
    if parsed.answer_kind == "list":
        return f"(({parsed.query}) -> writeln(Labels) ; writeln([]))"
    if parsed.answer_kind == "boolean":
        return f"(({parsed.query}) -> writeln(yes) ; writeln(no))"
    raise ValueError(f"Unsupported answer kind: {parsed.answer_kind}")


def _format_answer(raw_answer: str) -> str:
    if raw_answer == "[]":
        return "No matching object found"
    if raw_answer == "unknown":
        return "Unknown"
    if raw_answer.startswith("[") and raw_answer.endswith("]"):
        items = [item.strip() for item in raw_answer[1:-1].split(",") if item.strip()]
        if not items:
            return "No matching object found"
        pretty_items = [item.replace("_", " ") for item in items]
        if len(pretty_items) == 1:
            return pretty_items[0]
        return ", ".join(pretty_items)
    return raw_answer.replace("_", " ")


def answer_question(scene_graph, question: str) -> str:
    parsed = parse_question(question)

    with tempfile.TemporaryDirectory() as tmpdir:
        facts_path = Path(tmpdir) / "facts_any.pl"
        write_facts_file(scene_graph, facts_path)
        goal = _build_goal(parsed)
        command = [
            "swipl",
            "-q",
            "-s",
            str(RULES_PATH),
            "-s",
            str(facts_path),
            "-g",
            goal,
            "-t",
            "halt",
        ]
        proc = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
        )

    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "swipl failed")

    raw_answer = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
    answer = _format_answer(raw_answer)
    return fallback_answer(scene_graph, question, answer)
