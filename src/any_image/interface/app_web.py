from __future__ import annotations

import argparse
import base64
import warnings

warnings.filterwarnings("ignore", message="'cgi' is deprecated.*", category=DeprecationWarning)
import cgi
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
from pathlib import Path
import socketserver
import tempfile
from threading import Lock
from time import perf_counter
from urllib.parse import parse_qs, urlparse

from PIL import Image

from src.any_image.perception.build_scene_graph import AnyImageSceneParser
from src.any_image.perception.prompt_builder import prompts_from_question
from src.any_image.perception.visualize import render_scene_overlay
from src.any_image.symbolic.facts_writer import scene_graph_to_facts
from src.any_image.symbolic.question_intent import UnsupportedQuestionIntent, require_supported_question
from src.any_image.symbolic.run_prolog import answer_question


ROOT = Path(__file__).resolve().parents[3]
MAX_SUMMARY_OBJECTS = 14
MAX_INVENTORY_OBJECTS = 24
MAX_FACT_LINES = 260
MAX_TRACE_LINES = 28
MAX_TEXT_CHARS = 20000
EXAMPLES = [
    {
        "path": "data/clevr/CLEVR_v1.0/images/train/CLEVR_train_000000.png",
        "question": "How many cubes are there?",
        "prompts": "",
        "label": "Count objects",
    },
    {
        "path": "data/clevr/CLEVR_v1.0/images/train/CLEVR_train_000000.png",
        "question": "What is above the table?",
        "prompts": "",
        "label": "Relation query",
    },
    {
        "path": "data/clevr/CLEVR_v1.0/images/train/CLEVR_train_000000.png",
        "question": "Is there a sphere?",
        "prompts": "",
        "label": "Existence check",
    },
]

_PARSER: AnyImageSceneParser | None = None
_PARSER_LOCK = Lock()


def _get_parser() -> AnyImageSceneParser:
    global _PARSER
    if _PARSER is None:
        with _PARSER_LOCK:
            if _PARSER is None:
                _PARSER = AnyImageSceneParser()
    return _PARSER


def _truncate_text(text: str, max_lines: int, max_chars: int = MAX_TEXT_CHARS) -> str:
    lines = text.splitlines()
    clipped = lines[:max_lines]
    if len(lines) > max_lines:
        clipped.append(f"... {len(lines) - max_lines} more lines omitted")
    joined = "\n".join(clipped)
    if len(joined) > max_chars:
        joined = joined[: max_chars - 32] + "\n... output truncated for UI stability"
    return joined


def _field_value(form: cgi.FieldStorage, name: str, default: str = "") -> str:
    field = form[name] if name in form else None
    if field is None or isinstance(field, list):
        return default
    value = field.value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _field_bool(form: cgi.FieldStorage, name: str, default: bool = False) -> bool:
    value = _field_value(form, name, "true" if default else "false").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _field_int(form: cgi.FieldStorage, name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(_field_value(form, name, str(default)))
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _safe_repo_path(raw_path: str) -> Path:
    candidate = (ROOT / raw_path).resolve()
    if ROOT not in candidate.parents and candidate != ROOT:
        raise ValueError("Example path must stay inside the project.")
    if not candidate.exists() or not candidate.is_file():
        raise ValueError(f"Example image not found: {raw_path}")
    return candidate


def _image_from_request(form: cgi.FieldStorage) -> tuple[Path, bool]:
    upload = form["image"] if "image" in form else None
    if upload is not None and not isinstance(upload, list) and getattr(upload, "file", None):
        data = upload.file.read()
        if data:
            suffix = Path(getattr(upload, "filename", "") or "upload.png").suffix or ".png"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
                tmp.write(data)
                return Path(tmp.name), True

    example_path = _field_value(form, "example_path").strip()
    if example_path:
        return _safe_repo_path(example_path), False
    raise ValueError("Upload an image or choose an example.")


def _resolve_prompts(question: str, prompts_raw: str, use_auto_prompts: bool) -> list[str]:
    custom = [part.strip() for part in prompts_raw.split(",") if part.strip()]
    if custom:
        return custom
    if use_auto_prompts:
        return prompts_from_question(question)
    return []


def _format_summary(scene_graph, max_objects: int) -> str:
    lines = [
        f"source={scene_graph.metadata.get('source')}",
        f"image_size={scene_graph.image_size}",
        f"objects={len(scene_graph.objects)}",
        f"sam2_enabled={scene_graph.metadata.get('sam2_enabled')}",
        f"broad_prompts={', '.join(scene_graph.metadata.get('broad_prompts', []))}",
        f"focused_prompts={', '.join(scene_graph.metadata.get('focused_prompts', []))}",
    ]
    for det in scene_graph.objects[:max_objects]:
        x1, y1, x2, y2 = [round(v, 1) for v in det.bbox]
        lines.append(
            f"{det.object_id}: label={det.label} color={det.attributes.get('color')} "
            f"size={det.attributes.get('size')} score={det.score:.3f} "
            f"bbox=({x1}, {y1}, {x2}, {y2})"
        )
    if len(scene_graph.objects) > max_objects:
        lines.append(f"... {len(scene_graph.objects) - max_objects} more objects omitted")
    return "\n".join(lines)


def _format_inventory(scene_graph, max_objects: int) -> str:
    if not scene_graph.objects:
        return "No detections were extracted."
    header = "id    label           color    size    score   center"
    rows = [header, "-" * len(header)]
    for det in scene_graph.objects[:max_objects]:
        rows.append(
            f"{det.object_id:<5} {det.label[:14]:<14} "
            f"{str(det.attributes.get('color', 'unknown'))[:8]:<8} "
            f"{str(det.attributes.get('size', 'unknown'))[:7]:<7} "
            f"{det.score:>5.2f}   "
            f"({int(det.center[0])}, {int(det.center[1])})"
        )
    if len(scene_graph.objects) > max_objects:
        rows.append(f"... {len(scene_graph.objects) - max_objects} more objects omitted")
    return "\n".join(rows)


def _format_facts_preview(scene_graph) -> str:
    facts = scene_graph_to_facts(scene_graph)
    relation_count = sum(len(neighbors) for adjacency in scene_graph.relationships.values() for neighbors in adjacency)
    header = [
        f"fact_count={len(facts)}",
        f"object_count={len(scene_graph.objects)}",
        f"relation_edge_count={relation_count}",
        "",
    ]
    return _truncate_text("\n".join(header + facts), MAX_FACT_LINES)


def _format_reasoning_trace(question: str, prompts: list[str], scene_graph, answer: str) -> str:
    intent = require_supported_question(question)
    query_line = intent.parsed_query if intent.parsed_query else "n/a"
    relation_names = ", ".join(name for name, edges in scene_graph.relationships.items() if any(edges))
    text = "\n".join(
        [
            f"question={intent.original_question}",
            f"canonical_question={intent.canonical_question}",
            f"normalization={intent.normalization_reason}",
            f"intent={intent.intent}",
            f"route={intent.route.value}",
            f"answer_kind={intent.answer_kind}",
            f"parsed_query={query_line}",
            f"resolved_prompts={', '.join(prompts)}",
            f"objects_detected={len(scene_graph.objects)}",
            f"active_relations={relation_names or 'none'}",
            f"final_answer={answer}",
        ]
    )
    return _truncate_text(text, MAX_TRACE_LINES)


def _image_to_data_url(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _object_cards(scene_graph, max_objects: int) -> list[dict[str, object]]:
    cards = []
    for det in scene_graph.objects[:max_objects]:
        cards.append(
            {
                "id": det.object_id,
                "label": det.label,
                "score": round(det.score, 3),
                "color": det.attributes.get("color", "unknown"),
                "size": det.attributes.get("size", "unknown"),
                "center": [round(det.center[0], 1), round(det.center[1], 1)],
                "bbox": [round(value, 1) for value in det.bbox],
            }
        )
    return cards


def _run_pipeline(form: cgi.FieldStorage) -> dict[str, object]:
    question = _field_value(form, "question").strip()
    prompts_raw = _field_value(form, "prompts")
    use_auto_prompts = _field_bool(form, "use_auto_prompts", True)
    include_facts = _field_bool(form, "include_facts", True)
    max_objects = _field_int(form, "max_objects", MAX_INVENTORY_OBJECTS, 4, 80)

    if not question:
        raise ValueError("Enter a question.")
    intent = require_supported_question(question)

    image_path, cleanup_temp = _image_from_request(form)
    prompts = _resolve_prompts(intent.canonical_question, prompts_raw, use_auto_prompts)
    started_at = perf_counter()

    try:
        parse_started = perf_counter()
        scene_graph = _get_parser().parse(image_path, prompts=prompts)
        parse_time = perf_counter() - parse_started

        reason_started = perf_counter()
        answer = answer_question(scene_graph, intent.canonical_question)
        reason_time = perf_counter() - reason_started
        total_time = perf_counter() - started_at
        overlay = render_scene_overlay(scene_graph)
        summary = _truncate_text(_format_summary(scene_graph, max(MAX_SUMMARY_OBJECTS, max_objects)), max_objects + 12)
        summary = _truncate_text(
            summary
            + "\n"
            + "\n".join(
                [
                    f"timing_total_s={total_time:.3f}",
                    f"timing_parse_s={parse_time:.3f}",
                    f"timing_reason_s={reason_time:.3f}",
                ]
            ),
            max_objects + 16,
        )

        return {
            "ok": True,
            "answer": answer,
            "status": "complete",
            "overlay": _image_to_data_url(overlay),
            "inventory": _format_inventory(scene_graph, max_objects),
            "summary": summary,
            "facts": _format_facts_preview(scene_graph) if include_facts else "Facts preview disabled for this run.",
            "reasoning": _format_reasoning_trace(question, prompts, scene_graph, answer),
            "canonical_question": intent.canonical_question,
            "normalization": intent.normalization_reason,
            "normalization_changed": intent.normalization_changed,
            "intent": intent.to_dict(),
            "objects": _object_cards(scene_graph, max_objects),
            "metrics": {
                "total_s": round(total_time, 3),
                "parse_s": round(parse_time, 3),
                "reason_s": round(reason_time, 3),
                "objects": len(scene_graph.objects),
                "prompts": len(scene_graph.metadata.get("prompts", [])),
                "source": scene_graph.metadata.get("source", "unknown"),
            },
        }
    finally:
        if cleanup_temp:
            image_path.unlink(missing_ok=True)


def _html_response(handler: BaseHTTPRequestHandler, body: str, status: HTTPStatus = HTTPStatus.OK) -> None:
    encoded = body.encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "text/html; charset=utf-8")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def _json_response(handler: BaseHTTPRequestHandler, payload: dict[str, object], status: HTTPStatus = HTTPStatus.OK) -> None:
    encoded = json.dumps(payload).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(encoded)))
    handler.end_headers()
    handler.wfile.write(encoded)


def _image_response(handler: BaseHTTPRequestHandler, path: Path) -> None:
    data = path.read_bytes()
    handler.send_response(HTTPStatus.OK)
    handler.send_header("Content-Type", "image/png")
    handler.send_header("Content-Length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


class AnyImageHandler(BaseHTTPRequestHandler):
    server_version = "AnyImageUI/1.0"

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            _html_response(self, APP_HTML)
            return
        if parsed.path == "/health":
            _json_response(self, {"ok": True, "service": "any_image"})
            return
        if parsed.path == "/api/examples":
            examples = [{**item, "exists": (ROOT / item["path"]).exists()} for item in EXAMPLES]
            _json_response(self, {"examples": examples})
            return
        if parsed.path == "/api/example-image":
            query = parse_qs(parsed.query)
            raw_path = query.get("path", [""])[0]
            try:
                _image_response(self, _safe_repo_path(raw_path))
            except Exception as exc:
                _json_response(self, {"ok": False, "error": str(exc)}, HTTPStatus.NOT_FOUND)
            return
        _json_response(self, {"ok": False, "error": "Not found."}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            _json_response(self, {"ok": False, "error": "Not found."}, HTTPStatus.NOT_FOUND)
            return
        try:
            form = cgi.FieldStorage(
                fp=self.rfile,
                headers=self.headers,
                environ={
                    "REQUEST_METHOD": "POST",
                    "CONTENT_TYPE": self.headers.get("Content-Type", ""),
                    "CONTENT_LENGTH": self.headers.get("Content-Length", "0"),
                },
            )
            _json_response(self, _run_pipeline(form))
        except UnsupportedQuestionIntent as exc:
            _json_response(
                self,
                {
                    "ok": False,
                    "error": str(exc),
                    "intent": exc.decision.to_dict(),
                },
                HTTPStatus.BAD_REQUEST,
            )
        except Exception as exc:
            _json_response(self, {"ok": False, "error": str(exc) or exc.__class__.__name__}, HTTPStatus.BAD_REQUEST)

    def log_message(self, format: str, *args) -> None:
        print(f"[any-image-ui] {self.address_string()} - {format % args}")


class AnyImageServer(ThreadingHTTPServer):
    def server_bind(self) -> None:
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = str(host)
        self.server_port = int(port)


APP_HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Neuro-Symbolic Visual Q/A</title>
  <style>
    :root {
      color-scheme: dark;
      --bg: #070807;
      --panel: #101315;
      --panel-2: #171c1f;
      --panel-3: #20272b;
      --line: #39444a;
      --line-2: #56636a;
      --text: #f2f4f1;
      --muted: #a9b2ad;
      --soft: #747f7b;
      --green: #49d49d;
      --blue: #64b6ff;
      --amber: #f4b860;
      --red: #ff6f7c;
      --shadow: rgba(0, 0, 0, .38);
    }

    * { box-sizing: border-box; }
    html, body { min-height: 100%; }
    body {
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      letter-spacing: 0;
    }

    body::before {
      content: "";
      position: fixed;
      inset: 0;
      pointer-events: none;
      background-image:
        linear-gradient(rgba(255,255,255,.025) 1px, transparent 1px),
        linear-gradient(90deg, rgba(255,255,255,.018) 1px, transparent 1px);
      background-size: 52px 52px;
      mask-image: linear-gradient(to bottom, rgba(0,0,0,.75), transparent 76%);
    }

    button, input, textarea { font: inherit; }
    button {
      border: 1px solid var(--line);
      background: var(--panel-2);
      color: var(--text);
      border-radius: 8px;
      min-height: 42px;
      padding: 0 14px;
      cursor: pointer;
    }
    button:hover { border-color: var(--line-2); background: var(--panel-3); }
    button:disabled { cursor: not-allowed; opacity: .55; }
    button.primary { background: #e9efe8; color: #0a0d0c; border-color: #e9efe8; font-weight: 780; }
    button.icon { width: 42px; padding: 0; display: inline-grid; place-items: center; }

    .app {
      min-height: 100vh;
      display: grid;
      grid-template-rows: auto 1fr;
    }
    .topbar {
      position: sticky;
      top: 0;
      z-index: 10;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 18px;
      min-height: 64px;
      padding: 0 clamp(16px, 2.4vw, 32px);
      background: rgba(7, 8, 7, .88);
      border-bottom: 1px solid #252b2e;
      backdrop-filter: blur(18px);
    }
    .brand { display: flex; align-items: center; gap: 12px; min-width: 0; }
    .mark {
      width: 34px;
      height: 34px;
      border: 1px solid #56636a;
      border-radius: 8px;
      display: grid;
      place-items: center;
      background: #151a1c;
      box-shadow: inset 0 0 0 1px rgba(255,255,255,.03);
    }
    .brand-title { font-weight: 820; white-space: nowrap; }
    .brand-sub { color: var(--muted); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
    .status-chip {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      border: 1px solid var(--line);
      color: var(--muted);
      border-radius: 999px;
      padding: 7px 10px;
      font-size: 13px;
      white-space: nowrap;
      background: #111516;
    }
    .dot { width: 8px; height: 8px; border-radius: 99px; background: var(--green); box-shadow: 0 0 14px rgba(73,212,157,.62); }
    .dot.busy { background: var(--amber); box-shadow: 0 0 14px rgba(244,184,96,.55); }
    .dot.error { background: var(--red); box-shadow: 0 0 14px rgba(255,111,124,.55); }

    .workspace {
      display: grid;
      grid-template-columns: minmax(330px, 420px) minmax(0, 1fr);
      gap: 14px;
      padding: 14px;
      min-height: calc(100vh - 64px);
    }
    .rail, .stage, .panel {
      border: 1px solid #2c3438;
      background: var(--panel);
      box-shadow: 0 20px 60px var(--shadow);
    }
    .rail {
      border-radius: 10px;
      overflow: hidden;
      display: grid;
      grid-template-rows: auto 1fr auto;
      min-height: 0;
    }
    .section { padding: 16px; border-bottom: 1px solid #252b2e; }
    .section:last-child { border-bottom: 0; }
    .label-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 10px;
      margin-bottom: 9px;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      font-weight: 760;
    }
    .dropzone {
      min-height: 220px;
      border: 1px dashed #556067;
      border-radius: 8px;
      background: #0c0f10;
      display: grid;
      place-items: center;
      overflow: hidden;
      position: relative;
    }
    .dropzone.drag { border-color: var(--blue); }
    .dropzone img { width: 100%; height: 100%; object-fit: contain; display: none; }
    .drop-empty { text-align: center; padding: 24px; color: var(--muted); }
    .drop-empty strong { display: block; color: var(--text); margin-bottom: 5px; }
    input[type="file"] { display: none; }
    textarea, input[type="text"] {
      width: 100%;
      min-height: 46px;
      resize: vertical;
      border: 1px solid #323b40;
      border-radius: 8px;
      background: #0b0d0e;
      color: var(--text);
      padding: 11px 12px;
      outline: none;
    }
    textarea:focus, input[type="text"]:focus { border-color: #68767f; }
    .question { min-height: 86px; }
    .control-grid { display: grid; grid-template-columns: 1fr auto; gap: 8px; }
    .toggle-row, .range-row {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 14px;
      color: var(--muted);
      font-size: 13px;
      margin-top: 12px;
    }
    input[type="checkbox"] { width: 18px; height: 18px; accent-color: var(--green); }
    input[type="range"] { width: 138px; accent-color: var(--blue); }
    .actions { display: grid; grid-template-columns: 1fr 48px; gap: 10px; }
    .examples { display: grid; gap: 8px; }
    .example {
      text-align: left;
      padding: 10px 12px;
      min-height: 0;
      display: grid;
      gap: 3px;
    }
    .example span { color: var(--muted); font-size: 12px; }

    .stage {
      border-radius: 10px;
      overflow: hidden;
      display: grid;
      grid-template-rows: minmax(350px, 54vh) auto minmax(260px, 1fr);
      min-width: 0;
      min-height: 0;
    }
    .viewer {
      position: relative;
      background: #050606;
      border-bottom: 1px solid #252b2e;
      min-height: 350px;
      overflow: hidden;
      display: grid;
      place-items: center;
    }
    .viewer img {
      max-width: 100%;
      max-height: 100%;
      object-fit: contain;
      display: none;
    }
    .viewer-empty {
      width: min(560px, 92%);
      aspect-ratio: 16 / 9;
      border: 1px solid #2e373b;
      background:
        linear-gradient(90deg, rgba(255,255,255,.035) 1px, transparent 1px),
        linear-gradient(rgba(255,255,255,.035) 1px, transparent 1px),
        #0b0e0f;
      background-size: 24px 24px;
      display: grid;
      place-items: center;
      color: var(--soft);
      border-radius: 8px;
    }
    .scanline {
      position: absolute;
      left: 0;
      right: 0;
      height: 2px;
      top: 0;
      background: var(--green);
      opacity: 0;
      box-shadow: 0 0 20px rgba(73,212,157,.72);
    }
    .running .scanline { opacity: .9; animation: scan 1.9s ease-in-out infinite; }
    @keyframes scan {
      0% { transform: translateY(0); }
      50% { transform: translateY(54vh); }
      100% { transform: translateY(0); }
    }
    .answer-strip {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 16px;
      align-items: center;
      padding: 16px;
      background: #111516;
      border-bottom: 1px solid #252b2e;
    }
    .answer-kicker { color: var(--muted); font-size: 12px; text-transform: uppercase; font-weight: 760; margin-bottom: 5px; }
    .answer { font-size: clamp(28px, 4vw, 54px); font-weight: 860; line-height: 1; overflow-wrap: anywhere; }
    .metrics {
      display: grid;
      grid-template-columns: repeat(4, minmax(76px, 1fr));
      gap: 8px;
      min-width: min(430px, 42vw);
    }
    .metric {
      border: 1px solid #30383d;
      border-radius: 8px;
      padding: 9px 10px;
      background: #0b0e0f;
    }
    .metric b { display: block; font-size: 18px; }
    .metric span { color: var(--muted); font-size: 11px; text-transform: uppercase; font-weight: 720; }
    .tabs {
      display: grid;
      grid-template-rows: auto 1fr;
      min-height: 0;
    }
    .tabbar {
      display: flex;
      gap: 4px;
      overflow-x: auto;
      padding: 10px 10px 0;
      background: #0e1112;
    }
    .tab {
      border-radius: 8px 8px 0 0;
      border-bottom: 0;
      color: var(--muted);
      min-height: 38px;
      white-space: nowrap;
    }
    .tab.active { color: var(--text); background: #171c1f; border-color: #3b454b; }
    .tab-panel {
      display: none;
      min-height: 0;
      padding: 14px;
      background: #171c1f;
      overflow: auto;
    }
    .tab-panel.active { display: block; }
    pre {
      margin: 0;
      color: #e8eee9;
      white-space: pre-wrap;
      overflow-wrap: anywhere;
      font: 13px/1.52 ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }
    .objects-grid {
      display: grid;
      grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
      gap: 10px;
    }
    .object-card {
      border: 1px solid #30383d;
      border-radius: 8px;
      background: #0f1314;
      padding: 10px;
      min-width: 0;
    }
    .object-card strong { display: block; overflow-wrap: anywhere; }
    .object-card span { color: var(--muted); font-size: 12px; display: block; margin-top: 4px; }

    @media (max-width: 1080px) {
      .workspace { grid-template-columns: 1fr; }
      .rail { grid-template-rows: none; }
      .stage { grid-template-rows: minmax(300px, 48vh) auto minmax(300px, 1fr); }
    }
    @media (max-width: 760px) {
      .topbar { align-items: flex-start; flex-direction: column; padding-block: 12px; }
      .workspace { padding: 8px; gap: 8px; min-height: calc(100vh - 92px); }
      .section { padding: 12px; }
      .answer-strip { grid-template-columns: 1fr; }
      .metrics { min-width: 0; grid-template-columns: repeat(2, 1fr); }
      .stage { grid-template-rows: minmax(260px, 44vh) auto minmax(320px, 1fr); }
    }
  </style>
</head>
<body>
  <div class="app">
    <header class="topbar">
      <div class="brand">
        <div class="mark" aria-hidden="true">
          <svg viewBox="0 0 24 24" width="19" height="19" fill="none" stroke="currentColor" stroke-width="1.8">
            <path d="M3 8.5V6a3 3 0 0 1 3-3h2.5"/>
            <path d="M15.5 3H18a3 3 0 0 1 3 3v2.5"/>
            <path d="M21 15.5V18a3 3 0 0 1-3 3h-2.5"/>
            <path d="M8.5 21H6a3 3 0 0 1-3-3v-2.5"/>
            <circle cx="12" cy="12" r="3.5"/>
          </svg>
        </div>
        <div>
          <div class="brand-title">Neuro-Symbolic Visual Q/A</div>
          <div class="brand-sub">Detector grounding, symbolic facts, Prolog answers</div>
        </div>
      </div>
      <div class="status-chip"><span id="statusDot" class="dot"></span><span id="statusText">Ready</span></div>
    </header>

    <main class="workspace">
      <aside class="rail">
        <div>
          <section class="section">
            <div class="label-row"><span>Input frame</span><button id="chooseBtn" class="icon" title="Choose image">+</button></div>
            <label id="dropzone" class="dropzone">
              <input id="imageInput" type="file" accept="image/*">
              <img id="inputPreview" alt="Selected image preview">
              <div id="dropEmpty" class="drop-empty"><strong>Drop an image</strong>or choose a local file</div>
            </label>
          </section>

          <section class="section">
            <div class="label-row"><span>Question</span><span id="questionCount">0</span></div>
            <textarea id="question" class="question" placeholder="Ask about count, color, size, location, or object relations."></textarea>
          </section>

          <section class="section">
            <div class="label-row"><span>Detector prompts</span><span>optional</span></div>
            <input id="prompts" type="text" placeholder="car, person, umbrella">
            <label class="toggle-row"><span>Use question-derived prompts when override is empty</span><input id="useAutoPrompts" type="checkbox" checked></label>
            <label class="toggle-row"><span>Return generated Prolog facts</span><input id="includeFacts" type="checkbox" checked></label>
            <label class="range-row"><span>Displayed objects: <b id="maxObjectsLabel">24</b></span><input id="maxObjects" type="range" min="4" max="80" value="24"></label>
          </section>
        </div>

        <section class="section">
          <div class="actions">
            <button id="runBtn" class="primary">Run Pipeline</button>
            <button id="resetBtn" class="icon" title="Reset">↺</button>
          </div>
        </section>
      </aside>

      <section id="stage" class="stage">
        <div class="viewer">
          <div class="scanline"></div>
          <img id="overlay" alt="Detection overlay">
          <div id="viewerEmpty" class="viewer-empty">Overlay appears after a run</div>
        </div>

        <div class="answer-strip">
          <div>
            <div class="answer-kicker">Final answer</div>
            <div id="answer" class="answer">Awaiting input</div>
          </div>
          <div class="metrics">
            <div class="metric"><b id="metricObjects">-</b><span>Objects</span></div>
            <div class="metric"><b id="metricPrompts">-</b><span>Prompts</span></div>
            <div class="metric"><b id="metricTotal">-</b><span>Total</span></div>
            <div class="metric"><b id="metricReason">-</b><span>Reason</span></div>
          </div>
        </div>

        <div class="tabs">
          <div class="tabbar">
            <button class="tab active" data-tab="objects">Objects</button>
            <button class="tab" data-tab="inventory">Inventory</button>
            <button class="tab" data-tab="summary">Scene Summary</button>
            <button class="tab" data-tab="facts">Prolog Facts</button>
            <button class="tab" data-tab="reasoning">Reasoning Trace</button>
          </div>
          <div id="objectsPanel" class="tab-panel active"><div id="objectCards" class="objects-grid"></div></div>
          <div id="inventoryPanel" class="tab-panel"><pre id="inventory">No run yet.</pre></div>
          <div id="summaryPanel" class="tab-panel"><pre id="summary">No run yet.</pre></div>
          <div id="factsPanel" class="tab-panel"><pre id="facts">No run yet.</pre></div>
          <div id="reasoningPanel" class="tab-panel"><pre id="reasoning">No run yet.</pre></div>
        </div>
      </section>
    </main>
  </div>

  <script>
    const $ = (id) => document.getElementById(id);
    const state = { file: null, examplePath: "" };
    const els = {
      imageInput: $("imageInput"), chooseBtn: $("chooseBtn"), dropzone: $("dropzone"),
      inputPreview: $("inputPreview"), dropEmpty: $("dropEmpty"), question: $("question"),
      questionCount: $("questionCount"), prompts: $("prompts"), useAutoPrompts: $("useAutoPrompts"),
      includeFacts: $("includeFacts"), maxObjects: $("maxObjects"), maxObjectsLabel: $("maxObjectsLabel"),
      runBtn: $("runBtn"), resetBtn: $("resetBtn"), stage: $("stage"),
      overlay: $("overlay"), viewerEmpty: $("viewerEmpty"), answer: $("answer"), statusDot: $("statusDot"),
      statusText: $("statusText"), metricObjects: $("metricObjects"), metricPrompts: $("metricPrompts"),
      metricTotal: $("metricTotal"), metricReason: $("metricReason"), objectCards: $("objectCards"),
      inventory: $("inventory"), summary: $("summary"), facts: $("facts"), reasoning: $("reasoning")
    };

    function setStatus(text, mode = "ready") {
      els.statusText.textContent = text;
      els.statusDot.className = "dot" + (mode === "busy" ? " busy" : mode === "error" ? " error" : "");
      els.stage.classList.toggle("running", mode === "busy");
    }

    function setPreview(src) {
      els.inputPreview.src = src;
      els.inputPreview.style.display = "block";
      els.dropEmpty.style.display = "none";
    }

    function clearPreview() {
      els.inputPreview.removeAttribute("src");
      els.inputPreview.style.display = "none";
      els.dropEmpty.style.display = "block";
    }

    function currentInputImageSrc() {
      return els.inputPreview.getAttribute("src") || "";
    }

    function setStageImage(src) {
      if (!src) return;
      els.overlay.src = src;
      els.overlay.style.display = "block";
      els.viewerEmpty.style.display = "none";
    }

    function clearStageImage() {
      els.overlay.removeAttribute("src");
      els.overlay.style.display = "none";
      els.viewerEmpty.style.display = "grid";
    }

    function handleFile(file) {
      if (!file) return;
      state.file = file;
      state.examplePath = "";
      setPreview(URL.createObjectURL(file));
    }

    els.chooseBtn.addEventListener("click", () => els.imageInput.click());
    els.imageInput.addEventListener("change", () => handleFile(els.imageInput.files[0]));
    els.dropzone.addEventListener("dragover", (event) => { event.preventDefault(); els.dropzone.classList.add("drag"); });
    els.dropzone.addEventListener("dragleave", () => els.dropzone.classList.remove("drag"));
    els.dropzone.addEventListener("drop", (event) => {
      event.preventDefault();
      els.dropzone.classList.remove("drag");
      handleFile(event.dataTransfer.files[0]);
    });
    els.question.addEventListener("input", () => { els.questionCount.textContent = String(els.question.value.length); });
    els.maxObjects.addEventListener("input", () => { els.maxObjectsLabel.textContent = els.maxObjects.value; });

    document.querySelectorAll(".tab").forEach((button) => {
      button.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach((item) => item.classList.remove("active"));
        document.querySelectorAll(".tab-panel").forEach((item) => item.classList.remove("active"));
        button.classList.add("active");
        $(button.dataset.tab + "Panel").classList.add("active");
      });
    });

    function renderObjects(objects) {
      if (!objects.length) {
        els.objectCards.innerHTML = "<pre>No detections were extracted.</pre>";
        return;
      }
      els.objectCards.innerHTML = objects.map((obj) => `
        <article class="object-card">
          <strong>${escapeHtml(obj.id)} · ${escapeHtml(obj.label)}</strong>
          <span>score ${obj.score} · ${escapeHtml(obj.color)} · ${escapeHtml(obj.size)}</span>
          <span>center (${obj.center[0]}, ${obj.center[1]})</span>
        </article>
      `).join("");
    }

    function escapeHtml(value) {
      return String(value).replace(/[&<>"']/g, (char) => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#039;"
      }[char]));
    }

    async function runPipeline() {
      const form = new FormData();
      if (state.file) form.append("image", state.file);
      if (state.examplePath) form.append("example_path", state.examplePath);
      form.append("question", els.question.value);
      form.append("prompts", els.prompts.value);
      form.append("use_auto_prompts", els.useAutoPrompts.checked ? "true" : "false");
      form.append("include_facts", els.includeFacts.checked ? "true" : "false");
      form.append("max_objects", els.maxObjects.value);

      els.runBtn.disabled = true;
      setStageImage(currentInputImageSrc());
      setStatus("Running perception", "busy");
      els.answer.textContent = "Running...";
      try {
        const response = await fetch("/api/run", { method: "POST", body: form });
        const data = await response.json();
        if (!response.ok || !data.ok) throw new Error(data.error || "Pipeline failed.");
        els.answer.textContent = data.answer;
        els.overlay.src = data.overlay;
        els.overlay.style.display = "block";
        els.viewerEmpty.style.display = "none";
        els.inventory.textContent = data.inventory;
        els.summary.textContent = data.summary;
        els.facts.textContent = data.facts;
        els.reasoning.textContent = data.reasoning;
        renderObjects(data.objects || []);
        els.metricObjects.textContent = data.metrics.objects;
        els.metricPrompts.textContent = data.metrics.prompts;
        els.metricTotal.textContent = data.metrics.total_s + "s";
        els.metricReason.textContent = data.metrics.reason_s + "s";
        if (data.normalization_changed) {
          setStatus("Complete · ran: " + data.canonical_question, "ready");
        } else {
          setStatus("Complete", "ready");
        }
      } catch (error) {
        els.answer.textContent = "Error";
        els.reasoning.textContent = error.message;
        setStatus(error.message, "error");
      } finally {
        els.runBtn.disabled = false;
      }
    }

    function resetUi() {
      state.file = null;
      state.examplePath = "";
      els.imageInput.value = "";
      els.question.value = "";
      els.prompts.value = "";
      els.useAutoPrompts.checked = true;
      els.includeFacts.checked = true;
      els.maxObjects.value = 24;
      els.maxObjectsLabel.textContent = "24";
      els.questionCount.textContent = "0";
      clearPreview();
      clearStageImage();
      els.answer.textContent = "Awaiting input";
      els.metricObjects.textContent = "-";
      els.metricPrompts.textContent = "-";
      els.metricTotal.textContent = "-";
      els.metricReason.textContent = "-";
      els.objectCards.innerHTML = "";
      els.inventory.textContent = "No run yet.";
      els.summary.textContent = "No run yet.";
      els.facts.textContent = "No run yet.";
      els.reasoning.textContent = "No run yet.";
      setStatus("Ready", "ready");
    }

    els.runBtn.addEventListener("click", runPipeline);
    els.resetBtn.addEventListener("click", resetUi);
  </script>
</body>
</html>
"""


def build_server(host: str, port: int) -> ThreadingHTTPServer:
    return AnyImageServer((host, port), AnyImageHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Any-Image custom web interface.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    server = build_server(args.host, args.port)
    print(f"Any-Image Vision Console running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Any-Image Vision Console")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
