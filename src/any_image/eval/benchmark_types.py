from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    image_path: str
    question: str
    expected_answer: str
    prompts: list[str] | None = None

    @classmethod
    def from_dict(cls, row: dict, root_dir: str | Path | None = None) -> "BenchmarkCase":
        image_path = Path(row["image_path"])
        if root_dir is not None and not image_path.is_absolute():
            image_path = (Path(root_dir) / image_path).resolve()
        else:
            image_path = image_path.resolve()
        prompts = row.get("prompts")
        return cls(
            case_id=str(row.get("case_id", row["question"])),
            image_path=str(image_path),
            question=str(row["question"]),
            expected_answer=str(row["expected_answer"]).strip(),
            prompts=list(prompts) if prompts else None,
        )
