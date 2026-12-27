"""Send harmed groups to the full model and everyone else to the small one."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from sliceharm.find import Report
from sliceharm.slices import Condition


@dataclass(frozen=True)
class Router:
    rules: tuple[tuple[Condition, ...], ...]

    @classmethod
    def from_report(cls, report: Report) -> Router:
        return cls(tuple(s.conditions for s in report.harmed))

    @classmethod
    def load(cls, path: str | Path) -> Router:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(tuple(tuple(Condition(**c) for c in rule) for rule in data["full_model_if"]))

    def save(self, path: str | Path) -> None:
        data = {"full_model_if": [[asdict(c) for c in rule] for rule in self.rules]}
        Path(path).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")

    def needs_full_model(self, row: dict[str, str]) -> bool:
        return any(all(c.matches(row) for c in rule) for rule in self.rules)
