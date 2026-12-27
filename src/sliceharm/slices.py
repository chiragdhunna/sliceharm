"""Turn a table of examples into simple yes/no conditions such as ``language = hi``."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Condition:
    column: str
    kind: str  # "is", "at most", "above" or "has word"
    value: str | float

    def __str__(self) -> str:
        if self.kind == "is":
            return f"{self.column} = {self.value}"
        if self.kind == "has word":
            return f"{self.column} contains {self.value!r}"
        return f"{self.column} {'<=' if self.kind == 'at most' else '>'} {self.value:g}"

    def matches(self, row: dict[str, str]) -> bool:
        """Test one new example. Used by the router."""
        cell = row.get(self.column)
        if cell is None:
            return False
        if self.kind == "is":
            return str(cell).strip() == self.value
        if self.kind == "has word":
            return self.value in words(str(cell))
        number = _number(str(cell))
        if number is None:
            return False
        return number <= self.value if self.kind == "at most" else number > self.value


def words(text: str) -> set[str]:
    return set(re.findall(r"[^\W\d_]{2,}", text.lower()))


def _number(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def conditions(
    table: dict[str, Sequence[str]],
    text_columns: Sequence[str] = (),
    smallest: int = 30,
    most_values: int = 40,
    most_words: int = 150,
) -> tuple[list[Condition], np.ndarray]:
    """All conditions that hold for at least ``smallest`` examples, and where they hold."""
    found: list[Condition] = []
    masks: list[np.ndarray] = []

    def add(condition: Condition, mask: np.ndarray) -> None:
        if smallest <= mask.sum() < len(mask):
            found.append(condition)
            masks.append(mask)

    for name, cells in table.items():
        if name in text_columns:
            sets = [words(c) for c in cells]
            counts = Counter(w for s in sets for w in s)
            for word, _ in counts.most_common(most_words):
                add(Condition(name, "has word", word), np.array([word in s for s in sets]))
            continue
        cells = [str(c).strip() for c in cells]
        numbers = [_number(c) for c in cells]
        distinct = set(cells)
        if all(v is not None for v in numbers) and len(distinct) > 12:
            values = np.array(numbers, dtype=float)
            for cut in np.unique(np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])):
                add(Condition(name, "at most", float(cut)), values <= cut)
                add(Condition(name, "above", float(cut)), values > cut)
        else:
            column = np.array(cells)
            for value, _ in Counter(cells).most_common(most_values):
                add(Condition(name, "is", value), column == value)
    n = len(next(iter(table.values()))) if table else 0
    return found, np.array(masks, dtype=bool).T if masks else np.zeros((n, 0), dtype=bool)
