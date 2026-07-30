"""Чтение JSON-файлов техпроцессов и сборка партии деталей.

Формат файлов — как на выходе CAD2TechSpec: inputComponent + stages,
у этапа есть stageNumber, stageName, equipment, steps, tooling
(см. example_material/prompts/machining_process_prompt.py).

Общая часть (Можеитов, Асатуров).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class Operation:
    """Одна технологическая операция (этап обработки одной детали)."""

    part_id: str          # идентификатор детали (имя файла без расширения)
    part_name: str        # имя компонента из JSON
    stage_number: int     # порядковый номер этапа внутри детали
    stage_name: str       # название этапа
    equipment: str        # нормализованное название оборудования
    equipment_raw: str    # оборудование как в исходном JSON
    n_steps: int          # число шагов внутри этапа (влияет на длительность)
    tooling: tuple = ()   # оснастка (toolingName, ...)

    @property
    def uid(self) -> str:
        return f"{self.part_id}#{self.stage_number}"


@dataclass
class Part:
    """Деталь: упорядоченная последовательность операций (техпроцесс)."""

    part_id: str
    part_name: str
    operations: list[Operation] = field(default_factory=list)


def normalize_equipment(name: str) -> str:
    """Приводит название станка к единому виду.

    LLM пишет один и тот же станок по-разному (регистр, лишние пробелы,
    точка в конце) — без этого переналадки посчитаются неправильно.
    """
    s = (name or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = s.rstrip(" .;,")
    return s or "unspecified equipment"


def parse_process_json(path: str | Path) -> Part:
    """Разбирает один JSON-файл техпроцесса в объект Part."""
    path = Path(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)

    part_id = path.stem
    components = data.get("inputComponent") or []
    part_name = components[0].get("componentName", part_id) if components else part_id

    part = Part(part_id=part_id, part_name=part_name)
    stages = sorted(data.get("stages", []), key=lambda s: s.get("stageNumber", 0))
    for stage in stages:
        equipment_raw = stage.get("equipment", "")
        op = Operation(
            part_id=part_id,
            part_name=part_name,
            stage_number=int(stage.get("stageNumber", len(part.operations) + 1)),
            stage_name=str(stage.get("stageName", "Unnamed stage")).strip(),
            equipment=normalize_equipment(equipment_raw),
            equipment_raw=str(equipment_raw).strip(),
            n_steps=len(stage.get("steps") or []),
            tooling=tuple(
                t.get("toolingName", "").strip()
                for t in (stage.get("tooling") or [])
                if t.get("toolingName")
            ),
        )
        part.operations.append(op)
    return part


def load_batch(directory: str | Path) -> list[Part]:
    """Загружает все *.json из каталога.

    Порядок по имени файла = наивный порядок запуска в производство.
    """
    directory = Path(directory)
    files = sorted(directory.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"В каталоге {directory} нет JSON-файлов техпроцессов")
    return [parse_process_json(p) for p in files]


def all_operations(batch: list[Part]) -> list[Operation]:
    return [op for part in batch for op in part.operations]


def aggregate_batch(batch: list[Part]) -> pd.DataFrame:
    """Сводная таблица всех операций партии (для анализа и отчёта)."""
    rows = [
        {
            "part_id": op.part_id,
            "part_name": op.part_name,
            "stage_number": op.stage_number,
            "stage_name": op.stage_name,
            "equipment": op.equipment,
            "equipment_raw": op.equipment_raw,
            "n_steps": op.n_steps,
            "tooling": "; ".join(op.tooling),
        }
        for op in all_operations(batch)
    ]
    return pd.DataFrame(rows)


def equipment_summary(batch: list[Part]) -> pd.DataFrame:
    """Сколько операций и деталей проходит через каждый станок."""
    df = aggregate_batch(batch)
    grouped = (
        df.groupby("equipment")
        .agg(n_operations=("stage_name", "size"), n_parts=("part_id", "nunique"))
        .sort_values("n_operations", ascending=False)
        .reset_index()
    )
    return grouped
