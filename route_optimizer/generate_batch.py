"""Генератор тестовых партий в формате выходных JSON CAD2TechSpec.

Готовых выходов фреймворка в репозитории нет, а генерация требует
API-ключей LLM, поэтому для экспериментов собираем партии сами:
та же схема JSON, станки из example_material/equipment_tooling_base.csv,
этапы в порядке реального техпроцесса (заготовка -> обработка ->
слесарка/покрытие -> контроль). Всё детерминировано по seed.

Общая часть (Можеитов, Асатуров).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import pandas as pd

# типовые этапы: phase задаёт место в техпроцессе
# (0 заготовка, 1-2 обработка, 3 слесарка, 4 покрытие/контроль)
STAGE_LIBRARY: list[dict] = [
    {"stage": "Cutting",     "phase": 0, "equipment_types": ["Fully automatic band saw", "Guillotine shears", "Cut-off machine", "Laser cutting machine"],
     "steps": ["Analyse the drawing", "Cut the workpiece to size", "Deburr sharp edges"]},
    {"stage": "Turning",     "phase": 1, "equipment_types": ["Lathe", "Universal screw-cutting lathe", "CNC turning center"],
     "steps": ["Mount workpiece in chuck", "Rough turning of outer diameter", "Face the ends", "Semi-finish turning"]},
    {"stage": "Milling",     "phase": 1, "equipment_types": ["Tool milling machine", "Vertical machining center"],
     "steps": ["Fix workpiece on table", "Rough milling of contour", "Mill pockets and slots"]},
    {"stage": "Drilling",    "phase": 2, "equipment_types": ["Bench drilling machine", "Bench drill press"],
     "steps": ["Mark hole centres", "Drill holes", "Countersink holes"]},
    {"stage": "CNC machining center operations", "phase": 2, "equipment_types": ["Vertical machining center", "CNC turn-mill center "],
     "steps": ["Load CNC program", "Finish milling of surfaces", "Drill and tap precision holes", "In-process gauging"]},
    {"stage": "Electrical discharge machining (EDM)", "phase": 2, "equipment_types": ["CNC Electric Discharge Machine", "CNC Wire Electrical Discharge Machine"],
     "steps": ["Mount electrode", "Burn internal profile", "Flush and inspect cavity"]},
    {"stage": "Bench work",  "phase": 3, "equipment_types": ["Bench work table", "Workbench"],
     "steps": ["Deburr all edges", "Hand-fit mating surfaces", "Clean the part"]},
    {"stage": "Bending",     "phase": 1, "equipment_types": ["Manual folding machine"],
     "steps": ["Set bending angle", "Bend flanges"]},
    {"stage": "Laser cutting", "phase": 0, "equipment_types": ["Laser system", "Laser cutting machine"],
     "steps": ["Load sheet", "Cut contour by program"]},
    {"stage": "Surface coating", "phase": 4, "equipment_types": ["Workbench with fume extraction", "Equipment of the subcontracting enterprise"],
     "steps": ["Degrease surfaces", "Apply protective coating", "Dry the coating"]},
    {"stage": "Inspection",  "phase": 4, "equipment_types": ["Inspection table"],
     "steps": ["Check dimensions against drawing", "Check surface roughness", "Fill inspection report"]},
]

TOOLING_BY_STAGE = {
    "Cutting": [("Band saw blade", "ISO 4875"), ("Vernier caliper", "ISO 13385-1")],
    "Turning": [("Turning tool holder", "ISO 5610"), ("Carbide insert", "ISO 1832"), ("Three-jaw chuck", "ISO 3442")],
    "Milling": [("End mill", "ISO 1641"), ("Machine vice", "ISO 16156"), ("Face mill", "ISO 6462")],
    "Drilling": [("Twist drill", "ISO 235"), ("Drill chuck", "ISO 2338"), ("Countersink", "ISO 3294")],
    "CNC machining center operations": [("End mill", "ISO 1641"), ("Tap", "ISO 529"), ("CMM probe", None)],
    "Electrical discharge machining (EDM)": [("Copper electrode", None), ("Brass wire", None)],
    "Bench work": [("Flat file", "ISO 234-1"), ("Deburring tool", None)],
    "Bending": [("Bending dies", None), ("Protractor", None)],
    "Laser cutting": [("Focusing lens", None)],
    "Surface coating": [("Spray gun", None)],
    "Inspection": [("Vernier caliper", "ISO 13385-1"), ("Micrometer", "ISO 3611"), ("Surface roughness tester", "ISO 21920-3")],
}

PART_NAMES = [
    "Flange bracket", "Drive shaft", "Mounting plate", "Gear housing", "Spacer bushing",
    "Guide rail", "Clamp body", "Adapter ring", "Support arm", "End cap",
    "Coupling hub", "Locating pin block", "Cover plate", "Lever arm", "Nozzle body",
    "Valve seat", "Slide block", "Tension bracket",
]


def load_equipment_base(csv_path: str | Path) -> dict[str, list[str]]:
    """Читает базу оборудования CAD2TechSpec: тип -> список конкретных моделей."""
    df = pd.read_csv(csv_path)
    eq = df[df["type"] == "Equipment"]
    result: dict[str, list[str]] = {}
    for _, row in eq.iterrows():
        result.setdefault(str(row["name"]).strip(), []).append(str(row["description"]).strip())
    return result


def _make_part_json(rng: random.Random, part_name: str,
                    equipment_base: dict[str, list[str]]) -> dict:
    """JSON одного техпроцесса в формате CAD2TechSpec."""
    blanks = [s for s in STAGE_LIBRARY if s["phase"] == 0]
    machining = [s for s in STAGE_LIBRARY if s["phase"] in (1, 2)]
    finishing = [s for s in STAGE_LIBRARY if s["phase"] == 3]
    final = [s for s in STAGE_LIBRARY if s["phase"] == 4]

    chosen = [rng.choice(blanks)]
    chosen += rng.sample(machining, k=rng.randint(2, 4))
    if rng.random() < 0.7:
        chosen += [rng.choice(finishing)]
    if rng.random() < 0.5:
        chosen += [s for s in final if s["stage"] == "Surface coating"]
    chosen += [s for s in final if s["stage"] == "Inspection"]

    stages = []
    for i, tpl in enumerate(chosen, start=1):
        # конкретная модель станка из базы научрука
        eq_type = rng.choice([t for t in tpl["equipment_types"] if t in equipment_base]
                             or tpl["equipment_types"])
        eq_model = rng.choice(equipment_base.get(eq_type, [eq_type]))
        steps = [{"stepNumber": j + 1, "action": a}
                 for j, a in enumerate(tpl["steps"][: rng.randint(2, len(tpl["steps"]))])]
        tooling = [
            {"toolingName": name, **({"standard": std} if std else {})}
            for name, std in rng.sample(
                TOOLING_BY_STAGE[tpl["stage"]],
                k=min(rng.randint(1, 2), len(TOOLING_BY_STAGE[tpl["stage"]])),
            )
        ]
        stages.append({
            "stageNumber": i,
            "stageName": tpl["stage"],
            "equipment": eq_model,
            "steps": steps,
            "tooling": tooling,
        })

    return {
        "inputComponent": [{
            "componentName": part_name,
            "componentDetails": "Machined metal component (synthetic test part)",
        }],
        "stages": stages,
    }


def generate_batch(out_dir: str | Path, n_parts: int = 12, seed: int = 42,
                   equipment_csv: str | Path = "example_material/equipment_tooling_base.csv") -> list[Path]:
    """Генерирует партию из n_parts JSON-файлов техпроцессов в out_dir."""
    rng = random.Random(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    equipment_base = load_equipment_base(equipment_csv)

    names = rng.sample(PART_NAMES, k=min(n_parts, len(PART_NAMES)))
    while len(names) < n_parts:
        names.append(f"Custom part {len(names) + 1}")

    paths = []
    for i, name in enumerate(names, start=1):
        data = _make_part_json(rng, name, equipment_base)
        path = out_dir / f"part_{i:02d}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        paths.append(path)
    return paths
