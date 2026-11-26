"""
Формує таблиці для тез з артефактів tta_stability.py.

Не запускає модель: читає artifacts/eval/tta_stability_<set>.json і
виводить різниці (TTA − single) та p-value з трьома знаками після коми.
Також зберігає markdown-звіт artifacts/eval/tta_report.md.

Usage:
  ./myenv/bin/python scripts/tta_report.py
  ./myenv/bin/python scripts/tta_report.py --sets val raf-db affectnet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EVAL_DIR = Path("artifacts/eval")
ALL_SETS = ["val", "raf-db", "affectnet"]
ALPHA = 0.05


def fmt(x: float) -> str:
    return f"{x:.3f}"


def fmt_pp(x: float) -> str:
    """Різниця в процентних пунктах (з урахуванням знака)."""
    return f"{x * 100:+.3f}"


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def load(name: str) -> dict:
    path = EVAL_DIR / f"tta_stability_{name}.json"
    if not path.is_file():
        raise SystemExit(
            f"[STOP] Немає {path}. Спершу запустіть: "
            f"tta_stability.py --set {name}"
        )
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def build_section(name: str, d: dict) -> list[str]:
    ca = d["clean_accuracy"]
    st = d["stability"]
    mc = d["mean_confidence"]
    sg = d["per_sample_sign_test"]
    p = sg["p_value_two_sided"]
    significant = "статистично значуща (p < 0.05)" if p < ALPHA else "не значуща (p ≥ 0.05)"

    lines = [
        f"## Набір: {name} (зразків: {d['n_samples']})",
        "",
        "| Показник | Single | TTA | Різниця (TTA − single) |",
        "|---|---|---|---|",
        f"| Clean accuracy | {fmt(ca['single'])} | {fmt(ca['tta'])} | {fmt_pp(ca['tta'] - ca['single'])} п.п. |",
        f"| Stability | {fmt(st['single'])} | {fmt(st['tta'])} | {fmt_pp(st['tta'] - st['single'])} п.п. |",
        f"| Mean confidence | {fmt(mc['single'])} | {fmt(mc['tta'])} | {fmt(mc['tta'] - mc['single'])} |",
        f"| Flip agreement (single) | {fmt(d['flip_agreement_single'])} | — | — |",
        "",
        f"Пособовий точний sign test: TTA стабільніший на {sg['samples_more_stable_with_tta']} зразках, "
        f"single стабільніший на {sg['samples_more_stable_single']}, однакові на {sg['samples_equal']}. "
        f"p = {fmt_p(p)} (двобічний), {significant}.",
        "",
        "Стабільність по збуреннях:",
        "",
        "| Збурення | Single | TTA | Різниця (TTA − single) |",
        "|---|---|---|---|",
    ]
    for pert, vals in d["per_perturbation_stability"].items():
        lines.append(
            f"| {pert} | {fmt(vals['single'])} | {fmt(vals['tta'])} | "
            f"{fmt_pp(vals['tta'] - vals['single'])} п.п. |"
        )
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Звіт TTA-стабільності для тез")
    parser.add_argument("--sets", nargs="+", default=ALL_SETS, choices=ALL_SETS)
    args = parser.parse_args()

    lines = ["# Звіт: TTA stability", ""]
    console = []
    for name in args.sets:
        section = build_section(name, load(name))
        lines.extend(section)
        console.extend(section)

    report_path = EVAL_DIR / "tta_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(console))
    print(f"[*] Markdown-звіт: {report_path}")


if __name__ == "__main__":
    main()