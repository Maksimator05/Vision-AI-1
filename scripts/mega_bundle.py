# -*- coding: utf-8 -*-
import sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path("D:/Yolo/Vision-AI")
OUT = ROOT / "mega_bundle.txt"

parts = [
    ("# 1. АУДИТ ALBUMENTATIONS 2.0.8", "results/audit_albumentations.txt"),
    ("# 2. СТАТИСТИКА BDD100K (объекты)", "results/stats_bdd.txt"),
    ("# 3. ОТЧЁТ BDD100K/ACDC/ДОЛИ ВОЗДЕЙСТВИЙ", "results/reports_bundle.txt"),
    ("# 4. ТАБЛИЦА A: clean_test + ACDC", "results/tables/A_clean_acdc.md"),
    ("# 5. ТАБЛИЦА B: синтетическая сетка", "results/tables/B_synthetic_grid.md"),
    ("# 6. ТАБЛИЦА C: граница отказа", "results/tables/C_failure_boundary.md"),
    ("# 7. ТАБЛИЦА D: компромисс и p*", "results/tables/D_tradeoff.md"),
    ("# 8. БУТСТРЭП-ДИ И ТЕСТЫ", "results/bootstrap_ci.csv"),
    ("# 9. SIGN-FLIP + HOLM", "results/bootstrap_tests.txt"),
    ("# 10. SHA256 ВЕСОВ + ОКРУЖЕНИЕ", "results/weights_sha256.txt"),
    ("# 11. ЖУРНАЛ КОРОТКОГО ЗАПУСКА", "logs/short_run.log"),
    ("# 12. ПРОБНАЯ ОЦЕНКА", "logs/trial_eval.log"),
]

lines = ["MEGA BUNDLE — ЕДИНСТВЕННЫЙ ИСТОЧНИК ДАННЫХ ДЛЯ СТАТЬИ",
         "Все числа в статье берутся ИСКЛЮЧИТЕЛЬНО отсюда.",
         "=" * 72, ""]

for header, rel in parts:
    p = ROOT / rel
    lines.append(header)
    lines.append(f"(source: {rel})")
    lines.append("-" * 72)
    if p.exists():
        try:
            lines.append(p.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            lines.append("[НЕ УДАЛОСЬ ПРОЧИТАТЬ]")
    else:
        lines.append(f"[ФАЙЛ ОТСУТСТВУЕТ: {rel}]")
    lines.extend(["", ""])

OUT.write_text("\n".join(lines), encoding="utf-8")
print(f"✅ {OUT} ({OUT.stat().st_size / 1024:.0f} КБ)")