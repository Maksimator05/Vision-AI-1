# scripts/build_bundle.py
import shutil
from pathlib import Path
ROOT = Path("D:/Yolo/Vision-AI")
OUT = ROOT / "article_artifacts_bundle.txt"

parts = [
    ("# АУДИТ ALBUMENTATIONS 2.0.8", "results/audit_albumentations.txt"),
    ("# СТАТИСТИКА BDD100K (объекты по сплитам)", "results/stats_bdd.txt"),
    ("# ТАБЛИЦА A: clean_test + ACDC (mean/std по 3 сидам)", "results/tables/A_clean_acdc.md"),
    ("# ТАБЛИЦА B: синтетическая сетка (p x условие x уровень)", "results/tables/B_synthetic_grid.md"),
    ("# ТАБЛИЦА C: граница отказа (Recall < 0.80*Recall(L0))", "results/tables/C_failure_boundary.md"),
    ("# ТАБЛИЦА D: компромисс и правило выбора p*", "results/tables/D_tradeoff.md"),
]

with OUT.open("w", encoding="utf-8") as f:
    f.write("АРТЕФАКТЫ ЭКСПЕРИМЕНТА ДЛЯ СТАТЬИ\n")
    f.write("Этот файл — ЕДИНСТВЕННЫЙ источник фактических чисел для статьи.\n")
    f.write("Все числа в разделе 'Результаты' должны быть взяты ИСКЛЮЧИТЕЛЬНО отсюда.\n\n")
    for header, rel in parts:
        p = ROOT / rel
        f.write("=" * 70 + "\n")
        f.write(header + "\n")
        f.write(f"(source: {rel})\n")
        f.write("=" * 70 + "\n")
        if p.exists():
            f.write(p.read_text(encoding="utf-8", errors="replace"))
        else:
            f.write(f"[ФАЙЛ ОТСУТСТВУЕТ: {rel}]\n")
        f.write("\n\n")

print(f"✅ Сборка: {OUT} ({OUT.stat().st_size / 1024:.1f} КБ)")