"""Экспериментальное сравнение предобработки изображений для OCR-модуля.

Скрипт:
1. Генерирует эталонные изображения 30 формул (Matplotlib mathtext, Computer Modern)
   и их искажённые копии в 4 условиях: blur, noise, lowres, photo.
2. Прогоняет каждое изображение через выбранные конфигурации предобработки
   и модель pix2tex (LatexOCR) с фиксированным seed генерации (повторы).
3. Считает метрики: Exact Match (доля точно совпавших формул после нормализации
   LaTeX), CER (нормализованное расстояние Левенштейна) и время.
4. Сохраняет результаты (CSV, JSON, Markdown) и графики.

Запуск:
    python experiments/ocr_experiment.py
    python experiments/ocr_experiment.py --limit 5           # быстрая проверка
    python experiments/ocr_experiment.py --seeds 11 22 33    # число повторов
    python experiments/ocr_experiment.py --resume            # продолжить после сбоя
"""

import argparse
import csv
import json
import os
import re
import sys
import time
import warnings
from datetime import datetime

warnings.filterwarnings("ignore")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import ocr as ocr_module  # noqa: E402
from ocr import (  # noqa: E402
    analyze_image,
    choose_mode,
    preprocess_adaptive,
    preprocess_baseline,
    preprocess_full,
)

# ----------------------------- Набор данных -----------------------------

FORMULAS = [
    # Пределы
    ("limit", r"\lim_{x \to 0} \frac{\sin x}{x}"),
    ("limit", r"\lim_{x \to \infty} \left(1+\frac{1}{x}\right)^{x}"),
    ("limit", r"\lim_{x \to 1} \frac{x^{2}-1}{x-1}"),
    ("limit", r"\lim_{x \to \infty} \frac{3x^{2}+1}{x^{2}-2}"),
    ("limit", r"\lim_{x \to 0} \frac{1-\cos x}{x^{2}}"),
    # Интегралы
    ("integral", r"\int_{1}^{3} x^{3}\,dx"),
    ("integral", r"\int \left(2x^{2}+1\right)^{3} dx"),
    ("integral", r"\int_{0}^{\pi} \sin x\,dx"),
    ("integral", r"\int_{0}^{1} \frac{1}{1+x^{2}}\,dx"),
    ("integral", r"\int x e^{x}\,dx"),
    # Производные
    ("derivative", r"\frac{d}{dx}\left(x^{3}+2x\right)"),
    ("derivative", r"\frac{d}{dx}\left(e^{x}\cos x\right)"),
    ("derivative", r"\frac{d}{dx}\left(\frac{x^{2}+1}{x}\right)"),
    ("derivative", r"\frac{d}{dx}\left(x^{2}+3x\right)"),
    ("derivative", r"\frac{d}{dx}\sin\left(x^{2}\right)"),
    # Уравнения
    ("equation", r"x^{2}-5x+6=0"),
    ("equation", r"2x^{2}+3x-5=0"),
    ("equation", r"3x+7=1"),
    ("equation", r"x^{2}-4=0"),
    ("equation", r"\frac{x}{2}+3=5"),
    # Ряды
    ("series", r"\sum_{n=1}^{\infty} \frac{1}{n^{2}}"),
    ("series", r"\sum_{n=1}^{\infty} \frac{1}{n}"),
    ("series", r"\sum_{n=1}^{\infty} \frac{1}{2^{n}}"),
    ("series", r"\sum_{n=1}^{10} n"),
    ("series", r"\sum_{n=1}^{\infty} \frac{1}{n^{3}}"),
    # Упрощение выражений
    ("simplify", r"\frac{x^{2}-1}{x-1}"),
    ("simplify", r"\left(x+2\right)^{2}"),
    ("simplify", r"\sin^{2} x + \cos^{2} x"),
    ("simplify", r"\frac{x^{3}-1}{x-1}"),
    ("simplify", r"\frac{1}{x}+\frac{1}{y}"),
]

CONDITIONS = ["clean", "blur", "noise", "lowres", "photo"]
CONDITION_TITLES = {
    "clean": "чистое",
    "blur": "размытие",
    "noise": "шум",
    "lowres": "низкое разрешение",
    "photo": "имитация фото",
}
CATEGORY_TITLES = {
    "limit": "Пределы",
    "integral": "Интегралы",
    "derivative": "Производные",
    "equation": "Уравнения",
    "series": "Ряды",
    "simplify": "Упрощение",
}
MODE_TITLES = {
    "clean": "чистое изображение",
    "blur": "размытие",
    "noise": "равномерный шум",
    "lowres": "низкое разрешение",
    "photo": "фотоподобные искажения",
}

PIPELINES = {
    "baseline": preprocess_baseline,
    "full": preprocess_full,
    "adaptive": preprocess_adaptive,
}
PIPELINE_TITLES = {
    "baseline": "базовая (контраст)",
    "full": "полная без адаптации",
    "adaptive": "адаптивная (предлагаемая)",
}

# ----------------------------- Искажения -----------------------------


def render_reference(latex: str, path: str, font_size: int = 24) -> None:
    """Рендерит эталонную формулу так же, как renderer.py (mathtext, cm)."""
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(8, 2))
    fig.text(0.5, 0.5, "$" + latex + "$", fontsize=font_size,
             color="black", ha="center", va="center")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25,
                facecolor="white")
    plt.close(fig)


def degrade(gray: np.ndarray, condition: str, seed: int) -> np.ndarray:
    """Возвращает искажённую копию эталонного изображения.

    Параметры искажений имитируют типичные проблемы пользовательских
    фотографий, сохраняя читаемость формулы:
      blur   — гауссово размытие 5x5, sigma=1.2;
      noise  — аддитивный гауссов шум sigma=14 на приглушённом фоне;
      lowres — уменьшение в 2 раза (интерполяция INTER_AREA);
      photo  — поворот +-4 градуса, лёгкая перспектива, неравномерное
               освещение, размытие, шум и JPEG-сжатие качества 70.
    """
    rng = np.random.default_rng(seed)
    if condition == "clean":
        return gray
    if condition == "blur":
        return cv2.GaussianBlur(gray, (5, 5), 1.2)
    if condition == "noise":
        noise = rng.normal(0, 14, gray.shape).astype(np.float32)
        out = gray.astype(np.float32) * 0.75 + 30 + noise
        return np.clip(out, 0, 255).astype(np.uint8)
    if condition == "lowres":
        return cv2.resize(gray, None, fx=0.5, fy=0.5,
                          interpolation=cv2.INTER_AREA)
    if condition == "photo":
        h, w = gray.shape
        pad = int(0.18 * max(h, w))
        canvas = cv2.copyMakeBorder(gray, pad, pad, pad, pad,
                                    cv2.BORDER_CONSTANT, value=252)
        hh, ww = canvas.shape
        angle = float(rng.uniform(-4.0, 4.0))
        m = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
        rot = cv2.warpAffine(canvas, m, (ww, hh),
                             flags=cv2.INTER_LINEAR, borderValue=252)
        src = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
        j = 0.02 * min(hh, ww)
        dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
        persp_m = cv2.getPerspectiveTransform(src, dst)
        persp = cv2.warpPerspective(rot, persp_m, (ww, hh),
                                    flags=cv2.INTER_LINEAR, borderValue=252)
        gx = np.linspace(float(rng.uniform(0.80, 0.90)), 1.0, ww).reshape(1, ww)
        gy = np.linspace(1.0, float(rng.uniform(0.88, 0.96)), hh).reshape(hh, 1)
        illum = (gx * gy).astype(np.float32)
        out = persp.astype(np.float32) * illum
        out = cv2.GaussianBlur(out, (3, 3), 0.6)
        out = out + rng.normal(0, 5, out.shape)
        out = np.clip(out, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    raise ValueError(f"Неизвестное условие: {condition}")


# ----------------------------- Метрики -----------------------------


def normalize_latex(s: str) -> str:
    """Нормализация LaTeX перед сравнением: убираем стилевые различия."""
    if not s:
        return ""
    s = s.replace("$", "")
    for cmd in ("\\textstyle", "\\displaystyle", "\\scriptstyle",
                "\\,", "\\!", "\\;", "\\:", "\\quad", "\\qquad",
                "\\left", "\\right", "\\limits"):
        s = s.replace(cmd, "")
    s = re.sub(r"\\operatorname\*?\s*\{\s*lim\s*\}", r"\\lim", s)
    s = re.sub(r"\\mathrm\{d\}", "d", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").replace("~", "").replace("{", "").replace("}", "")
    return s


def levenshtein(a: str, b: str) -> int:
    """Расстояние Левенштейна (редакционное расстояние)."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1,
                           prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def compute_cer(pred: str, gt: str) -> float:
    """Нормализованное расстояние Левенштейна: CER = dist / длина эталона."""
    gt_n, pred_n = normalize_latex(gt), normalize_latex(pred)
    if not gt_n:
        return 0.0
    if pred_n.startswith("ERROR:"):
        return 1.0
    return levenshtein(pred_n, gt_n) / len(gt_n)


# ----------------------------- Эксперимент -----------------------------


def _seed_for(seed: int, formula_id: int, condition_id: int) -> int:
    """Одинаковый seed для всех пайплайнов на одном изображении.

    Генерация pix2tex стохастическая (temperature=0.25), поэтому seed
    фиксируется для честного парного сравнения пайплайнов и
    воспроизводимости результатов.
    """
    return seed * 100000 + formula_id * 100 + condition_id


def _aggregate(items: list) -> dict:
    n = len(items)
    if not n:
        return {"n": 0}
    seeds = sorted({r["seed"] for r in items})
    per_seed = {}
    for s in seeds:
        ss = [r for r in items if r["seed"] == s]
        per_seed[str(s)] = {
            "accuracy": round(100.0 * sum(r["exact_match"] for r in ss) / len(ss), 1),
            "cer": round(float(np.mean([r["cer"] for r in ss])), 3),
        }
    accs = [v["accuracy"] for v in per_seed.values()]
    return {
        "n": n,
        "accuracy": round(100.0 * sum(r["exact_match"] for r in items) / n, 1),
        "accuracy_std": round(float(np.std(accs)), 1) if len(accs) > 1 else 0.0,
        "cer": round(float(np.mean([r["cer"] for r in items])), 3),
        "rec_time": round(float(np.mean([r["rec_time_s"] for r in items])), 3),
        "prep_time": round(float(np.mean([r["prep_time_s"] for r in items])), 3),
        "per_seed": per_seed,
    }


def run(args) -> None:
    from pix2tex.cli import LatexOCR
    import pix2tex

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.out)
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    formulas = FORMULAS[: args.limit] if args.limit else FORMULAS
    pipelines = args.pipelines or list(PIPELINES.keys())
    conditions = args.conditions or CONDITIONS
    seeds = args.seeds

    partial_path = os.path.join(out_dir, "records.jsonl")
    records = []
    if args.resume and os.path.exists(partial_path):
        with open(partial_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))
        print(f"Продолжение: загружено {len(records)} записей")
    done = {(r["formula_id"], r["condition"], r["pipeline"], r["seed"])
            for r in records}
    partial_file = open(partial_path, "a" if args.resume else "w",
                        encoding="utf-8")

    print("Загрузка модели pix2tex...")
    model = LatexOCR()
    t_start = time.time()

    for fi, (category, gt) in enumerate(formulas):
        ref_path = os.path.join(img_dir, f"f{fi:02d}_clean.png")
        render_reference(gt, ref_path)
        clean = cv2.imread(ref_path, cv2.IMREAD_GRAYSCALE)
        for ci, condition in enumerate(CONDITIONS):
            if condition not in conditions:
                continue
            gray = degrade(clean, condition, seed=1000 + fi * 10 + ci)
            if condition != "clean":
                img_path = os.path.join(img_dir, f"f{fi:02d}_{condition}.png")
                if not os.path.exists(img_path):
                    cv2.imwrite(img_path, gray)
            for pname in pipelines:
                mode = ""
                if pname == "adaptive" and hasattr(ocr_module, "choose_mode"):
                    mode = choose_mode(analyze_image(gray))
                for seed in seeds:
                    if (fi, condition, pname, seed) in done:
                        continue
                    t0 = time.perf_counter()
                    processed = PIPELINES[pname](gray)
                    prep_time = time.perf_counter() - t0
                    img = Image.fromarray(processed).convert("RGB")
                    torch.manual_seed(_seed_for(seed, fi, ci))
                    t1 = time.perf_counter()
                    try:
                        pred = model(img)
                    except Exception as exc:  # pragma: no cover
                        pred = f"ERROR: {exc}"
                    rec_time = time.perf_counter() - t1
                    cer = compute_cer(pred, gt)
                    exact = normalize_latex(pred) == normalize_latex(gt)
                    rec = {
                        "formula_id": fi,
                        "category": category,
                        "condition": condition,
                        "pipeline": pname,
                        "seed": seed,
                        "selected_mode": mode,
                        "ground_truth": gt,
                        "prediction": pred,
                        "exact_match": bool(exact),
                        "cer": round(cer, 4),
                        "prep_time_s": round(prep_time, 4),
                        "rec_time_s": round(rec_time, 3),
                    }
                    records.append(rec)
                    done.add((fi, condition, pname, seed))
                    partial_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                partial_file.flush()
                if pname == pipelines[-1]:
                    print(f"f{fi:02d} {condition:6s} готово "
                          f"({time.time() - t_start:.0f} с)", flush=True)
    partial_file.close()

    # ---------- агрегация ----------
    summary = {
        "meta": {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "n_formulas": len(formulas),
            "conditions": conditions,
            "pipelines": pipelines,
            "seeds": seeds,
            "total_images": len(formulas) * len(conditions),
            "total_runs": len(records),
            "pix2tex_version": getattr(pix2tex, "__version__", ""),
            "torch_version": torch.__version__,
        },
        "by_pipeline": {},
        "by_condition": {},
        "by_category": {},
        "modes": {},
        "records": [],
    }
    for pname in pipelines:
        summary["by_pipeline"][pname] = _aggregate(
            [r for r in records if r["pipeline"] == pname]
        )
        summary["by_condition"][pname] = {
            cond: _aggregate([r for r in records
                              if r["pipeline"] == pname and r["condition"] == cond])
            for cond in conditions
        }
        summary["by_category"][pname] = {
            cat: _aggregate([r for r in records
                             if r["pipeline"] == pname and r["category"] == cat])
            for cat in sorted({r["category"] for r in records})
        }
    if "adaptive" in pipelines:
        for cond in conditions:
            counts = {}
            for r in records:
                if r["pipeline"] == "adaptive" and r["condition"] == cond:
                    counts[r["selected_mode"]] = counts.get(r["selected_mode"], 0) + 1
            summary["modes"][cond] = dict(sorted(counts.items()))

    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "results.csv"), "w", encoding="utf-8",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    # ---------- markdown-отчёт ----------
    lines = ["# Результаты эксперимента по предобработке изображений", ""]
    lines.append(f"- формул: {len(formulas)}; условий: {len(conditions)}; "
                 f"изображений: {len(formulas) * len(conditions)}; "
                 f"повторов (seed): {len(seeds)}; запусков OCR: {len(records)};")
    lines.append(f"- дата запуска: {summary['meta']['generated_at']}; "
                 f"pix2tex {summary['meta']['pix2tex_version']}, "
                 f"torch {torch.__version__}.")
    lines.append("")
    lines.append("## Exact Match и CER по условиям")
    lines.append("")
    lines.append("| Условие | " + " | ".join(
        f"{p}: Exact, % / CER" for p in pipelines) + " |")
    lines.append("|---" * (len(pipelines) + 1) + "|")
    for cond in conditions:
        row = [CONDITION_TITLES.get(cond, cond)]
        for p in pipelines:
            s = summary["by_condition"][p][cond]
            row.append(f"{s['accuracy']:.1f} / {s['cer']:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    row = ["**Итого**"]
    for p in pipelines:
        s = summary["by_pipeline"][p]
        row.append(f"**{s['accuracy']:.1f} / {s['cer']:.3f}**")
    lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    lines.append("## Сводка по пайплайнам")
    lines.append("")
    lines.append("| Пайплайн | Exact Match, % | Std по seed, п.п. | Средний CER | "
                 "Время OCR, с | Время предобработки, с |")
    lines.append("|---|---|---|---|---|---|")
    for p in pipelines:
        s = summary["by_pipeline"][p]
        lines.append(f"| {PIPELINE_TITLES.get(p, p)} | {s['accuracy']:.1f} | "
                     f"{s['accuracy_std']:.1f} | {s['cer']:.3f} | {s['rec_time']:.3f} | "
                     f"{s['prep_time']:.3f} |")
    lines.append("")
    lines.append("## Exact Match, % по категориям формул")
    lines.append("")
    lines.append("| Категория | " + " | ".join(
        f"{p}: Exact, %" for p in pipelines) + " |")
    lines.append("|---" * (len(pipelines) + 1) + "|")
    for cat in sorted({r["category"] for r in records}):
        row = [CATEGORY_TITLES.get(cat, cat)]
        for p in pipelines:
            row.append(f"{summary['by_category'][p][cat]['accuracy']:.1f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    if summary["modes"]:
        lines.append("## Режим, выбранный адаптивным пайплайном")
        lines.append("")
        lines.append("| Условие | " + " | ".join(
            MODE_TITLES.get(m, m) for m in sorted({k for v in summary["modes"].values() for k in v})) + " |")
        all_modes = sorted({k for v in summary["modes"].values() for k in v})
        lines.append("|---" * (len(all_modes) + 1) + "|")
        for cond in conditions:
            row = [CONDITION_TITLES.get(cond, cond)]
            for m in all_modes:
                row.append(str(summary["modes"][cond].get(m, 0)))
            lines.append("| " + " | ".join(row) + " |")
        lines.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ---------- графики ----------
    colors = {"baseline": "#c0392b", "full": "#f39c12", "adaptive": "#2980b9"}
    x = np.arange(len(conditions))
    width = 0.8 / max(1, len(pipelines))
    for metric, title, ylabel, fname, fmt in (
        ("accuracy", "Точность распознавания (Exact Match, %)", "%",
         "accuracy_by_condition.png", "{:.0f}"),
        ("cer", "Средняя ошибка распознавания (CER)", "доля",
         "cer_by_condition.png", "{:.2f}"),
    ):
        fig, ax = plt.subplots(figsize=(9, 4.5))
        all_vals = [summary["by_condition"][p][c][metric]
                    for p in pipelines for c in conditions]
        if metric == "accuracy":
            ax.set_ylim(0, 105)
            label_offset = 1.5
        else:
            top = max(all_vals)
            ax.set_ylim(0, top * 1.18)
            label_offset = top * 0.025
        for k, p in enumerate(pipelines):
            vals = [summary["by_condition"][p][c][metric] for c in conditions]
            bars = ax.bar(x + (k - (len(pipelines) - 1) / 2) * width, vals,
                          width, label=PIPELINE_TITLES.get(p, p),
                          color=colors.get(p, None))
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2,
                        b.get_height() + label_offset,
                        fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([CONDITION_TITLES[c] for c in conditions])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=160)
        plt.close(fig)

    # ---------- демонстрационные картинки ----------
    try:
        demo_fi = 0
        fig, axes = plt.subplots(2, 5, figsize=(16, 4.6))
        plt.rcParams["mathtext.fontset"] = "cm"
        for ci, cond in enumerate(CONDITIONS):
            name = f"f{demo_fi:02d}_clean.png" if cond == "clean" else \
                f"f{demo_fi:02d}_{cond}.png"
            img = cv2.imread(os.path.join(img_dir, name),
                             cv2.IMREAD_GRAYSCALE)
            axes[0, ci].imshow(img, cmap="gray", vmin=0, vmax=255)
            axes[0, ci].set_title(CONDITION_TITLES[cond], fontsize=10)
            axes[0, ci].axis("off")
            proc = preprocess_adaptive(img)
            axes[1, ci].imshow(proc, cmap="gray", vmin=0, vmax=255)
            axes[1, ci].axis("off")
        axes[0, 0].set_ylabel("вход", fontsize=10)
        axes[1, 0].set_ylabel("после", fontsize=10)
        fig.suptitle("Искажения (верхний ряд) и результат адаптивной "
                     "предобработки (нижний ряд)", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "degradation_examples.png"), dpi=160)
        plt.close(fig)
    except Exception as exc:  # pragma: no cover
        print("Не удалось построить демонстрационную картинку:", exc)

    print("\nГотово. Результаты в:", out_dir)
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0,
                        help="использовать только первые N формул")
    parser.add_argument("--out", default="results",
                        help="папка для результатов (относительно experiments/)")
    parser.add_argument("--pipelines", nargs="*", default=None,
                        choices=list(PIPELINES.keys()))
    parser.add_argument("--conditions", nargs="*", default=None,
                        choices=CONDITIONS)
    parser.add_argument("--seeds", nargs="*", type=int, default=[11, 22, 33],
                        help="seed-ы генерации pix2tex (повторы)")
    parser.add_argument("--resume", action="store_true",
                        help="продолжить прерванный запуск (records.jsonl)")
    run(parser.parse_args())
