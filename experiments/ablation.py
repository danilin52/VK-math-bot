"""Абляционное исследование шагов предобработки OCR (выбор состава пайплайна).

На подвыборке из 8 формул (по одной-две на категорию) и 5 условий искажений
сравниваются 18 конфигураций предобработки: отдельные шаги (контраст,
шумоподавление, CLAHE, бинаризация Оцу, адаптивная бинаризация, повышение
резкости, обрезка, масштабирование, выравнивание наклона) и их комбинации.
Искажения здесь сильнее, чем в основном эксперименте (ocr_experiment.py):
это нужно, чтобы отчётливее проявилась роль отдельных шагов.

Запуск:
    python experiments/ablation.py
    python experiments/ablation.py --out ablation_results --resume
"""

import argparse
import json
import os
import re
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

FORMULAS = [
    ("limit", r"\lim_{x \to 0} \frac{\sin x}{x}"),
    ("limit", r"\lim_{x \to \infty} \left(1+\frac{1}{x}\right)^{x}"),
    ("integral", r"\int_{1}^{3} x^{3}\,dx"),
    ("integral", r"\int_{0}^{\pi} \sin x\,dx"),
    ("equation", r"x^{2}-5x+6=0"),
    ("equation", r"x^{2}-1=0"),
    ("series", r"\sum_{n=1}^{\infty} \frac{1}{n^{2}}"),
    ("simplify", r"\frac{x^{2}-1}{x-1}"),
]
CONDS = ["clean", "blur", "noise", "lowres", "photo"]
COND_TITLES = {
    "clean": "чистое",
    "blur": "размытие",
    "noise": "шум",
    "lowres": "низкое разрешение",
    "photo": "имитация фото",
}
SEED = 7


def render(latex, path, fs=24):
    plt.rcParams["mathtext.fontset"] = "cm"
    fig = plt.figure(figsize=(8, 2))
    fig.text(0.5, 0.5, "$" + latex + "$", fontsize=fs, color="black",
             ha="center", va="center")
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25,
                facecolor="white")
    plt.close(fig)


def degrade(gray, cond, seed):
    """Сильные искажения для абляции (см. docstring модуля)."""
    rng = np.random.default_rng(seed)
    if cond == "clean":
        return gray
    if cond == "blur":
        return cv2.GaussianBlur(gray, (5, 5), 1.5)
    if cond == "noise":
        noise = rng.normal(0, 18, gray.shape).astype(np.float32)
        out = gray.astype(np.float32) * 0.55 + 25 + noise
        return np.clip(out, 0, 255).astype(np.uint8)
    if cond == "lowres":
        return cv2.resize(gray, None, fx=0.4, fy=0.4,
                          interpolation=cv2.INTER_AREA)
    if cond == "photo":
        h, w = gray.shape
        pad = int(0.18 * max(h, w))
        canvas = cv2.copyMakeBorder(gray, pad, pad, pad, pad,
                                    cv2.BORDER_CONSTANT, value=250)
        hh, ww = canvas.shape
        angle = float(rng.uniform(-4.5, 4.5))
        m = cv2.getRotationMatrix2D((ww / 2, hh / 2), angle, 1.0)
        rot = cv2.warpAffine(canvas, m, (ww, hh),
                             flags=cv2.INTER_LINEAR, borderValue=250)
        src = np.float32([[0, 0], [ww, 0], [ww, hh], [0, hh]])
        j = 0.03 * min(hh, ww)
        dst = src + rng.uniform(-j, j, src.shape).astype(np.float32)
        persp_m = cv2.getPerspectiveTransform(src, dst)
        persp = cv2.warpPerspective(rot, persp_m, (ww, hh),
                                    flags=cv2.INTER_LINEAR, borderValue=250)
        gx = np.linspace(float(rng.uniform(0.70, 0.85)), 1.0, ww).reshape(1, ww)
        gy = np.linspace(1.0, float(rng.uniform(0.80, 0.95)), hh).reshape(hh, 1)
        illum = (gx * gy).astype(np.float32)
        out = persp.astype(np.float32) * illum
        out = cv2.GaussianBlur(out, (3, 3), 0.8)
        out = out + rng.normal(0, 8, out.shape)
        out = np.clip(out, 0, 255).astype(np.uint8)
        ok, enc = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 55])
        return cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    raise ValueError(cond)


# ---------------------- Отдельные шаги предобработки ----------------------

def contrast(img):
    return cv2.convertScaleAbs(img, alpha=1.2, beta=20)


def denoise(img):
    return cv2.fastNlMeansDenoising(img, None, h=10, templateWindowSize=7,
                                    searchWindowSize=21)


def clahe(img):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)


def otsu(img):
    img = cv2.medianBlur(img, 3)
    _, out = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def adapt_thresh(img):
    return cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY, 41, 12)


def unsharp(img):
    blur = cv2.GaussianBlur(img, (0, 0), 1.5)
    return cv2.addWeighted(img, 1.6, blur, -0.6, 0)


def estimate_skew(img):
    _, binary = cv2.threshold(img, 0, 255,
                              cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if int(binary.sum()) == 0:
        return 0.0
    h, w = binary.shape

    def score(angle):
        if abs(angle) < 1e-6:
            r = binary
        else:
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            r = cv2.warpAffine(binary, m, (w, h), flags=cv2.INTER_NEAREST,
                               borderValue=0)
        rows = r.sum(axis=1).astype(np.float64)
        return float(np.var(rows))

    base = score(0.0)
    best_angle, best = 0.0, base
    for ang in np.arange(-8.0, 8.01, 0.5):
        if abs(ang) < 1e-6:
            continue
        val = score(float(ang))
        if val > best:
            best, best_angle = val, float(ang)
    if best < base * 1.05:
        return 0.0
    return best_angle


def deskew(img):
    ang = estimate_skew(img)
    if abs(ang) >= 0.5:
        h, w = img.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
        img = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_CUBIC,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=255)
    return img


def crop_pad(img, pad=24):
    blur = cv2.GaussianBlur(img, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(mask > 0)
    if len(xs) < 30:
        return img
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = img[y0:y1 + 1, x0:x1 + 1]
    return cv2.copyMakeBorder(crop, pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=255)


def upscale(img):
    h, w = img.shape[:2]
    scale = 1.0
    if h < 120:
        scale = max(scale, 120 / h)
    if w < 240:
        scale = max(scale, 240 / w)
    if scale > 1.01:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_CUBIC)
    return img


PIPELINES = {
    "base": lambda g: contrast(g),
    "denoise": lambda g: contrast(denoise(g)),
    "clahe": lambda g: contrast(clahe(g)),
    "otsu": lambda g: otsu(contrast(g)),
    "adapt": lambda g: adapt_thresh(g),
    "unsharp": lambda g: contrast(unsharp(g)),
    "crop": lambda g: contrast(crop_pad(g)),
    "upscale": lambda g: contrast(upscale(crop_pad(g))),
    "deskew": lambda g: contrast(deskew(g)),
    "full_gray": lambda g: contrast(upscale(crop_pad(deskew(clahe(denoise(g)))))),
    "full_otsu": lambda g: otsu(contrast(upscale(crop_pad(deskew(clahe(denoise(g))))))),
    "full_adapt": lambda g: adapt_thresh(upscale(crop_pad(deskew(clahe(denoise(g)))))),
    "dn_otsu": lambda g: otsu(contrast(denoise(g))),
    "dn_adapt": lambda g: adapt_thresh(denoise(g)),
    "clahe_otsu": lambda g: otsu(contrast(clahe(g))),
    "clahe_adapt": lambda g: adapt_thresh(clahe(g)),
    "dn_clahe_otsu": lambda g: otsu(contrast(clahe(denoise(g)))),
    "dn_clahe_adapt": lambda g: adapt_thresh(clahe(denoise(g))),
}


def normalize_latex(s):
    if not s:
        return ""
    s = s.replace("$", "")
    for cmd in ("\\textstyle", "\\displaystyle", "\\scriptstyle", "\\,", "\\!",
                "\\;", "\\:", "\\quad", "\\qquad", "\\left", "\\right",
                "\\limits"):
        s = s.replace(cmd, "")
    s = re.sub(r"\\operatorname\*?\s*\{\s*lim\s*\}", r"\\lim", s)
    s = re.sub(r"\\mathrm\{d\}", "d", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace(" ", "").replace("~", "").replace("{", "").replace("}", "")
    return s


def levenshtein(a, b):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="ablation_results",
                        help="папка для результатов (относительно experiments/)")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_dir = args.out if os.path.isabs(args.out) else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), args.out)
    os.makedirs(out_dir, exist_ok=True)
    img_dir = os.path.join(out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)
    rec_path = os.path.join(out_dir, "records.json")

    records = []
    if args.resume and os.path.exists(rec_path):
        records = json.load(open(rec_path, encoding="utf-8"))
    done = {(r["f"], r["cond"], r["tag"]) for r in records}
    if args.resume:
        print(f"Продолжение: загружено {len(records)} записей")

    from pix2tex.cli import LatexOCR
    model = LatexOCR()
    t_start = time.time()
    for fi, (cat, gt) in enumerate(FORMULAS):
        path = os.path.join(img_dir, f"clean_{fi}.png")
        render(gt, path)
        clean = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        for ci, cond in enumerate(CONDS):
            gray = degrade(clean, cond, seed=1000 + fi * 10 + ci)
            for tag, fn in PIPELINES.items():
                if (fi, cond, tag) in done:
                    continue
                out = fn(gray)
                torch.manual_seed(SEED * 1000 + fi * 10 + ci)
                try:
                    pred = model(Image.fromarray(out).convert("RGB"))
                except Exception:
                    pred = "ERR"
                gt_n = normalize_latex(gt)
                out_n = normalize_latex(pred)
                cer = levenshtein(gt_n, out_n) / max(1, len(gt_n))
                records.append(dict(f=fi, cat=cat, cond=cond, tag=tag, pred=pred,
                                    cer=round(cer, 4), exact=bool(cer == 0)))
            json.dump(records, open(rec_path, "w", encoding="utf-8"),
                      ensure_ascii=False)
        print(f"formula {fi} done, elapsed {time.time() - t_start:.0f}s, "
              f"records {len(records)}", flush=True)

    # ---------- сводка ----------
    lines = ["# Абляция шагов предобработки", ""]
    lines.append(f"Формул: {len(FORMULAS)}; условий: {len(CONDS)}; "
                 f"пайплайнов: {len(PIPELINES)}; запусков: {len(records)}. "
                 f"Дата: {datetime.now().strftime('%Y-%m-%d %H:%M')}.")
    lines.append("")
    lines.append("| Пайплайн | " + " | ".join(COND_TITLES[c] for c in CONDS)
                 + " | Итого, % | CER |")
    lines.append("|---" * (len(CONDS) + 3) + "|")
    total_acc = {}
    total_cer = {}
    table = {}
    for tag in PIPELINES:
        row = [tag]
        vals = []
        for cond in CONDS:
            rs = [r for r in records if r["tag"] == tag and r["cond"] == cond]
            acc = 100 * sum(r["exact"] for r in rs) / max(1, len(rs))
            table[(tag, cond)] = acc
            vals += rs
            row.append(f"{acc:.1f}")
        acc = 100 * sum(r["exact"] for r in vals) / max(1, len(vals))
        cer = sum(r["cer"] for r in vals) / max(1, len(vals))
        total_acc[tag] = acc
        total_cer[tag] = cer
        row.append(f"**{acc:.1f}**")
        row.append(f"{cer:.3f}")
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    # ---------- график: итоговая точность и CER ----------
    order = sorted(PIPELINES, key=lambda t: -total_acc[t])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    accs = [total_acc[t] for t in order]
    axes[0].barh(order[::-1], accs[::-1], color="#2980b9")
    axes[0].set_xlabel("Exact Match, %")
    axes[0].set_title("Итоговая точность по 18 пайплайнам")
    axes[0].set_xlim(0, 100)
    for i, v in enumerate(accs[::-1]):
        axes[0].text(v + 1, i, f"{v:.1f}", va="center", fontsize=8)
    axes[0].grid(axis="x", alpha=0.3)
    cers = [total_cer[t] for t in order]
    axes[1].barh(order[::-1], cers[::-1], color="#e67e22")
    axes[1].set_xlabel("Средний CER")
    axes[1].set_title("Средняя ошибка CER")
    axes[1].grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation_summary.png"), dpi=160)
    plt.close(fig)

    print("\n".join(lines))


if __name__ == "__main__":
    main()
