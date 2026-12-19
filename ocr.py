"""Распознавание математических формул с адаптивной предобработкой изображения.

Модуль содержит:
- функции анализа качества изображения (шум, фон, освещённость, резкость,
  размер, наклон);
- функции предобработки (шумоподавление, CLAHE, бинаризация Оцу и адаптивная
  бинаризация, выравнивание наклона, обрезка фона, масштабирование);
- адаптивный алгоритм preprocess_adaptive, выбирающий обработку по
  результатам анализа изображения;
- класс FormulaRecognizer, использующий модель pix2tex (LatexOCR).

Адаптивный алгоритм (обоснование шагов — в experiments/ablation.py
и experiments/ocr_experiment.py):
    clean   (чистый скриншот)      -> повышение контраста;
    noise   (равномерный шум)      -> CLAHE + контраст + бинаризация Оцу;
    blur    (размытие)             -> шумоподавление + CLAHE + адаптивная
    lowres  (низкое разрешение)       бинаризация (метод Гаусса);
    photo   (фотоподобные искажения) -> CLAHE + повышение контраста (без
                                        бинаризации, чтобы не терять штрихи).
"""

import threading

import cv2
import numpy as np
from PIL import Image
from pix2tex.cli import LatexOCR

# ---------------------- Параметры адаптивного алгоритма ----------------------
NOISE_THRESHOLD = 3.0            # оценка шума (MAD), выше — изображение зашумлено
BG_WHITE_THRESHOLD = 250.0       # 90-й перцентиль яркости; ниже — фон не белый
ILLUMINATION_THRESHOLD = 15.0    # перепад яркости фона между квадрантами
SHARPNESS_THRESHOLD = 350.0      # дисперсия лапласиана; ниже — изображение размыто
MIN_HEIGHT = 155                 # высота меньше — изображение низкого разрешения
MIN_WIDTH = 180                  # ширина меньше — изображение низкого разрешения
CROP_PADDING = 24                # белые поля вокруг обрезанной формулы
DESKEW_MAX_ANGLE = 8.0           # диапазон поиска угла наклона, градусы
DESKEW_MIN_ANGLE = 0.5           # минимальный значимый угол поворота

MODE_TITLES = {
    "clean": "чистое изображение",
    "blur": "размытие",
    "noise": "равномерный шум",
    "lowres": "низкое разрешение",
    "photo": "фотоподобные искажения",
}

# ---------------------- Загрузка и анализ изображения ----------------------


def load_grayscale(image_path: str) -> np.ndarray:
    """Читает изображение в оттенках серого, корректно обрабатывая альфа-канал.

    Полупрозрачные PNG-скриншоты накладываются на белый фон (иначе прозрачные
    области стали бы чёрными после перевода в градации серого).
    """
    img = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Не удалось прочитать изображение: {image_path}")
    if img.ndim == 3:
        if img.shape[2] == 4:
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            bgr = img[:, :, :3].astype(np.float32)
            img = (bgr * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return gray


def estimate_noise(gray: np.ndarray) -> float:
    """Оценка уровня шума по фоновым (ярким) пикселям.

    Используется робастная оценка через медианное абсолютное отклонение (MAD):
    sigma = 1.4826 * median(|I - median(I)|). Для чистого скриншота с белым
    фоном оценка близка к нулю, для зашумлённого изображения — растёт.
    """
    bright = gray[gray >= np.percentile(gray, 60)]
    if bright.size < 50:
        return 0.0
    med = float(np.median(bright))
    mad = float(np.median(np.abs(bright.astype(np.float32) - med)))
    return 1.4826 * mad


def estimate_background(gray: np.ndarray) -> float:
    """Яркость фона (90-й перцентиль): у скриншота ~255, у фото меньше."""
    return float(np.percentile(gray, 90))


def estimate_illumination(gray: np.ndarray) -> float:
    """Неравномерность освещения: перепад яркости фона между квадрантами."""
    h, w = gray.shape[:2]
    values = []
    for ys in (slice(0, max(1, h // 2)), slice(h // 2, h)):
        for xs in (slice(0, max(1, w // 2)), slice(w // 2, w)):
            part = gray[ys, xs]
            if part.size:
                values.append(float(np.percentile(part, 85)))
    return (max(values) - min(values)) if values else 0.0


def estimate_sharpness(gray: np.ndarray) -> float:
    """Оценка резкости: дисперсия отклика лапласиана."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def estimate_skew(gray: np.ndarray, max_angle: float = DESKEW_MAX_ANGLE,
                  step: float = 0.5) -> float:
    """Оценка угла наклона текста по дисперсии горизонтальной проекции.

    Бинаризованное изображение поворачивается на углы из [-max_angle; +max_angle]
    с шагом step; выбирается угол, при котором дисперсия суммы пикселей по
    строкам максимальна (строки текста становятся горизонтальными).
    Если выигрыш относительно нулевого угла меньше 5 %, наклон не обнаружен.
    """
    _, binary = cv2.threshold(
        gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    if int(binary.sum()) == 0:
        return 0.0
    h, w = binary.shape

    def score(angle: float) -> float:
        if abs(angle) < 1e-6:
            rotated = binary
        else:
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            rotated = cv2.warpAffine(
                binary, m, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
            )
        rows = rotated.sum(axis=1).astype(np.float64)
        return float(np.var(rows))

    base = score(0.0)
    best_angle, best = 0.0, base
    steps = int(round(max_angle / step))
    for k in range(-steps, steps + 1):
        angle = k * step
        if abs(angle) < 1e-6:
            continue
        value = score(angle)
        if value > best:
            best, best_angle = value, angle
    if best < base * 1.05:
        return 0.0
    return float(best_angle)


def analyze_image(gray: np.ndarray) -> dict:
    """Вычисляет признаки качества изображения для адаптивного алгоритма."""
    h, w = gray.shape[:2]
    return {
        "noise": estimate_noise(gray),
        "background": estimate_background(gray),
        "illumination": estimate_illumination(gray),
        "sharpness": estimate_sharpness(gray),
        "height": int(h),
        "width": int(w),
    }


def choose_mode(info: dict) -> str:
    """Выбирает режим предобработки по признакам изображения.

    Порядок проверок важен:
      1. Малый размер -> lowres (у низкого разрешения резкость может быть
         высокой, поэтому проверка размера выполняется первой).
      2. Белый фон, нет шума, резкость в норме -> clean.
      3. Белый фон, нет шума, но низкая резкость -> blur.
      4. Шум есть, освещённость равномерная, резкость в норме -> noise
         (равномерный цифровой шум).
      5. Остальные случаи -> photo (неравномерное освещение, размытие,
         шум и геометрические искажения).
    """
    info = info or {}
    noisy = info.get("noise", 0.0) > NOISE_THRESHOLD
    white_bg = (info.get("background", 0.0) >= BG_WHITE_THRESHOLD
                and info.get("illumination", 0.0) <= ILLUMINATION_THRESHOLD)
    sharp = info.get("sharpness", 0.0) >= SHARPNESS_THRESHOLD
    small = (info.get("height", 10 ** 6) < MIN_HEIGHT
             or info.get("width", 10 ** 6) < MIN_WIDTH)
    if small:
        return "lowres"
    if not noisy and white_bg and sharp:
        return "clean"
    if not noisy and white_bg and not sharp:
        return "blur"
    if noisy and info.get("illumination", 0.0) <= ILLUMINATION_THRESHOLD and sharp:
        return "noise"
    return "photo"


# ---------------------- Шаги предобработки ----------------------

def apply_contrast(gray: np.ndarray) -> np.ndarray:
    """Линейное повышение контраста (как в базовой версии бота)."""
    return cv2.convertScaleAbs(gray, alpha=1.2, beta=20)


def denoise(gray: np.ndarray) -> np.ndarray:
    """Шумоподавление нелокальным средним (Non-Local Means)."""
    return cv2.fastNlMeansDenoising(
        gray, None, h=10, templateWindowSize=7, searchWindowSize=21
    )


def apply_clahe(gray: np.ndarray) -> np.ndarray:
    """Адаптивное выравнивание гистограммы (CLAHE)."""
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    """Поворот изображения на угол angle (градусы) с белым фоном."""
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(
        gray, m, (w, h), flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT, borderValue=255
    )


def crop_to_content(gray: np.ndarray, pad: int = CROP_PADDING) -> np.ndarray:
    """Обрезает белые поля до ограничивающей рамки формулы и добавляет отступ."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ys, xs = np.where(mask > 0)
    if len(xs) < 30:
        return gray
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    crop = gray[y0:y1 + 1, x0:x1 + 1]
    return cv2.copyMakeBorder(crop, pad, pad, pad, pad,
                              cv2.BORDER_CONSTANT, value=255)


def upscale_if_small(gray: np.ndarray, min_h: int = 120,
                     min_w: int = 240) -> np.ndarray:
    """Увеличивает слишком маленькие изображения (кубическая интерполяция)."""
    h, w = gray.shape[:2]
    scale = 1.0
    if h < min_h:
        scale = max(scale, min_h / h)
    if w < min_w:
        scale = max(scale, min_w / w)
    if scale > 1.01:
        scale = min(scale, 4.0)
        gray = cv2.resize(gray, None, fx=scale, fy=scale,
                          interpolation=cv2.INTER_CUBIC)
    return gray


def binarize_otsu(gray: np.ndarray) -> np.ndarray:
    """Бинаризация методом Оцу после медианного фильтра."""
    gray = cv2.medianBlur(gray, 3)
    _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return out


def binarize_adaptive(gray: np.ndarray) -> np.ndarray:
    """Адаптивная бинаризация (метод Гаусса) для неравномерного освещения."""
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 41, 12
    )


def sharpen(gray: np.ndarray) -> np.ndarray:
    """Небольшое повышение резкости (unsharp mask)."""
    blur = cv2.GaussianBlur(gray, (0, 0), 1.5)
    return cv2.addWeighted(gray, 1.6, blur, -0.6, 0)


def heavy_binarize(gray: np.ndarray) -> np.ndarray:
    """Шумоподавление + CLAHE + адаптивная бинаризация (режимы blur/lowres)."""
    out = denoise(gray)
    out = apply_clahe(out)
    return binarize_adaptive(out)


# ---------------------- Конфигурации предобработки ----------------------

def preprocess_baseline(gray: np.ndarray) -> np.ndarray:
    """Базовая предобработка (как в первой версии бота): только контраст."""
    return apply_contrast(gray)


def preprocess_full(gray: np.ndarray) -> np.ndarray:
    """Полная предобработка без адаптации (для сравнения в эксперименте).

    Все шаги применяются всегда: шумоподавление -> CLAHE -> контраст ->
    выравнивание наклона -> обрезка -> масштабирование -> бинаризация Оцу.
    """
    out = denoise(gray)
    out = apply_clahe(out)
    out = apply_contrast(out)
    angle = estimate_skew(out)
    if abs(angle) >= DESKEW_MIN_ANGLE:
        out = rotate(out, angle)
    out = crop_to_content(out)
    out = upscale_if_small(out)
    out = binarize_otsu(out)
    return out


def preprocess_adaptive(gray: np.ndarray, mode: str = None) -> np.ndarray:
    """Адаптивная предобработка: набор шагов зависит от качества изображения.

    Если mode не передан, он определяется по результатам анализа изображения
    (analyze_image + choose_mode). Результат зависит только от одного
    изображения, поэтому функция потокобезопасна.
    """
    if mode is None:
        mode = choose_mode(analyze_image(gray))
    if mode == "clean":
        # чистый скриншот: мягкое повышение контраста (как в базовой версии)
        return apply_contrast(gray)
    if mode == "noise":
        # равномерный шум: CLAHE + контраст + бинаризация Оцу
        out = apply_clahe(gray)
        out = apply_contrast(out)
        return binarize_otsu(out)
    if mode == "photo":
        # фотоподобные искажения: CLAHE + контраст, без бинаризации
        return apply_contrast(apply_clahe(gray))
    # blur, lowres: шумоподавление + CLAHE + адаптивная бинаризация
    return heavy_binarize(gray)


# ---------------------- Класс распознавания ----------------------

class FormulaRecognizer:
    def __init__(self):
        print(" Загрузка модели распознавания формул...")
        self.model = LatexOCR()
        self._lock = threading.Lock()
        print("✅ Модель загружена!")

    def preprocess_image(self, image_path: str):
        """Читает изображение и выполняет адаптивную предобработку.

        Возвращает массив numpy (градации серого) и выбранный режим —
        без записи временных файлов на диск, что делает метод безопасным
        при параллельных запросах.
        """
        gray = load_grayscale(image_path)
        info = analyze_image(gray)
        mode = choose_mode(info)
        return preprocess_adaptive(gray, mode), mode

    def recognize(self, image_path: str):
        try:
            processed, mode = self.preprocess_image(image_path)
            print(f"🔍 Распознаю формулу (режим предобработки: {mode})...")
            img = Image.fromarray(processed).convert('RGB')
            with self._lock:
                latex_code = self.model(img)
            if not latex_code or len(latex_code.strip()) == 0:
                print("❌ Распознало пустую строку")
                return None
            print(f"✅ Распознано: {latex_code}")
            return latex_code
        except Exception as e:
            print(f"❌ Ошибка распознавания: {e}")
            import traceback
            traceback.print_exc()
            return None
