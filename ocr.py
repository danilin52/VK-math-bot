import cv2
import numpy as np
from PIL import Image
from pix2tex.cli import LatexOCR

class FormulaRecognizer:
    def __init__(self):
        print(" Загрузка модели распознавания формул...")
        self.model = LatexOCR()
        print("✅ Модель загружена!")

    def preprocess_image(self, image_path):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"Не удалось прочитать изображение: {image_path}")
        img = cv2.convertScaleAbs(img, alpha=1.2, beta=20)
        processed_path = "processed_formula.png"
        cv2.imwrite(processed_path, img)
        return processed_path

    def recognize(self, image_path):
        try:
            processed_path = self.preprocess_image(image_path)
            print(f"🔍 Распознаю формулу из {processed_path}...")
            img = Image.open(processed_path).convert('RGB')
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