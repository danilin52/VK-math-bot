import os, uuid, requests, asyncio
from dotenv import load_dotenv
from vkbottle import Bot
from ocr import FormulaRecognizer
from solver import MathSolver
from renderer import FormulaRenderer

load_dotenv()
TOKEN = os.getenv("VK_TOKEN")
if not TOKEN:
    raise ValueError("Токен не найден в .env!")

bot = Bot(token=TOKEN)
recognizer = FormulaRecognizer()
solver = MathSolver()

@bot.on.message(text="/start")
async def start_handler(message):
    await message.answer(
        "Привет! Я математический бот.\n\n"
        "Отправь фото с формулой - я решу её пошагово.\n\n"
        "Поддерживаю:\n"
        "• Пределы\n"
        "• Интегралы (определённые и неопределённые)\n"
        "• Производные\n"
        "• Алгебраические уравнения\n"
        "• Обыкновенные дифференциальные уравнения\n"
        "• Суммы рядов и проверка сходимости\n"
    )

@bot.on.message(text="/help")
async def help_handler(message):
    await message.answer(
        "Просто отправь фото с формулой - я покажу пошаговое решение!"
    )

async def upload_image_to_vk(bot, peer_id: int, img_path: str,
                               max_retries: int = 3, timeout: int = 20):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Загрузка картинки, попытка {attempt}/{max_retries}...")
            server_data = await bot.api.photos.get_messages_upload_server(
                peer_id=peer_id
            )
            with open(img_path, "rb") as f:
                resp = requests.post(
                    server_data.upload_url,
                    files={"photo": f},
                    timeout=timeout
                )
                resp.raise_for_status()
                upload_json = resp.json()
            saved = await bot.api.photos.save_messages_photo(
                photo=upload_json["photo"],
                server=upload_json["server"],
                hash=upload_json["hash"]
            )
            photo_obj_vk = saved[0]
            attachment = f"photo{photo_obj_vk.owner_id}_{photo_obj_vk.id}"
            print(f"Картинка загружена: {attachment}")
            return attachment
        except requests.exceptions.Timeout:
            print(f"Таймаут на попытке {attempt}, {'повторяем...' if attempt < max_retries else 'сдаёмся.'}")
            if attempt < max_retries:
                await asyncio.sleep(2)
        except Exception as e:
            print(f"Ошибка загрузки (попытка {attempt}): {e}")
            if attempt < max_retries:
                await asyncio.sleep(2)
    return None

@bot.on.message(attachment="photo")
async def photo_handler(message):
    await message.answer("⏳ Получаю фото...")
    try:
        photo_obj = message.attachments[-1].photo
        if not photo_obj.sizes:
            await message.answer("Ошибка: нет доступных размеров фото")
            return
        photo_url = photo_obj.sizes[-1].url
        uid = uuid.uuid4().hex[:8]
        input_path = f"input_{uid}.png"
        output_path = f"answer_{uid}.png"
        try:
            r = requests.get(photo_url, timeout=15)
            r.raise_for_status()
            with open(input_path, "wb") as f:
                f.write(r.content)
        except Exception as e:
            await message.answer(f"Не удалось скачать фото: {e}")
            return
        await message.answer("🔍 Распознаю формулу...")
        latex_expr = await asyncio.to_thread(recognizer.recognize, input_path)
        if not latex_expr:
            await message.answer(
                "Не удалось распознать формулу.\n"
                "Попробуйте сфотографировать чётче на белом фоне."
            )
            return
        await message.answer("🧮 Решаю пошагово...")
        steps_latex, answer = await asyncio.to_thread(
            solver.solve_with_steps, latex_expr
        )
        img_result = await asyncio.to_thread(
            FormulaRenderer.create_steps_image, steps_latex, output_path
        )
        if img_result and os.path.getsize(img_result) > 1000:
            attachment = await upload_image_to_vk(
                bot, message.peer_id, img_result,
                max_retries=3, timeout=20
            )
            if attachment:
                await message.answer("✅ Пошаговое решение:", attachment=attachment)
            else:
                await message.answer(
                    f"⚠️ Не удалось загрузить картинку на ВКонтакте.\n"
                    f"Ответ: {answer}"
                )
        else:
            await message.answer(f"Решение: {answer}")
    except Exception as e:
        await message.answer(f"Произошла ошибка: {e}")
        print(f"Ошибка в photo_handler: {e}")
    finally:
        for path in (input_path, output_path):
            try:
                if os.path.exists(path):
                    os.remove(path)
            except Exception:
                pass

if __name__ == "__main__":
    print("Бот запущен!")
    bot.run_forever()