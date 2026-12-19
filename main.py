import os, uuid, requests, asyncio
from dotenv import load_dotenv
from vkbottle import Bot
from ocr import FormulaRecognizer
from solver import MathSolver, TASK_TITLES
from renderer import FormulaRenderer
from database import HistoryDB

load_dotenv()
TOKEN = os.getenv("VK_TOKEN")
if not TOKEN:
    raise ValueError("Токен не найден в .env!")

bot = Bot(token=TOKEN)
recognizer = FormulaRecognizer()
solver = MathSolver()
history = HistoryDB()

SOURCE_LABELS = {"photo": "фото", "text": "текст"}
_MAX_HISTORY = 10
_MAX_TEXT_LEN = 300

START_TEXT = (
    "Привет! Я математический бот. 🤖\n\n"
    "Я распознаю формулы с фото и решаю их пошагово:\n"
    "• Пределы\n"
    "• Интегралы (определённые и неопределённые)\n"
    "• Производные\n"
    "• Алгебраические уравнения\n"
    "• Обыкновенные дифференциальные уравнения\n"
    "• Суммы рядов и проверка сходимости\n"
    "• Упрощение выражений\n\n"
    "Как пользоваться:\n"
    "1. Отправьте фото или скриншот формулы.\n"
    "2. Или введите формулу текстом (LaTeX), например:\n"
    "   x^2-5x+6=0\n"
    "   \\int_0^1 x^2 dx\n"
    "   \\lim_{x \\to 0} \\frac{\\sin x}{x}\n\n"
    "Команды:\n"
    "/history — история ваших решений\n"
    "/stats — статистика по решённым задачам\n"
    "/help — справка"
)

HELP_TEXT = (
    "📖 Справка\n\n"
    "📷 Фото: отправьте фото или скриншот с формулой.\n"
    "Чем чётче и контрастнее изображение, тем выше точность распознавания.\n\n"
    "⌨️ Текст: введите формулу в LaTeX или упрощённо:\n"
    "• x^2-5x+6=0\n"
    "• \\frac{x^2-1}{x-1}\n"
    "• \\int_0^1 x^2 dx\n"
    "• \\frac{d}{dx}(x^3+2x)\n"
    "• lim_{x->0} sin(x)/x\n"
    "• \\sum_{n=1}^{\\infty} 1/n^2\n\n"
    "Команды:\n"
    "/history — последние 10 решений\n"
    "/stats — статистика по типам задач"
)


def _shorten(text: str, limit: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= limit else text[:limit - 1] + "…"


def format_history(records: list) -> str:
    if not records:
        return (
            "📜 История пуста.\n"
            "Отправьте фото или текст с формулой — и решённые задачи появятся здесь."
        )
    lines = [f"📜 Последние решения (показано {len(records)}):"]
    for i, rec in enumerate(records, 1):
        title = TASK_TITLES.get(rec["task_type"], rec["task_type"])
        source = SOURCE_LABELS.get(rec["source"], rec["source"])
        ts = rec["created_at"][5:16]
        lines.append(
            f"{i}. [{ts}] {title} ({source})\n"
            f"   {_shorten(rec['input_text'], 70)}\n"
            f"   Ответ: {_shorten(rec['answer'], 50)}"
        )
    return "\n".join(lines)


def format_stats(stats: dict) -> str:
    if not stats["total"]:
        return "📊 Статистика пока пуста — решите первую задачу!"
    lines = [
        "📊 Статистика:",
        f"Всего решено задач: {stats['total']}",
        "По типам:",
    ]
    for task_type, count in stats["by_type"].items():
        title = TASK_TITLES.get(task_type, task_type)
        lines.append(f"• {title}: {count}")
    lines.append(f"Первое решение: {stats['first_at']}")
    lines.append(f"Последнее решение: {stats['last_at']}")
    return "\n".join(lines)


def looks_like_formula(text: str) -> bool:
    hints = set("\\^_=+-*/()[]{}<>0123456789")
    return any(ch in hints for ch in text)


@bot.on.message(text="/start")
async def start_handler(message):
    await message.answer(START_TEXT)


@bot.on.message(text="/help")
async def help_handler(message):
    await message.answer(HELP_TEXT)


@bot.on.message(text="/history")
async def history_handler(message):
    try:
        records = await asyncio.to_thread(
            history.get_history, message.from_id, _MAX_HISTORY
        )
        await message.answer(format_history(records))
    except Exception as e:
        print(f"Ошибка /history: {e}")
        await message.answer("⚠️ Не удалось получить историю решений.")


@bot.on.message(text="/stats")
async def stats_handler(message):
    try:
        stats = await asyncio.to_thread(history.get_stats, message.from_id)
        await message.answer(format_stats(stats))
    except Exception as e:
        print(f"Ошибка /stats: {e}")
        await message.answer("⚠️ Не удалось получить статистику.")


async def upload_image_to_vk(bot, peer_id: int, img_path: str,
                               max_retries: int = 3, timeout: int = 20):
    for attempt in range(1, max_retries + 1):
        try:
            print(f"Загрузка картинки, попытка {attempt}/{max_retries}...")
            server_data = await bot.api.photos.get_messages_upload_server(
                peer_id=peer_id
            )
            def _upload():
                with open(img_path, "rb") as f:
                    resp = requests.post(
                        server_data.upload_url,
                        files={"photo": f},
                        timeout=timeout
                    )
                    resp.raise_for_status()
                    return resp.json()
            upload_json = await asyncio.to_thread(_upload)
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


async def send_solution(message, latex_expr: str, source: str) -> None:
    """Решает задачу, отправляет пошаговое решение и сохраняет его в историю."""
    await message.answer("🧮 Решаю пошагово...")
    result = await asyncio.to_thread(solver.solve_task, latex_expr)
    steps_latex = result["steps"]
    answer = result["answer"]

    if answer == "Error":
        await message.answer(
            "❌ Не удалось решить задачу.\n"
            f"Распознанная формула: {_shorten(latex_expr, 200)}\n"
            "Проверьте запись формулы или отправьте более чёткое фото."
        )
        return

    output_path = f"answer_{uuid.uuid4().hex[:8]}.png"
    try:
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
    finally:
        try:
            if os.path.exists(output_path):
                os.remove(output_path)
        except Exception:
            pass

    if result["ok"]:
        try:
            await asyncio.to_thread(
                history.add_record, message.from_id, source,
                latex_expr, result["task_type"], answer
            )
        except Exception as e:
            print(f"Не удалось сохранить запись в историю: {e}")


@bot.on.message(attachment="photo")
async def photo_handler(message):
    await message.answer("⏳ Получаю фото...")
    input_path = None
    try:
        photo_obj = message.attachments[-1].photo
        if not photo_obj.sizes:
            await message.answer("Ошибка: нет доступных размеров фото")
            return
        photo_url = photo_obj.sizes[-1].url
        input_path = f"input_{uuid.uuid4().hex[:8]}.png"
        def _download():
            r = requests.get(photo_url, timeout=15)
            r.raise_for_status()
            with open(input_path, "wb") as f:
                f.write(r.content)
        try:
            await asyncio.to_thread(_download)
        except Exception as e:
            await message.answer(f"Не удалось скачать фото: {e}")
            return
        await message.answer("🔍 Распознаю формулу...")
        latex_expr = await asyncio.to_thread(recognizer.recognize, input_path)
        if not latex_expr:
            await message.answer(
                "Не удалось распознать формулу.\n"
                "Попробуйте сфотографировать чётче на белом фоне "
                "или введите формулу текстом."
            )
            return
        await send_solution(message, latex_expr, source="photo")
    except Exception as e:
        await message.answer(f"Произошла ошибка: {e}")
        print(f"Ошибка в photo_handler: {e}")
    finally:
        try:
            if input_path and os.path.exists(input_path):
                os.remove(input_path)
        except Exception:
            pass


@bot.on.message()
async def text_handler(message):
    text = (message.text or "").strip()
    if not text or message.attachments:
        return
    if text.startswith("/"):
        await message.answer(
            "Неизвестная команда.\n"
            "Доступные команды: /start, /help, /history, /stats"
        )
        return
    if not looks_like_formula(text):
        await message.answer(
            "Похоже, это не формула. 🤔\n"
            "Отправьте фото с формулой или введите её текстом, например:\n"
            "x^2-5x+6=0\n"
            "\\int_0^1 x^2 dx\n"
            "\\lim_{x \\to 0} \\frac{\\sin x}{x}"
        )
        return
    latex_expr = MathSolver.prepare_text_input(text)
    if len(latex_expr) > _MAX_TEXT_LEN:
        await message.answer(
            "⚠️ Формула слишком длинная — сократите запись до 300 символов."
        )
        return
    await send_solution(message, latex_expr, source="text")


if __name__ == "__main__":
    print("Бот запущен!")
    bot.run_forever()
