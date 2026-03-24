import os
import uuid
import requests
import whisper
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from http import HTTPStatus
from uuid import UUID

from pybotx import (
    Bot,
    BotAccountWithSecret,
    HandlerCollector,
    IncomingMessage,
    build_command_accepted_response,
)


model = whisper.load_model("small")


collector = HandlerCollector()

def get_extension(url: str) -> str:
    path = urlparse(url).path
    ext = os.path.splitext(path)[1]
    return ext if ext else ".bin"


async def handle_voice(message: IncomingMessage, bot: Bot):
    if not message.file:
        await bot.answer_message("Пришли голосовое сообщение")
        return

    file_url = message.file.url
    ext = get_extension(file_url)
    filename = f"{uuid.uuid4()}{ext}"

    await bot.answer_message("Скачиваю файл...")

    try:
        response = requests.get(file_url)
        response.raise_for_status()

        if "audio" not in response.headers.get("Content-Type", ""):
            await bot.answer_message("Это не аудиофайл")
            return

        with open(filename, "wb") as f:
            f.write(response.content)

    except Exception as e:
        await bot.answer_message(f"Ошибка скачивания: {e}")
        return

    await bot.answer_message("Распознаю голос...")

    try:
        result = model.transcribe(filename)
        text = result["text"].strip()
        if not text:
            text = "Не удалось распознать речь"

        await bot.answer_message(f"Текст:\n{text}")

    except Exception as e:
        await bot.answer_message(f"Ошибка распознавания: {e}")

    finally:
        if os.path.exists(filename):
            os.remove(filename)


@collector.default_message_handler
async def handle_message(message: IncomingMessage, bot: Bot) -> None:
    await handle_voice(message, bot)


bot = Bot(
    collectors=[collector],
    bot_accounts=[
        BotAccountWithSecret(
            id=UUID("bot_id"), 
            cts_url="cts_url",
            secret_key="secret_key",
        ),
    ],
)

app = FastAPI()

app.add_event_handler("startup", bot.startup)
app.add_event_handler("shutdown", bot.shutdown)


@app.post("/command")
async def command_handler(request: Request) -> JSONResponse:
    bot.async_execute_raw_bot_command(
        await request.json(),
        request_headers=request.headers,
    )
    return JSONResponse(
        build_command_accepted_response(),
        status_code=HTTPStatus.ACCEPTED,
    )

@app.get("/status")
async def status_handler(request: Request) -> JSONResponse:
    status = await bot.raw_get_status(
        dict(request.query_params),
        request_headers=request.headers,
    )
    return JSONResponse(status)
