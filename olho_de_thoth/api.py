from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from anyio import CapacityLimiter, open_file, to_thread
from fastapi import FastAPI, HTTPException, Request

from . import MediaError, analyze_media

MAX_UPLOAD_BYTES = 64 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.analysis_slots = CapacityLimiter(2)
    yield


app = FastAPI(title="Olho de Thoth", version="1", lifespan=lifespan)


@app.post(
    "/v1/analyze",
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
    }}},
)
async def analyze_upload(request: Request) -> dict:
    content_length = request.headers.get("content-length")
    if content_length is not None:
        try:
            declared_size = int(content_length)
        except ValueError as error:
            raise HTTPException(400, "Content-Length inválido.") from error
        if declared_size < 0:
            raise HTTPException(400, "Content-Length inválido.")
        if declared_size > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "O arquivo excede o limite de upload de 64 MiB.")

    with TemporaryDirectory(prefix="thoth-upload-") as directory:
        path = Path(directory) / "media"
        received = 0
        async with await open_file(path, "wb") as stream:
            async for chunk in request.stream():
                received += len(chunk)
                if received > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, "O arquivo excede o limite de upload de 64 MiB.")
                await stream.write(chunk)
        if not received:
            raise HTTPException(400, "Envie os bytes da imagem ou do vídeo no corpo da requisição.")

        try:
            return await to_thread.run_sync(analyze_media, path, limiter=request.app.state.analysis_slots)
        except MediaError as error:
            status = {
                "media_too_large": 413,
                "video_tools_unavailable": 503,
            }.get(error.code, 415)
            raise HTTPException(status, {"code": error.code, "message": str(error)}) from error
