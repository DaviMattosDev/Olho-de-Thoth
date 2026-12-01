import json
import math
import stat
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

IMAGE_FORMATS = ("JPEG", "PNG", "WEBP", "AVIF", "GIF", "BMP", "TIFF")
MAX_PIXELS = 50_000_000
VIDEO_DEMUXERS = "mov,matroska,webm,avi"
VIDEO_INPUT_OPTIONS = ["-protocol_whitelist", "file", "-format_whitelist", VIDEO_DEMUXERS]


class MediaError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Media:
    kind: str
    mime: str | None
    tags: dict
    frames: Iterable[tuple[float | None, Image.Image]]
    samples_requested: int
    first_frame_only: bool = False


def _check_dimensions(width: int, height: int) -> None:
    if width <= 0 or height <= 0:
        raise MediaError("invalid_media", "O arquivo não contém dimensões de imagem válidas.")
    if width * height > MAX_PIXELS:
        raise MediaError("media_too_large", "O arquivo excede o limite de 50 megapixels por quadro.")


def _read_image(path: Path) -> Media:
    with Image.open(path, formats=IMAGE_FORMATS) as image:
        _check_dimensions(*image.size)
        image.load()
        tags = {name.lower(): value for name, value in image.info.items()}
        try:
            software = image.getexif().get(305)
            if software:
                tags["exif_software"] = software
        except (OSError, TypeError, ValueError, SyntaxError):
            pass  # Uma tag EXIF danificada não invalida os pixels.
        oriented = ImageOps.exif_transpose(image)
        mime = Image.MIME.get(image.format)
        return Media("image", mime, tags, [(None, oriented)], 1, bool(getattr(image, "is_animated", False)))


def _duration(value: str | None) -> float:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return 0.0
    return seconds if math.isfinite(seconds) and seconds > 0 else 0.0


def _sample_times(duration: float, count: int, frame_rate: str) -> list[float]:
    if not duration:
        return [0.0]
    try:
        fps = float(Fraction(frame_rate))
    except (ValueError, ZeroDivisionError, OverflowError):
        fps = 0.0
    if fps > 0 and math.isfinite(duration * fps):
        # Seek just before a frame boundary so short clips include their last frame.
        frame_count = max(1, round(duration * fps))
        count = min(count, frame_count)
        return [
            max(0.0, math.floor((index + 0.5) * frame_count / count) / fps - 0.0005)
            for index in range(count)
        ]
    return [(index + 0.5) / count * duration for index in range(count)]


def _video_frames(path: Path, stream_index: int, times: list[float]):
    for seconds in times:
        cmd = [
            "ffmpeg", "-v", "error", "-nostdin", *VIDEO_INPUT_OPTIONS,
            "-ss", f"{seconds:.6f}", "-threads", "2", "-i", str(path),
            "-map", f"0:{stream_index}", "-frames:v", "1",
            "-vf", "scale='min(iw,1280)':'min(ih,1280)':force_original_aspect_ratio=decrease",
            "-threads", "1", "-c:v", "png", "-f", "image2pipe", "pipe:1",
        ]
        try:
            result = subprocess.run(cmd, capture_output=True, timeout=6, check=True)
            with Image.open(BytesIO(result.stdout), formats=["PNG"]) as image:
                frame = image.convert("RGB")
        except (OSError, subprocess.SubprocessError):
            continue
        yield seconds, frame


def _read_video(path: Path, max_frames: int) -> Media:
    cmd = [
        "ffprobe", "-v", "error", *VIDEO_INPUT_OPTIONS, "-select_streams", "V:0",
        "-show_entries",
        "format=format_name,duration:format_tags=encoder,software,creation_tool,major_brand:"
        "stream=index,width,height,duration,avg_frame_rate:stream_tags=encoder,software,creation_tool",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=8, check=True)
        probe = json.loads(result.stdout)
    except FileNotFoundError as error:
        with path.open("rb") as stream:
            header = stream.read(12)
        is_video = (
            header.startswith(b"\x1a\x45\xdf\xa3")
            or (header.startswith(b"RIFF") and header[8:12] == b"AVI ")
            or header[4:8] in {b"ftyp", b"moov", b"wide", b"mdat", b"free", b"skip", b"styp", b"uuid"}
        )
        if not is_video:
            raise MediaError("invalid_media", "Formato de mídia não suportado ou arquivo corrompido.") from error
        raise MediaError("video_tools_unavailable", "Instale FFmpeg e ffprobe para analisar vídeos.") from error
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise MediaError("invalid_media", "Formato de mídia não suportado ou arquivo corrompido.") from error
    streams = probe.get("streams", [])
    if not streams:
        raise MediaError("invalid_media", "O arquivo não contém uma faixa de vídeo compatível.")

    stream = streams[0]
    _check_dimensions(stream.get("width", 0), stream.get("height", 0))
    container = probe.get("format", {})
    times = _sample_times(
        _duration(stream.get("duration")) or _duration(container.get("duration")),
        max_frames, stream.get("avg_frame_rate", "0/1"),
    )
    tags = {name.lower(): value for name, value in (stream.get("tags") or {}).items()}
    tags.update({name.lower(): value for name, value in (container.get("tags") or {}).items()})
    demuxers = set(container.get("format_name", "").split(","))
    mime = None
    if "mov" in demuxers:
        mime = "video/quicktime" if tags.get("major_brand", "").strip() == "qt" else "video/mp4"
    elif "avi" in demuxers:
        mime = "video/avi"
    return Media("video", mime, tags, _video_frames(path, stream["index"], times), len(times))


def read_media(path: Path, max_frames: int) -> Media:
    try:
        details = path.stat()
    except OSError as error:
        raise MediaError("missing_media", "O arquivo de mídia não está acessível.") from error
    if not stat.S_ISREG(details.st_mode) or not details.st_size:
        raise MediaError("invalid_media", "Informe um arquivo de mídia com conteúdo.")
    try:
        return _read_image(path)
    except UnidentifiedImageError:
        return _read_video(path, max_frames)
    except Image.DecompressionBombError as error:
        raise MediaError("media_too_large", "A imagem excede o limite de pixels.") from error
    except (OSError, SyntaxError) as error:
        raise MediaError("invalid_media", "A imagem está corrompida ou não pôde ser lida.") from error
