import hashlib
import math
import os
import shutil
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

MODEL_NAME = "TensorFold/Detectra v3"
MODEL_REVISION = "d8709d3c39aa69ab862748badce0d4a06e90bf4c"
MODEL_URL = f"https://huggingface.co/TensorFold/detectra-v1/resolve/{MODEL_REVISION}/model.onnx"
MODEL_SHA256 = "1414b9aafaa01a644ed706224973f09b53a1388282104409862df9893b1b962b"
MODEL_BYTES = 43_684_258
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SESSION_LOCK = Lock()


class VisualUnavailable(RuntimeError):
    pass


def _model_path() -> Path:
    override = os.environ.get("THOTH_MODEL_PATH")
    if override:
        return Path(override).expanduser()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return cache / "olho-de-thoth" / f"detectra-{MODEL_REVISION[:7]}.onnx"


def _valid_weights(path: Path) -> bool:
    try:
        if path.stat().st_size != MODEL_BYTES:
            return False
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == MODEL_SHA256
    except OSError:
        return False


def download_model_cli() -> None:
    path = _model_path()
    if _valid_weights(path):
        print(path)
        return
    temp_path = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(MODEL_URL, timeout=30) as response:
            with NamedTemporaryFile(dir=path.parent, delete=False) as target:
                temp_path = Path(target.name)
                shutil.copyfileobj(response, target, length=1024 * 1024)
        if not _valid_weights(temp_path):
            raise VisualUnavailable("O arquivo baixado não corresponde aos pesos publicados.")
        temp_path.replace(path)
    except (OSError, VisualUnavailable) as error:
        raise SystemExit(f"Falha ao preparar o modelo visual: {error}") from error
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    print(path)


@lru_cache(maxsize=1)
def _load_session(path: Path):
    if not path.is_file():
        raise VisualUnavailable("weights_missing")
    if not _valid_weights(path):
        raise VisualUnavailable("weights_invalid")
    try:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    except Exception as error:
        raise VisualUnavailable("runtime_unavailable") from error


def visual_model():
    with SESSION_LOCK:
        return _load_session(_model_path())


def score_frame(model, frame: Image.Image) -> float:
    rgb = ImageOps.fit(frame.convert("RGB"), (440, 440), method=Image.Resampling.BILINEAR)
    rgb = rgb.crop((28, 28, 412, 412))
    pixels = (np.asarray(rgb, dtype=np.float32) / 255 - MEAN) / STD
    tensor = np.ascontiguousarray(pixels.transpose(2, 0, 1)[None, ...])
    try:
        logit = float(model.run(["logit"], {"pixel_values": tensor})[0][0, 0])
    except Exception as error:
        raise VisualUnavailable("inference_failed") from error
    if not math.isfinite(logit):
        raise VisualUnavailable("inference_failed")
    exp = math.exp(-abs(logit))
    return 1 / (1 + exp) if logit >= 0 else exp / (1 + exp)
