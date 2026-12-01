import shutil
import subprocess
from os import PathLike
from pathlib import Path
from tempfile import TemporaryDirectory

from .media import read_media
from .signals import metadata_evidence, provenance_evidence, visible_disclosure
from .visual import MODEL_NAME, MODEL_REVISION, VisualUnavailable, score_frame, visual_model


def analyze_media(
    source: str | PathLike[str] | bytes,
    *,
    max_video_frames: int = 8,
    visual_threshold: float = 0.90,
    visual: bool = True,
    ocr: bool = True,
) -> dict:
    """Analisa um arquivo local ou seus bytes e retorna um resultado serializável em JSON."""
    if not isinstance(max_video_frames, int) or not 1 <= max_video_frames <= 16:
        raise ValueError("max_video_frames deve ser um inteiro entre 1 e 16.")
    if not 0.5 < visual_threshold <= 1.0:
        raise ValueError("visual_threshold deve ser maior que 0.5 e até 1.0.")

    options = (max_video_frames, visual_threshold, visual, ocr)
    if isinstance(source, bytes):
        with TemporaryDirectory(prefix="thoth-") as directory:
            path = Path(directory) / "media"
            path.write_bytes(source)
            return _analyze(path, *options)
    return _analyze(Path(source).resolve(), *options)


def _analyze(path: Path, max_frames: int, threshold: float, visual: bool, ocr: bool) -> dict:
    media = read_media(path, max_frames)
    provenance_status, credentials = provenance_evidence(path, media.mime)
    metadata = metadata_evidence(media.tags)
    evidence = credentials + metadata

    model = None
    visual_status = "disabled"
    if visual:
        try:
            model = visual_model()
            visual_status = "ready"
        except VisualUnavailable as error:
            visual_status = str(error)
    tesseract = shutil.which("tesseract") if ocr else None
    ocr_status = "ready" if tesseract else ("unavailable" if ocr else "disabled")
    samples = []
    frames_decoded = 0
    ocr_frames = 0
    if model is not None or tesseract:
        for seconds, frame in media.frames:
            frames_decoded += 1
            if model is not None:
                try:
                    score = score_frame(model, frame)
                    samples.append({"time_seconds": seconds, "score": score})
                except VisualUnavailable as error:
                    visual_status = str(error)
                    model = None
            if tesseract:
                try:
                    detected = visible_disclosure(tesseract, frame)
                    ocr_frames += 1
                    if detected:
                        evidence.append({"type": "visible_text", "code": "ai_disclosure", "time_seconds": seconds})
                except (OSError, subprocess.SubprocessError):
                    ocr_status = "failed"
                    tesseract = None

    if visual_status == "ready":
        visual_status = ("complete" if len(samples) == media.samples_requested
                         else "partial" if samples else "no_frames")
    if ocr_status == "ready":
        ocr_status = ("complete" if ocr_frames == media.samples_requested
                      else "partial" if ocr_frames else "no_frames")
    hits = [sample for sample in samples if sample["score"] >= threshold]
    for sample in hits:
        evidence.append({"type": "visual_model", "code": "synthetic_appearance", **sample})

    if credentials and provenance_status == "trusted":
        verdict = "ai_provenance"
    elif metadata or credentials or len(hits) >= (1 if media.kind == "image" else 2):
        verdict = "ai_indications"
    else:
        verdict = "inconclusive"
    return {
        "schema_version": 1,
        "media_type": media.kind,
        "verdict": verdict,
        "evidence": evidence,
        "checks": {
            "content_credentials": provenance_status,
            "visible_text": ocr_status,
            "first_frame_only": media.first_frame_only,
            "frames_requested": media.samples_requested,
            "frames_decoded": frames_decoded,
            "visual": {
                "status": visual_status,
                "model": MODEL_NAME,
                "revision": MODEL_REVISION,
                "threshold": threshold,
                "samples": samples,
            },
        },
    }
