import json
import os
import re
import subprocess
from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree

import c2pa
from PIL import Image

GENERATIVE_SOURCE_TYPES = {
    "trainedAlgorithmicMedia",
    "compositeWithTrainedAlgorithmicMedia",
}
IPTC_SOURCE = "{http://iptc.org/std/Iptc4xmpExt/2008-02-29/}DigitalSourceType"
RDF_RESOURCE = "{http://www.w3.org/1999/02/22-rdf-syntax-ns#}resource"
PUBLISHERS = (
    ("Stable Diffusion", r"stable diffusion"),
    ("ComfyUI", r"comfyui"),
    ("Midjourney", r"midjourney"),
    ("DALL·E", r"dall[- \u00b7]?e"),
    ("Adobe Firefly", r"adobe firefly"),
    ("OpenAI Sora", r"(?:openai )?sora"),
    ("Google Veo", r"(?:google )?veo"),
    ("Runway", r"runway gen[- ]?\d+"),
)
GENERATION_PARAMS = re.compile(
    r"^Steps:\s*\d+,\s*Sampler:\s*[^,\n]+,.*\bCFG scale:\s*\d"
    r".*\bSeed:\s*-?\d+",
    re.MULTILINE,
)
AI_DISCLOSURE = re.compile(
    r"\b(?:(?:generated|created)\s+(?:by|with)\s+(?:generative\s+)?(?:A\.?I|(?-i:A\.?(?:lI|l|1)))"
    r"|gerad[oa]\s+(?:por|com)\s+(?:inteligência\s+artificial|I\.?A))\b",
    re.IGNORECASE,
)


def _source_type(value) -> str | None:
    if not isinstance(value, str):
        return None
    for scheme in ("http", "https"):
        prefix = f"{scheme}://cv.iptc.org/newscodes/digitalsourcetype/"
        if value.startswith(prefix):
            source_type = value.removeprefix(prefix)
            if source_type in GENERATIVE_SOURCE_TYPES:
                return source_type
    return None


def _xmp_source(value) -> str | None:
    if not isinstance(value, (str, bytes)) or len(value) > 256_000:
        return None
    raw = value if isinstance(value, bytes) else value.encode("utf-8")
    if b"<!DOCTYPE" in raw or b"<!ENTITY" in raw or b"\x00" in raw:
        return None
    try:
        root = ElementTree.fromstring(raw)
    except (ElementTree.ParseError, ValueError):
        return None
    for node in root.iter():
        declared = (node.get(RDF_RESOURCE) or node.text) if node.tag == IPTC_SOURCE else node.get(IPTC_SOURCE)
        if declared:
            source = _source_type(declared.strip())
            if source:
                return source
    return None


def _comfy_workflow(value) -> bool:
    if not isinstance(value, str) or len(value) > 256_000 or not value.lstrip().startswith("{"):
        return False
    try:
        workflow = json.loads(value)
    except (ValueError, RecursionError):
        return False
    node_types = {
        node["class_type"]
        for node in workflow.values()
        if isinstance(node, dict) and isinstance(node.get("class_type"), str)
    }
    return bool(node_types & {"KSampler", "KSamplerAdvanced", "SamplerCustomAdvanced"}) and bool(
        node_types & {"VAEDecode", "VAEDecodeTiled", "VAEDecodeTiledVideo"}
    )


def metadata_evidence(tags: dict) -> list[dict]:
    evidence = []
    for field in ("exif_software", "software", "creation_tool", "encoder"):
        value = tags.get(field)
        if not isinstance(value, str) or len(value) > 128:
            continue
        for name, pattern in PUBLISHERS:
            if re.fullmatch(pattern + r"(?:[ -]v?\d[\w. -]*)?", value.strip(), re.IGNORECASE):
                entry = {"type": "metadata", "code": "generator_named", "generator": name}
                if entry not in evidence:
                    evidence.append(entry)
                break

    params = tags.get("parameters")
    if isinstance(params, str) and len(params) <= 32_000 and GENERATION_PARAMS.search(params):
        evidence.append({"type": "metadata", "code": "diffusion_parameters"})
    if _comfy_workflow(tags.get("prompt")):
        evidence.append({"type": "metadata", "code": "comfyui_workflow"})
    for field in ("xmp", "xml:com.adobe.xmp"):
        source = _xmp_source(tags.get(field))
        if source:
            evidence.append({"type": "metadata", "code": source})
            break
    return evidence


def provenance_evidence(path: Path, mime: str | None) -> tuple[str, list[dict]]:
    if mime not in {"image/jpeg", "image/png", "image/webp", "image/avif", "image/gif",
                    "image/tiff", "video/mp4", "video/quicktime", "video/avi"}:
        return "unsupported", []

    settings = {"verify": {
        "verify_after_reading": True,
        "verify_trust": True,
        "remote_manifest_fetch": False,
        "ocsp_fetch": False,
    }}
    anchors = []
    for kind, setting in (
        ("manifest", "THOTH_C2PA_TRUST_LIST"),
        ("tsa", "THOTH_C2PA_TSA_TRUST_LIST"),
    ):
        pem_path = os.environ.get(setting)
        if pem_path:
            try:
                pem = Path(pem_path).read_text(encoding="utf-8")
            except (OSError, UnicodeError):
                return "trust_list_unavailable", []
            anchors.append({"trust_kind": kind, "trust_anchors": pem})
    if anchors:
        settings["trust"] = {"anchors": anchors}
    try:
        with c2pa.Context.from_dict(settings) as context, path.open("rb") as stream:
            with c2pa.Reader(mime, stream, context=context) as reader:
                state = reader.get_validation_state()
                if state not in {"Trusted", "Valid"}:
                    return "invalid", []
                report = json.loads(reader.json())
    except c2pa.C2paError.ManifestNotFound:
        return "absent", []
    except (c2pa.C2paError, OSError, ValueError):
        return "unreadable", []

    manifest = report.get("manifests", {}).get(report.get("active_manifest"), {})
    sources = set()
    for assertion in manifest.get("assertions", []):
        if assertion.get("label") not in {"c2pa.actions", "c2pa.actions.v2"}:
            continue
        for action in assertion.get("data", {}).get("actions", []):
            source = _source_type(action.get("digitalSourceType") or "")
            if source:
                sources.add(source)
    status = "trusted" if state == "Trusted" else "untrusted"
    return status, [
        {"type": "content_credentials", "code": source, "trust": status} for source in sorted(sources)
    ]


def visible_disclosure(tesseract: str, frame: Image.Image) -> bool:
    preview = frame.convert("RGB")
    preview.thumbnail((1600, 1600))
    encoded = BytesIO()
    preview.save(encoded, format="PNG")
    result = subprocess.run(
        [tesseract, "stdin", "stdout", "--psm", "11", "-l", "eng"],
        input=encoded.getvalue(), capture_output=True, timeout=4, check=True,
    )
    return bool(AI_DISCLOSURE.search(result.stdout.decode("utf-8", errors="replace")))
