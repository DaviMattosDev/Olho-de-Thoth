import importlib.util
import unittest
from io import BytesIO
from unittest.mock import patch

from PIL import Image, PngImagePlugin

if not all(importlib.util.find_spec(package) for package in ("fastapi", "httpx")):
    raise unittest.SkipTest("Dependências dos testes da API indisponíveis.")

from fastapi.testclient import TestClient
from olho_de_thoth.api import app


class TestMediaApi(unittest.TestCase):
    def test_upload_analyzes_binary_image_and_returns_json(self):
        output = BytesIO()
        tags = PngImagePlugin.PngInfo()
        tags.add_text("Software", "Stable Diffusion")
        Image.new("RGB", (100, 80), "white").save(output, format="PNG", pnginfo=tags)
        with patch.dict("os.environ", {"THOTH_MODEL_PATH": "/missing/detectra.onnx"}):
            with TestClient(app) as client:
                response = client.post("/v1/analyze", content=output.getvalue())
        self.assertEqual(response.status_code, 200)
        report = response.json()
        self.assertEqual(report["media_type"], "image")
        self.assertEqual(report["verdict"], "ai_indications")
        self.assertEqual(report["checks"]["visual"]["status"], "weights_missing")
        self.assertEqual(report["schema_version"], 1)

    def test_oversized_upload_is_rejected_with_and_without_content_length(self):
        with patch("olho_de_thoth.api.MAX_UPLOAD_BYTES", 8):
            with TestClient(app) as client:
                sized = client.post("/v1/analyze", content=b"123456789")
                streamed = client.post("/v1/analyze", content=iter([b"1234", b"56789"]))
        self.assertEqual(sized.status_code, 413)
        self.assertEqual(streamed.status_code, 413)

    def test_empty_or_invalid_media_replies_with_client_errors(self):
        with TestClient(app) as client:
            empty = client.post("/v1/analyze", content=b"")
            invalid = client.post("/v1/analyze", content=b"This is not an image or video.")
        self.assertEqual(empty.status_code, 400)
        self.assertEqual(invalid.status_code, 415)
        self.assertEqual(invalid.json()["detail"]["code"], "invalid_media")
