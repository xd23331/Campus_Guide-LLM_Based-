"""公开源码版独立测试；只使用合成资料，不需要本地权重或API Key。

使用说明（解压源码根目录，先安装requirements-embedding.txt）：
    .\\.venv\\Scripts\\python.exe -B -X utf8 -m unittest discover -s tests -p test_release.py -v
    测试在临时目录生成TXT解析和切分，使用模拟检索/HTTP传输验证问答边界。
    不访问学校原文、不读取真实配置、不联网、不调用付费模型。
    这些测试不能替代本地Embedding推理或委托方的实际模型质量验收。
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import rag
from app.document_store import load_documents
from app.embeddings import load_batch
from app.grounding import validate_answer
from app.llm import LLMError, LLMResult, ask
from app.llm_config import ConfigError, LLMSettings, load_settings, read_python_config
from app.main import create_app
from app.retrieval import SearchHit
from scripts.prepare_demo import prepare
from scripts.verify_day8 import validate_batch


class ReleaseTests(unittest.TestCase):
    """每个用例只修改自己的内存快照；全组共享只读合成资料。"""

    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="campus-public-test-")
        cls.root = Path(cls.temp.name)
        shutil.copytree(ROOT / "examples", cls.root / "examples")
        with contextlib.redirect_stdout(io.StringIO()):
            cls.summary = prepare(cls.root, documents_only=True)
        cls.documents = load_documents(cls.root / "data/processed")
        cls.batch = load_batch(cls.root / "data/chunks/chunks.json")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.app = create_app(self.root / "data/processed")
        self.client = TestClient(self.app, base_url="http://127.0.0.1")
        self.addCleanup(self.client.close)
        # 服务端配置读取器必须先替换；漏掉确认检查也不会读到真实密钥。
        self.config = patch("app.rag.load_settings", return_value=LLMSettings(
            "deepseek", "https://api.deepseek.com", "deepseek-flash", "***",
        ))
        self.mock_config = self.config.start()
        self.addCleanup(self.config.stop)
        self.hits = [SearchHit(i + 1, 0.9 - i * 0.1, chunk.model_copy(deep=True))
                     for i, chunk in enumerate(self.batch.chunks)]

    def preview(self):
        with patch("app.rag.retrieve_hits", return_value=self.hits):
            return self.client.post("/rag/preview", json={"question": "示例图书馆可以借几本书？"})

    def confirmed_body(self):
        return {
            "question": "示例图书馆可以借几本书？", "top_k": 3,
            "confirm_external_call": True, "preview_token": self.preview().json()["preview_token"],
        }

    def test_demo_contains_three_documents(self):
        self.assertEqual(self.summary["documents"], 3)
        self.assertFalse(self.summary["vectors"])
        self.assertEqual({d.document_id for d in self.documents},
                         {"demo_card", "demo_library", "demo_room"})

    def test_offsets_can_rebuild_every_document(self):
        result = validate_batch(self.batch, self.documents)
        self.assertEqual(result["documents"], 3)

    def test_demo_refuses_to_overwrite(self):
        original = (self.root / "data/chunks/chunks.json").read_bytes()
        with self.assertRaises(ValueError):
            prepare(self.root, documents_only=True)
        self.assertEqual(original, (self.root / "data/chunks/chunks.json").read_bytes())

    def test_health_and_home(self):
        self.assertEqual(self.client.get("/health").json(), {"status": "ok"})
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/assets/app.js").status_code, 200)

    def test_document_list_excludes_body(self):
        listing = self.client.get("/documents").json()
        self.assertEqual(len(listing), 3)
        self.assertTrue(all("text" not in item for item in listing))
        detail = self.client.get("/documents/demo_library").json()
        self.assertIn("8本图书", detail["text"])

    def test_unknown_document(self):
        self.assertEqual(self.client.get("/documents/missing").status_code, 404)

    def test_openapi_has_expected_interfaces(self):
        paths = self.client.get("/openapi.json").json()["paths"]
        self.assertTrue({"/health", "/documents", "/rag/preview", "/rag/ask", "/ask"} <= set(paths))

    def test_preview_does_not_read_config_or_call_llm(self):
        with patch("app.rag.ask") as model:
            response = self.preview()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json()["retrieved_chunks"]), 3)
        self.assertLessEqual(response.json()["context_characters"], 6000)
        self.mock_config.assert_not_called()
        model.assert_not_called()

    def test_unconfirmed_never_retrieves(self):
        with patch("app.rag.retrieve_hits") as retrieve:
            response = self.client.post("/rag/ask", json={"question": "测试问题"})
        self.assertEqual(response.status_code, 400)
        retrieve.assert_not_called()
        self.mock_config.assert_not_called()

    def test_invalid_parameters(self):
        for body in ({"question": " "}, {"question": "a" * 501},
                     {"question": "测试", "top_k": True},
                     {"question": "测试", "top_k": 9},
                     {"question": "测试", "api_key": "***"}):
            with self.subTest(fields=list(body)):
                self.assertEqual(self.client.post("/rag/preview", json=body).status_code, 422)

    def test_duplicate_json_fields_rejected(self):
        response = self.client.post("/rag/preview", content='{"question":"甲","question":"乙"}',
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 422)

    def test_cross_site_request_blocked(self):
        response = self.client.post("/rag/preview", json={"question": "测试"},
                                    headers={"Origin": "https://example.org"})
        self.assertEqual(response.status_code, 403)

    def test_nonlocal_host_blocked(self):
        self.assertEqual(self.client.get("/health", headers={"Host": "example.org"}).status_code, 400)

    def test_request_body_limit(self):
        response = self.client.post("/rag/preview", content=b"x" * (129 * 1024),
                                    headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)

    def test_preview_single_use_with_mock_answer(self):
        body = self.confirmed_body()
        chunk = self.hits[0].chunk
        raw = json.dumps({"status": "answered",
                          "citations": [{"label": "C1", "quote": chunk.text.split("\n")[0]}]},
                         ensure_ascii=False)
        with patch("app.rag.ask", return_value=LLMResult(raw, 0.01, 12, 8, 20)) as model:
            result = self.client.post("/rag/ask", json=body)
            repeated = self.client.post("/rag/ask", json=body)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["status"], "answered")
        self.assertEqual(repeated.status_code, 409)
        model.assert_called_once()

    def test_changed_question_cannot_reuse_snapshot(self):
        body = self.confirmed_body()
        body["question"] = "修改的问题"
        self.assertEqual(self.client.post("/rag/ask", json=body).status_code, 409)

    def test_mock_failure_does_not_echo_service_details(self):
        body = self.confirmed_body()
        with patch("app.rag.ask", side_effect=LLMError("PRIVATE-SERVICE-DETAIL")):
            response = self.client.post("/rag/ask", json=body)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("PRIVATE-SERVICE-DETAIL", response.text)

    def test_context_overflow_has_explicit_type_and_limit(self):
        hit = self.hits[0]
        huge = SearchHit(1, hit.score, hit.chunk.model_copy(update={"text": "假" * 6000}))
        with patch("app.rag.retrieve_hits", return_value=[huge]):
            response = self.client.post("/rag/preview", json={"question": "测试"})
        self.assertEqual(response.status_code, 503)
        detail = response.json()["detail"]
        self.assertEqual(detail["code"], "context_budget_exceeded")
        self.assertIn("6000", detail["message"])
        self.assertGreater(detail["context_characters"], 6000)

    def test_fabricated_quote_is_refused(self):
        _, candidates = rag.build_context(self.hits, 3)
        raw = json.dumps({"status": "answered", "citations": [{"label": "C1", "quote": "捏造规定"}]})
        result = validate_answer(raw, candidates)
        self.assertEqual(result.status, "refused")
        self.assertEqual(result.citations, [])

    def test_config_is_not_executed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.py"
            path.write_text('raise RuntimeError("不能执行")', encoding="utf-8")
            with self.assertRaises(ConfigError):
                read_python_config(path)

    def test_missing_config_with_empty_environment_has_no_key(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ConfigError):
                load_settings(Path(directory) / "missing.py", environ={})

    def test_llm_uses_mock_transport_only(self):
        calls = []

        def respond(request):
            calls.append(request)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "离线模拟答复"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5},
            })

        settings = LLMSettings("deepseek", "https://api.deepseek.com", "deepseek-flash", "***")
        result = ask(settings, "合成材料", "测试", transport=httpx.MockTransport(respond))
        self.assertEqual(result.answer, "离线模拟答复")
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.total_tokens, 5)


if __name__ == "__main__":
    unittest.main()
