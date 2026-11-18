from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import httpx2

from scripts import check_agent_evidence as smoke


class SmokeInputTests(unittest.TestCase):
    def test_noninteractive_credentials_do_not_prompt(self):
        with patch.dict(os.environ, {"LOCALLIFE_SMOKE_TOKEN": "test-secret"}), \
             patch.object(smoke.sys.stdin, "isatty", return_value=False), \
             patch.object(smoke, "getpass", side_effect=AssertionError("prompt")):
            self.assertEqual(smoke.read_inputs(1), ("test-secret", 1))

    def test_noninteractive_missing_inputs_fail_without_prompt(self):
        for env, shop_id in (({}, 1), ({"LOCALLIFE_SMOKE_TOKEN": "test-secret"}, None)):
            with self.subTest(shop_id=shop_id), \
                 patch.dict(os.environ, env, clear=True), \
                 patch.object(smoke.sys.stdin, "isatty", return_value=False):
                with self.assertRaises(RuntimeError):
                    smoke.read_inputs(shop_id)

    def test_invalid_shop_id_is_rejected(self):
        with patch.dict(os.environ, {"LOCALLIFE_SMOKE_TOKEN": "test-secret"}):
            for shop_id in (0, -1, True):
                with self.subTest(shop_id=shop_id), self.assertRaises(RuntimeError):
                    smoke.read_inputs(shop_id)

    def test_interactive_input_remains_hidden(self):
        with patch.dict(os.environ, {}, clear=True), \
             patch.object(smoke.sys.stdin, "isatty", return_value=True), \
             patch.object(smoke, "getpass", return_value=" secret ") as prompt, \
             patch("builtins.input", return_value="1"):
            self.assertEqual(smoke.read_inputs(), ("secret", 1))
            prompt.assert_called_once()

    def test_invalid_interactive_shop_id_does_not_echo_input(self):
        with patch.dict(os.environ, {"LOCALLIFE_SMOKE_TOKEN": "test-secret"}), \
             patch.object(smoke.sys.stdin, "isatty", return_value=True), \
             patch("builtins.input", return_value="accidentally-pasted-secret"):
            with self.assertRaises(RuntimeError) as error:
                smoke.read_inputs()
            self.assertNotIn("accidentally-pasted-secret", str(error.exception))

    def test_invalid_json_is_reported_without_response_body(self):
        response = httpx2.Response(200, text="sensitive-body", request=httpx2.Request("GET", "http://test"))
        with self.assertRaisesRegex(RuntimeError, "合法 JSON") as error:
            smoke.require_success(response)
        self.assertNotIn("sensitive-body", str(error.exception))


class SmokeFlowTests(unittest.IsolatedAsyncioTestCase):
    async def test_report_preserves_sources_and_excludes_secrets(self):
        for nonempty in (False, True):
            with self.subTest(nonempty=nonempty):
                def handler(request):
                    path = request.url.path
                    if path == "/api/health":
                        return httpx2.Response(200, json={"success": True, "data": {"name": "LocalLife"}})
                    if path == "/api/shop/of/name":
                        return httpx2.Response(200, json={"success": True, "data": [{"id": 1}]})
                    if path == "/api/user/me":
                        if not request.headers.get("Authorization"):
                            return httpx2.Response(401)
                        self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
                        return httpx2.Response(200, json={"success": True, "data": {"id": 1}})
                    self.assertEqual(path, "/api/shop/1/evidence")
                    self.assertEqual(request.headers["Authorization"], "Bearer test-secret")
                    items = [{
                        "id": 23, "title": "Test", "excerpt": "private-note-body",
                        "author": {"id": 1},
                        "source": {"kind": "user_blog", "reference": "blog:23", "url": "/blog-detail.html?id=23"},
                        "untrustedUserContent": True, "merchantVerified": False,
                    }] if nonempty else []
                    return httpx2.Response(200, json={"success": True, "data": {
                        "shop": {"id": 1}, "items": items, "current": 1, "limitations": ["Unverified"],
                    }})

                real_client = httpx2.AsyncClient
                def client_factory(**kwargs):
                    return real_client(**kwargs, transport=httpx2.MockTransport(handler))

                with tempfile.TemporaryDirectory() as folder:
                    report = Path(folder) / "smoke.json"
                    output = StringIO()
                    with patch.object(smoke.httpx2, "AsyncClient", side_effect=client_factory), \
                         patch.object(smoke, "REPORT_PATH", report), \
                         patch.dict(os.environ, {"LOCALLIFE_SMOKE_TOKEN": "test-secret"}), \
                         redirect_stdout(output):
                        await smoke.main(1)
                    raw = report.read_text(encoding="utf-8")
                    data = json.loads(raw)
                    self.assertEqual(data["result"], "passed_nonempty" if nonempty else "passed_empty_only")
                    self.assertEqual(data["evidence_count"], int(nonempty))
                    if nonempty:
                        self.assertEqual(data["sources"][0]["reference"], "blog:23")
                        self.assertEqual(data["sources"][0]["url"], "/blog-detail.html?id=23")
                    for secret in ("test-secret", "private-note-body"):
                        self.assertNotIn(secret, raw + output.getvalue())


if __name__ == "__main__":
    unittest.main()
