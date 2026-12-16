from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agx_cli as ga
import vertex_gateway as vg


class GatewayModelAttributionTests(unittest.TestCase):
    def _make_server(self) -> tuple[vg.VertexThreadingHTTPServer, int, list[dict[str, object]]]:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "transport": "webchannel",
            "feature_mode": "",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {
            "logged_in": True,
            "agent_supported": True,
            "available_models": [
                {
                    "id": "95a4c0abcba24364",
                    "title": "Carbon",
                    "description": "4 Carbon",
                    "mode_category": "MODE_CATEGORY_ULTRA",
                },
                {
                    "id": "797f3d0293f288ad",
                    "title": "Neon",
                    "description": "4 Neon",
                    "mode_category": "MODE_CATEGORY_PRO",
                },
                {
                    "id": "56fdd199312815e2",
                    "title": "4 Hydrogen",
                    "description": "4 Hydrogen",
                    "mode_category": "MODE_CATEGORY_FAST",
                },
            ],
        }
        logs: list[dict[str, object]] = []

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck; SAPISID=sap", dict(fake_state)

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store(), on_log=logs.append)  # type: ignore[arg-type]
        return srv, srv.server_port, logs

    def test_openai_non_stream_and_stream_emit_attribution_headers_and_logs(self) -> None:
        srv, port, logs = self._make_server()
        observed_calls: list[dict[str, object]] = []

        def _fake_turn(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
            observed_calls.append({
                "model": kwargs.get("model"),
                "mode_id": kwargs.get("mode_id"),
                "effort": kwargs.get("effort"),
                "transport": kwargs.get("transport"),
                "feature_mode": kwargs.get("feature_mode"),
            })
            snap = {
                "text": "OK",
                "thoughts": ["checking"],
                "responseId": "r_attr_1",
                "phase": "COMPLETED",
                "phases": ["COMPLETED"],
                "modelAttributionName": "4 Carbon High",
                "resolvedModeCategory": "MODE_CATEGORY_ULTRA",
            }
            if callable(kwargs.get("on_frame")):
                kwargs["on_frame"](snap, {})  # type: ignore[misc]
            return {"ok": True, "http_status": "200", "channel": "webchannel", "summary": snap}

        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_fake_turn):
                # 1) Non-streaming OpenAI chat completion with reasoning_effort="high"
                req1 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-carbon",
                        "reasoning_effort": "high",
                        "stream": False,
                        "messages": [{"role": "user", "content": "hi"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req1, timeout=10) as r1:
                    self.assertEqual(r1.status, 200)
                    self.assertEqual(r1.headers.get("X-Agx-Actual-Model"), "4 Carbon High")
                    self.assertEqual(r1.headers.get("X-Agx-Resolved-Category"), "MODE_CATEGORY_ULTRA")
                    self.assertEqual(r1.headers.get("X-Agx-Transport"), "webchannel")
                    self.assertIn("X-Agx-Actual-Model", r1.headers.get("Access-Control-Expose-Headers") or "")
                    body1 = json.loads(r1.read().decode("utf-8"))
                    self.assertEqual(body1["choices"][0]["message"]["content"], "OK")

                # 2) Streaming OpenAI chat completion with tools (should default to chat & expose headers)
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-carbon",
                        "reasoning_effort": "high",
                        "stream": True,
                        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {"type": "object"}}}],
                        "messages": [{"role": "user", "content": "hi"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req2, timeout=10) as r2:
                    self.assertEqual(r2.status, 200)
                    self.assertEqual(r2.headers.get("X-Agx-Actual-Model"), "4 Carbon High")
                    self.assertEqual(r2.headers.get("X-Agx-Resolved-Category"), "MODE_CATEGORY_ULTRA")
                    self.assertEqual(r2.headers.get("X-Agx-Transport"), "webchannel")
                    raw_sse = r2.read().decode("utf-8")
                    self.assertIn("data: [DONE]", raw_sse)

            self.assertEqual(len(observed_calls), 2)
            self.assertEqual(observed_calls[0]["mode_id"], "95a4c0abcba24364")
            self.assertEqual(observed_calls[0]["effort"], "high")
            self.assertEqual(observed_calls[0]["transport"], "webchannel")
            self.assertEqual(observed_calls[1]["feature_mode"], "chat")
            self.assertEqual(observed_calls[1]["effort"], "high")

            self.assertEqual(len(logs), 2)
            for entry in logs:
                self.assertEqual(entry["model"], "gemini-4-carbon")
                self.assertEqual(entry["actual_model"], "4 Carbon High")
                self.assertEqual(entry["resolved_category"], "MODE_CATEGORY_ULTRA")
                self.assertEqual(entry["effort"], "high")
                self.assertEqual(entry["transport"], "webchannel")
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
