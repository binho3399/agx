from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agx_cli as ga
import model_bridge as mb
import vertex_gateway as vg


def _extract_nonce_from_prompt(prompt: str) -> str:
    m = re.search(r"<agx_call_([0-9a-f]+)>", prompt)
    if not m:
        raise AssertionError(f"No tool nonce found in prompt: {prompt[:300]}")
    return m.group(1)


class Issue3GatewayToolTests(unittest.TestCase):
    def test_vertex_function_response_with_model_role_labelled_tool_result(self) -> None:
        body = {
            "contents": [
                {"role": "user", "parts": [{"text": "List files in repo"}]},
                {
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": "Need to run ls"},
                        {"functionCall": {"id": "c1", "name": "run_command", "args": {"cmd": "ls"}}},
                    ],
                },
                {
                    # agy sends functionResponse turns with role="model"
                    "role": "model",
                    "parts": [
                        {"thought": True, "text": ""},
                        {"functionResponse": {"id": "c1", "name": "run_command", "response": {"output": "README.md\nsrc/"}}},
                    ],
                },
                {"role": "user", "parts": [{"text": "Now read README.md"}]},
            ]
        }
        prompt = vg.vertex_contents_to_prompt(body)
        self.assertIn("[User]\nList files in repo", prompt)
        self.assertIn("[Model]\n[FunctionCall]", prompt)
        self.assertIn("[Tool Result]\n[FunctionResponse]", prompt)
        self.assertNotIn("[Model]\n[FunctionResponse]", prompt)

    def test_vertex_mixed_model_and_function_response_parts_split_cleanly(self) -> None:
        body = {
            "contents": [
                {"role": "user", "parts": [{"text": "Start"}]},
                {
                    "role": "model",
                    "parts": [
                        {"functionCall": {"name": "step1", "args": {}}},
                        {"functionResponse": {"name": "step1", "response": {"ok": True}}},
                    ],
                },
            ]
        }
        prompt = vg.vertex_contents_to_prompt(body)
        self.assertIn("[Model]\n[FunctionCall]", prompt)
        self.assertIn("[Tool Result]\n[FunctionResponse]", prompt)

    def test_directive_declares_unlimited_budget_and_forbids_code_reference(self) -> None:
        d = mb.build_tool_protocol_directive(
            [{"name": "read_file", "description": "Read", "parameters": {"type": "object"}}],
            nonce="deadbeef1234",
        )
        self.assertIn("UNLIMITED budget", d)
        self.assertIn("0 remaining tool calls", d)
        self.assertIn("?code_reference", d)

    def test_gateway_defaults_feature_mode_to_chat_when_tools_present(self) -> None:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "",  # empty / default (used to resolve to remy)
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "agent_supported": True, "available_models": []}
        observed_calls: list[dict[str, object]] = []

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        def _fake_turn(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
            observed_calls.append({"prompt": prompt, "feature_mode": kwargs.get("feature_mode")})
            if "<agx_call_" in prompt:
                nonce = _extract_nonce_from_prompt(prompt)
                open_tag, close_tag = mb.make_tool_tags(nonce)
                ans = f'{open_tag}{{"name":"read_file","arguments":{{"path":"README.md"}}}}{close_tag}'
            else:
                ans = "Plain chat reply"
            snap = {"text": ans, "thoughts": [], "responseId": "r1", "phase": "COMPLETED"}
            if callable(kwargs.get("on_frame")):
                kwargs["on_frame"](snap, {})  # type: ignore[misc]
            return {"ok": True, "http_status": "200", "summary": snap}

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_fake_turn):
                # With tools -> feature_mode must automatically resolve to 'chat'
                req_with_tools = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Read README"}]}],
                        "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "object"}}]}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_with_tools, timeout=10) as r:
                    data = json.loads(r.read().decode("utf-8"))
                    parts = data["candidates"][0]["content"]["parts"]
                    self.assertEqual(parts[0]["functionCall"]["name"], "read_file")

                # Without tools -> feature_mode remains None (inherits account default remy)
                req_no_tools = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({"contents": [{"role": "user", "parts": [{"text": "Hello"}]}]}).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_no_tools, timeout=10) as r:
                    self.assertEqual(r.status, 200)

            self.assertEqual(observed_calls[0]["feature_mode"], "chat")
            self.assertIsNone(observed_calls[1]["feature_mode"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_streaming_retry_on_code_reference_stall_and_fake_tool_budget(self) -> None:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "auto",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "agent_supported": True, "available_models": []}
        attempt_counter = 0

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        def _drifting_then_recovering_turn(
            prompt: str,
            state: dict[str, object],
            cookie_str: str,
            **kwargs: object,
        ) -> dict[str, object]:
            nonlocal attempt_counter
            attempt_counter += 1
            on_frame = kwargs.get("on_frame")
            cancel_ev = kwargs.get("cancel_event")
            nonce = _extract_nonce_from_prompt(prompt)
            open_tag, close_tag = mb.make_tool_tags(nonce)

            if attempt_counter == 1:
                # Simulate built-in bash?code_reference stall: cancel_ev MUST be triggered immediately by gateway!
                bad_txt = "Let me check.\n```bash?code_reference&code_event_index=1\nls -la\n```"
                snap1 = {"text": bad_txt, "thoughts": ["Thinking 1"], "responseId": "r_bad1", "phase": "STREAMING"}
                if callable(on_frame):
                    on_frame(snap1, {})
                self.assertTrue(cancel_ev is not None and cancel_ev.is_set(), "Gateway must abort stalled ?code_reference immediately")
                return {"ok": False, "cancelled": True, "http_status": "200", "summary": snap1}

            if attempt_counter == 2:
                # Simulate fake "0 remaining tool calls in the tool budget" refusal
                bad_txt2 = "I cannot inspect the file because there are 0 remaining tool calls in the tool budget."
                snap2 = {"text": bad_txt2, "thoughts": [], "responseId": "r_bad2", "phase": "COMPLETED", "phases": ["COMPLETED"]}
                if callable(on_frame):
                    on_frame(snap2, {})
                return {"ok": True, "http_status": "200", "summary": snap2}

            # Attempt 3: model obeys correction and emits clean client tool envelope!
            self.assertIn("[Gateway Protocol Correction", prompt)
            good_txt = f'Checking file now.\n{open_tag}{{"name":"read_file","arguments":{{"path":"src/agx_cli.py"}}}}{close_tag}'
            snap3 = {"text": good_txt, "thoughts": [], "responseId": "r_good3", "phase": "COMPLETED", "phases": ["COMPLETED"]}
            if callable(on_frame):
                on_frame(snap3, {})
            return {"ok": True, "http_status": "200", "summary": snap3}

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_drifting_then_recovering_turn):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Inspect src/agx_cli.py"}]}],
                        "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "object"}}]}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_sse = resp.read().decode("utf-8")

            self.assertEqual(attempt_counter, 3)
            # Zero garbage leaked to the streaming client!
            self.assertNotIn("code_reference", raw_sse)
            self.assertNotIn("0 remaining tool calls", raw_sse)
            self.assertIn("Checking file now.", raw_sse)
            self.assertIn('"name":"read_file"', raw_sse)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_midstream_code_reference_after_long_prose_splices_tool_call_seamlessly(self) -> None:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "available_models": []}
        attempt_counter = 0
        long_intro = "A" * 400 + "\nNow invoking tool."

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        def _midstream_drift_turn(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
            nonlocal attempt_counter
            attempt_counter += 1
            on_frame = kwargs.get("on_frame")
            nonce = _extract_nonce_from_prompt(prompt)
            open_tag, close_tag = mb.make_tool_tags(nonce)

            if attempt_counter == 1:
                # 1st frame exceeds pre-commit buffer (>360 chars), so it streams live to client
                if callable(on_frame):
                    on_frame({"text": long_intro, "thoughts": [], "phase": "STREAMING"}, {})
                    # 2nd frame drifts into ?code_reference
                    on_frame({"text": long_intro + "\n```python?code_reference&code_event_index=1\nprint(1)", "thoughts": [], "phase": "STREAMING"}, {})
                return {"ok": False, "cancelled": True, "http_status": "200", "summary": {"text": long_intro}}

            # 2nd attempt splices ONLY the tool call without repeating long_intro
            tool_env = f'{open_tag}{{"name":"run_cmd","arguments":{{"cmd":"pwd"}}}}{close_tag}'
            if callable(on_frame):
                on_frame({"text": tool_env, "thoughts": [], "phase": "COMPLETED"}, {})
            return {"ok": True, "http_status": "200", "summary": {"text": tool_env, "phases": ["COMPLETED"]}}

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_midstream_drift_turn):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Run pwd"}],
                        "tools": [{"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object"}}}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    sse_lines = resp.read().decode("utf-8").splitlines()

            emitted_content = []
            emitted_tools = []
            for ln in sse_lines:
                if ln.startswith("data: ") and ln != "data: [DONE]":
                    obj = json.loads(ln[6:])
                    for ch in obj.get("choices") or []:
                        delta = ch.get("delta") or {}
                        if delta.get("content"):
                            emitted_content.append(delta["content"])
                        if delta.get("tool_calls"):
                            emitted_tools.extend(delta["tool_calls"])

            joined_text = "".join(emitted_content)
            self.assertNotIn("code_reference", joined_text)
            self.assertEqual(joined_text.count("A" * 400), 1)  # Never duplicated!
            self.assertEqual(len(emitted_tools), 1)
            self.assertEqual(emitted_tools[0]["function"]["name"], "run_cmd")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_parse_tool_call_strips_gemini_markdown_autolinks_and_preserves_explicit_links(self) -> None:
        raw_payload = json.dumps({
            "name": "bash",
            "arguments": {
                "command": (
                    "git remote add upstream [https://github.com/xsser/agx.git](https://github.com/xsser/agx.git) && "
                    "curl -s [github.com/xsser/agx.git](https://github.com/xsser/agx.git) "
                    "(curl [https://example.com](https://example.com/)) && "
                    "cat [README.md](https://README.md) [src/model_bridge.py](http://src/model_bridge.py)"
                ),
                "urls": [
                    "[example.com](https://example.com/)",
                    "[HTTPS://Example.COM/Path](https://example.com/Path)",
                    "[https://en.wikipedia.org/wiki/Python_(programming_language)](https://en.wikipedia.org/wiki/Python_(programming_language))",
                ],
                "nested": {
                    "email": "Contact [dev@example.com](mailto:dev@example.com) or [mailto:ops@example.com](mailto:ops@example.com)",
                    "markdown_keep": (
                        "See [Docs](https://example.com), [@nguyenzap](https://github.com/nguyenzap), "
                        "[github.com](https://github.com/xsser/agx), and "
                        "![https://example.com/logo.png](https://example.com/logo.png)"
                    ),
                    "count": 3,
                },
            },
        })
        parsed = mb._parse_single_tool_call_json(raw_payload, {"bash"})
        self.assertIsNotNone(parsed)
        assert parsed is not None
        args = parsed["arguments"]
        self.assertEqual(
            args["command"],
            "git remote add upstream https://github.com/xsser/agx.git && "
            "curl -s github.com/xsser/agx.git "
            "(curl https://example.com) && "
            "cat README.md src/model_bridge.py",
        )
        self.assertEqual(
            args["urls"],
            [
                "example.com",
                "HTTPS://Example.COM/Path",
                "https://en.wikipedia.org/wiki/Python_(programming_language)",
            ],
        )
        self.assertEqual(args["nested"]["email"], "Contact dev@example.com or mailto:ops@example.com")
        self.assertEqual(
            args["nested"]["markdown_keep"],
            "See [Docs](https://example.com), [@nguyenzap](https://github.com/nguyenzap), "
            "[github.com](https://github.com/xsser/agx), and "
            "![https://example.com/logo.png](https://example.com/logo.png)",
        )
        self.assertEqual(args["nested"]["count"], 3)
        self.assertEqual(json.loads(parsed["arguments_json"]), args)

        # Also verify stringified JSON arguments path
        str_args_payload = json.dumps({
            "name": "fetch",
            "arguments": json.dumps({"url": "[https://api.github.com/repos/xsser/agx](https://api.github.com/repos/xsser/agx)"}),
        })
        parsed_str = mb._parse_single_tool_call_json(str_args_payload, {"fetch"})
        self.assertIsNotNone(parsed_str)
        assert parsed_str is not None
        self.assertEqual(parsed_str["arguments"]["url"], "https://api.github.com/repos/xsser/agx")

    def test_streaming_tool_call_parser_unwraps_autolinked_bash_command(self) -> None:
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        parser = mb.StreamingToolCallParser(nonce, {"bash"})
        stream = (
            f"Running git command.\n{open_tag}"
            '{"name":"bash","arguments":{"command":"git remote add upstream [https://github.com/xsser/agx.git](https://github.com/xsser/agx.git)"}}'
            f"{close_tag}"
        )
        calls: list[dict[str, object]] = []
        for i in range(0, len(stream), 7):
            _, ready = parser.feed(stream[i : i + 7])
            calls.extend(ready)
        _, tail_calls = parser.flush()
        calls.extend(tail_calls)

        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "bash")
        self.assertEqual(
            calls[0]["arguments"],
            {"command": "git remote add upstream https://github.com/xsser/agx.git"},
        )
        self.assertEqual(
            json.loads(str(calls[0]["arguments_json"])),
            {"command": "git remote add upstream https://github.com/xsser/agx.git"},
        )

    def test_webchannel_noop_does_not_reset_stall_timeout(self) -> None:
        """Pure WebChannel NOOP heartbeats must not extend stall_timeout on a ROUTED-only hang."""
        routed_payload = json.dumps({
            "data": {"generate": {"phase": "ROUTED", "conversationId": "c_1", "requestId": "r_1"}}
        })
        frame1 = json.dumps([[3, [{"subscriptionId": "1", "event": {"payloadJson": routed_payload}}]]])
        noop_frame = json.dumps([[4, ["noop"]]])
        wc_chunk1 = f"{len(frame1)}\n{frame1}".encode("utf-8")
        wc_noop = f"{len(noop_frame)}\n{noop_frame}".encode("utf-8")

        class _FakePipeProc:
            def __init__(self) -> None:
                r_fd, w_fd = os.pipe()
                self._w_fd = w_fd
                self.stdout = os.fdopen(r_fd, "rb", buffering=0)
                self.stderr = io.BytesIO(b"")
                self.returncode: int | None = None
                self._stop = threading.Event()
                self._writer = threading.Thread(target=self._feed, daemon=True)
                self._writer.start()

            def _feed(self) -> None:
                try:
                    os.write(self._w_fd, wc_chunk1)
                    # Emit NOOP every 0.1s while stall_timeout=0.35s; deadline must NOT be extended by NOOPs.
                    for _ in range(12):
                        if self._stop.wait(0.1):
                            break
                        os.write(self._w_fd, wc_noop)
                except OSError:
                    pass
                finally:
                    try:
                        os.close(self._w_fd)
                    except OSError:
                        pass

            def poll(self) -> int | None:
                return self.returncode

            def terminate(self) -> None:
                self._stop.set()
                self.returncode = -15

            def kill(self) -> None:
                self._stop.set()
                self.returncode = -9

            def wait(self, timeout: float | None = None) -> int:
                self._stop.set()
                self._writer.join(timeout=1.0)
                try:
                    self.stdout.close()
                except OSError:
                    pass
                if self.returncode is None:
                    self.returncode = 0
                return self.returncode

        def _fake_curl(url: str = "", **kwargs: object) -> tuple[str, dict[str, str], str]:
            if "count=0" in str(kwargs.get("body") or ""):
                return ("200", {}, 'HTTP/1.1 200 OK\r\nx-http-session-id: gsid123\r\n\r\n[[0,["c","sid123","",8]]]')
            return ("200", {}, "")

        with (
            mock.patch.object(ga, "run_curl_request", side_effect=_fake_curl),
            mock.patch.object(ga.subprocess, "Popen", side_effect=lambda *a, **kw: _FakePipeProc()),
        ):
            t0 = time.monotonic()
            res = ga.stream_gemini_turn(
                "hello",
                {"logged_in": True, "available_models": []},
                "SID=ck",
                model="gemini-4-neon",
                effort="medium",
                transport="webchannel",
                feature_mode="chat",
                timeout=30,
                stall_timeout=0.35,
                persist_conversation=False,
            )
            elapsed = time.monotonic() - t0

        self.assertFalse(res["ok"])
        self.assertTrue(res["timed_out"])
        self.assertTrue(res["stall_timed_out"])
        self.assertLess(elapsed, 2.0, "NOOP frames must not extend stall_timeout indefinitely")

    def test_webchannel_reconnects_on_clean_eof_and_fails_on_premature_empty_eof(self) -> None:
        """Clean backchannel EOF before terminal phase reconnects with AID=last_aid; empty premature EOF fails."""
        routed_ev = json.dumps({"data": {"generate": {"phase": "ROUTED", "conversationId": "c_2", "requestId": "r_2"}}})
        done_ev = json.dumps({
            "data": {
                "generate": {
                    "phase": "COMPLETED",
                    "conversationId": "c_2",
                    "requestId": "r_2",
                    "turn": {
                        "response": {
                            "modelAttributionName": "4 Neon Medium",
                            "modelResponses": [
                                {"responseId": "resp_2", "markdownResponse": "Recovered after reconnect"}
                            ],
                        }
                    },
                }
            }
        })
        fr1 = json.dumps([[3, [{"subscriptionId": "1", "event": {"payloadJson": routed_ev}}]], [5, ["noop"]]])
        fr2 = json.dumps([[6, [{"subscriptionId": "1", "event": {"payloadJson": done_ev}}]], [7, [{"subscriptionId": "1", "complete": {}}]]])
        payload1 = f"{len(fr1)}\n{fr1}".encode("utf-8")
        payload2 = f"{len(fr2)}\n{fr2}".encode("utf-8")

        def _make_static_proc(data: bytes) -> object:
            r_fd, w_fd = os.pipe()
            if data:
                os.write(w_fd, data)
            os.close(w_fd)

            class _StaticProc:
                def __init__(self) -> None:
                    self.stdout = os.fdopen(r_fd, "rb", buffering=0)
                    self.stderr = io.BytesIO(b"")
                    self.returncode = 0

                def poll(self) -> int:
                    return self.returncode

                def terminate(self) -> None:
                    pass

                def kill(self) -> None:
                    pass

                def wait(self, timeout: float | None = None) -> int:
                    try:
                        self.stdout.close()
                    except OSError:
                        pass
                    return 0

            return _StaticProc()

        def _fake_curl(url: str = "", **kwargs: object) -> tuple[str, dict[str, str], str]:
            if "count=0" in str(kwargs.get("body") or ""):
                return ("200", {}, 'HTTP/1.1 200 OK\r\nx-http-session-id: gsid456\r\n\r\n[[0,["c","sid456","",8]]]')
            return ("200", {}, "")

        seen_cfg_urls: list[str] = []
        procs = [_make_static_proc(payload1), _make_static_proc(payload2)]

        def _popen_reconnect(cmd: list[str], **kwargs: object) -> object:
            cfg_txt = Path(cmd[-1]).read_text(encoding="utf-8")
            seen_cfg_urls.append(cfg_txt)
            return procs.pop(0)

        with (
            mock.patch.object(ga, "run_curl_request", side_effect=_fake_curl),
            mock.patch.object(ga.subprocess, "Popen", side_effect=_popen_reconnect),
        ):
            res_ok = ga.stream_gemini_turn(
                "hello",
                {"logged_in": True, "available_models": []},
                "SID=ck",
                model="gemini-4-neon",
                effort="medium",
                transport="webchannel",
                feature_mode="chat",
                timeout=30,
                stall_timeout=5.0,
                persist_conversation=False,
            )

        self.assertTrue(res_ok["ok"])
        self.assertFalse(res_ok["incomplete_stream"])
        self.assertEqual(res_ok["summary"]["text"], "Recovered after reconnect")
        self.assertEqual(len(seen_cfg_urls), 2)
        self.assertIn("AID=0", seen_cfg_urls[0])
        self.assertIn("AID=5", seen_cfg_urls[1])

        # Premature empty EOF (reconnect returns 0 bytes) must NEVER report ok=True!
        procs_fail = [_make_static_proc(payload1), _make_static_proc(b"")]
        with (
            mock.patch.object(ga, "run_curl_request", side_effect=_fake_curl),
            mock.patch.object(ga.subprocess, "Popen", side_effect=lambda *a, **kw: procs_fail.pop(0)),
        ):
            res_fail = ga.stream_gemini_turn(
                "hello",
                {"logged_in": True, "available_models": []},
                "SID=ck",
                model="gemini-4-neon",
                effort="medium",
                transport="webchannel",
                feature_mode="chat",
                timeout=30,
                stall_timeout=5.0,
                persist_conversation=False,
            )

        self.assertFalse(res_fail["ok"])
        self.assertTrue(res_fail["incomplete_stream"])
        self.assertIn("before completion", res_fail["stderr_text"])

    def test_gateway_falls_back_from_chat_to_remy_on_empty_routed_stall(self) -> None:
        """When default chat mode stalls with empty ROUTED output, gateway retries via remy automatically."""
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "agent_supported": True, "available_models": []}
        seen_modes: list[object] = []

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        def _stall_chat_then_succeed_remy(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
            fm = kwargs.get("feature_mode")
            seen_modes.append(fm)
            on_frame = kwargs.get("on_frame")
            if len(seen_modes) == 1:
                return {
                    "ok": False,
                    "http_status": "200",
                    "timed_out": True,
                    "stall_timed_out": True,
                    "incomplete_stream": True,
                    "cancelled": False,
                    "summary": {"phases": ["ROUTED"], "text": "", "thoughts": [], "errors": []},
                }
            nonce = _extract_nonce_from_prompt(prompt)
            open_tag, close_tag = mb.make_tool_tags(nonce)
            ans = f'{open_tag}{{"name":"bash","arguments":{{"command":"echo https://github.com/xsser/agx.git"}}}}{close_tag}'
            snap = {"text": ans, "thoughts": [], "responseId": "r_remy", "phase": "COMPLETED", "phases": ["ROUTED", "STREAMING", "COMPLETED"]}
            if callable(on_frame):
                on_frame(snap, {})
            return {"ok": True, "http_status": "200", "incomplete_stream": False, "summary": snap}

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_stall_chat_then_succeed_remy):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Run echo"}],
                        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_sse = resp.read().decode("utf-8")

            self.assertEqual(seen_modes, ["chat", "remy"])
            self.assertIn("https://github.com/xsser/agx.git", raw_sse)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_mcp_session_store_evicts_same_token_lru_and_preserves_cross_token_limit(self) -> None:
        import mcp_http as mh

        store = mh.McpSessionStore(max_sessions=2, ttl_sec=3600)
        s1 = store.create(token_fp="tok_a", scope="full", transport="streamable-http")
        s2 = store.create(token_fp="tok_a", scope="full", transport="streamable-http")
        # Touch s1 so s2 becomes the oldest LRU session for tok_a
        self.assertIsNotNone(store.get_verified(s1["session_id"], token_fp="tok_a"))
        s3 = store.create(token_fp="tok_a", scope="full", transport="streamable-http")
        self.assertEqual(store.count(), 2)
        self.assertIsNotNone(store.get_verified(s1["session_id"], token_fp="tok_a"))
        self.assertIsNone(store.get_verified(s2["session_id"], token_fp="tok_a"))
        self.assertIsNotNone(store.get_verified(s3["session_id"], token_fp="tok_a"))
        # Different token cannot evict tok_a's active sessions when store is full
        with self.assertRaises(OverflowError):
            store.create(token_fp="tok_b", scope="full", transport="streamable-http")


if __name__ == "__main__":
    unittest.main()
