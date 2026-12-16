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

    def test_directive_and_retry_prompt_require_fenced_json_and_image_escape(self) -> None:
        nonce = "deadbeef1234"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        directive = mb.build_tool_protocol_directive(
            [{"name": "read_file", "description": "Read", "parameters": {"type": "object"}}],
            nonce=nonce,
        )
        expected_example = (
            "```json\n"
            f'{open_tag}{{"name":"TOOL_NAME","arguments":{{"arg1":"val1"}}}}{close_tag}\n'
            "```"
        )
        self.assertIn(expected_example, directive)
        self.assertIn("!\\u005b", directive)
        self.assertIn("inside one ```json fence or separate ```json fences", directive)
        self.assertIn("after the closing ``` fence", directive)
        self.assertNotIn("do NOT wrap the tags inside markdown code fences", directive)
        for forbidden in ("bypass", "evade", "filter", "sanitizer"):
            self.assertNotIn(forbidden, directive.lower())

        expected_retry_example = (
            "```json\n"
            f'{open_tag}{{"name":"...","arguments":{{...}}}}{close_tag}\n'
            "```"
        )
        for emitted in ("", "Checking repository files now."):
            retry_prompt = mb.build_tool_drift_retry_prompt(
                "base",
                nonce=nonce,
                drift_reason="builtin_code_exec",
                already_emitted_text=emitted,
            )
            self.assertIn(expected_retry_example, retry_prompt)
            self.assertIn("!\\u005b", retry_prompt)
            for forbidden in ("bypass", "evade", "filter", "sanitizer"):
                self.assertNotIn(forbidden, retry_prompt.lower())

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

    @staticmethod
    def _feed_parser_chunked(
        nonce: str,
        allowed: set[str],
        stream: str,
        chunk_size: int,
    ) -> tuple[str, list[dict[str, object]]]:
        parser = mb.StreamingToolCallParser(nonce, allowed)
        vis_parts: list[str] = []
        calls: list[dict[str, object]] = []
        for i in range(0, len(stream), chunk_size):
            vis, ready = parser.feed(stream[i : i + chunk_size])
            vis_parts.append(vis)
            calls.extend(ready)
        tail_vis, tail_calls = parser.flush()
        vis_parts.append(tail_vis)
        calls.extend(tail_calls)
        return "".join(vis_parts), calls

    def test_streaming_parser_fenced_json_envelopes_single_and_multi(self) -> None:
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        call_a = f'{open_tag}{{"name":"read_file","arguments":{{"path":"README.md"}}}}{close_tag}'
        call_b = f'{open_tag}{{"name":"bash","arguments":{{"cmd":"ls -la"}}}}{close_tag}'

        cases = [
            ("start_single", f"```json\n{call_a}\n```", "", ["read_file"]),
            ("prose_single", f"Checking files.\n```json\n{call_a}\n```\n", "Checking files.\n", ["read_file"]),
            ("prose_blank_single", f"Checking files.\n\n```json\n{call_a}\n```\n", "Checking files.\n", ["read_file"]),
            ("multi_one_fence", f"```json\n{call_a}\n{call_b}\n```", "", ["read_file", "bash"]),
            ("multi_sep_fences", f"```json\n{call_a}\n```\n\n```json\n{call_b}\n```", "", ["read_file", "bash"]),
            (
                "prose_multi_sep_fences",
                f"Running both.\n```json\n{call_a}\n```\n\n```json\n{call_b}\n```\n",
                "Running both.\n",
                ["read_file", "bash"],
            ),
        ]

        for label, stream, expected_vis, expected_names in cases:
            for chunk_size in (1, 2, 3, 5, 7, 13, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"read_file", "bash"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertNotIn("```", vis)
                    self.assertEqual([c["name"] for c in calls], expected_names)

    def test_streaming_parser_fenced_edge_cases_and_normal_code_blocks(self) -> None:
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        call_a = f'{open_tag}{{"name":"read_file","arguments":{{"path":"src/model_bridge.py"}}}}{close_tag}'

        fenced_edge_cases = [
            ("indented_start", f"  ```json\n{call_a}\n  ```\n", ""),
            ("indented_after_prose", f"Inspecting.\n  ```json\n{call_a}\n  ```\n", "Inspecting.\n"),
            ("blank_before_close", f"```json\n{call_a}\n\n```\n", ""),
            ("trailing_spaces_before_nl", f"```json\n{call_a}\n```   \n", ""),
            ("trailing_spaces_eof", f"```json\n{call_a}\n```   ", ""),
            ("extended_lang_tag", f"```json-ld\n{call_a}\n```\n", ""),
            ("crlf_fenced", f"Checking.\r\n```json\r\n{call_a}\r\n```\r\n", "Checking.\r\n"),
            (
                "normal_python_then_fenced_tool",
                f"Example:\n```python\nprint(1)\n```\nNow calling:\n```json\n{call_a}\n```\n",
                "Example:\n```python\nprint(1)\n```\nNow calling:\n",
            ),
        ]

        for label, stream, expected_vis in fenced_edge_cases:
            for chunk_size in (1, 2, 3, 5, 7, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"read_file"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertEqual([c["name"] for c in calls], ["read_file"])

        prose_with_code = (
            "Here is JSON:\n"
            "```json\n"
            '{"ok": true, "file": "README.md"}\n'
            "```\n\n"
            "And Python:\n"
            "```python\n"
            "import subprocess\n"
            "subprocess.run(['echo', 'hi'])\n"
            "```\n"
            "Done."
        )
        for chunk_size in (1, 2, 3, 7, len(prose_with_code)):
            with self.subTest(case="normal_code_blocks_preserved", chunk_size=chunk_size):
                vis, calls = self._feed_parser_chunked(nonce, {"read_file"}, prose_with_code, chunk_size)
                self.assertEqual(vis, prose_with_code)
                self.assertEqual(calls, [])

    def test_streaming_parser_fenced_json_markdown_image_escapes_and_tokens(self) -> None:
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        raw_json = (
            '{"name":"write_file","arguments":{"path":"README.md","content":'
            '"# Docs\\n!\\u005bLogo](https://example.com/logo.png)\\n'
            '\\u0021[Banner](https://cdn.example.com/banner.webp)\\n'
            'See https://example.com/docs and [Docs](https://example.com/docs)\\n'
            'Refs: gateway.pid README.md subprocess.run resp.read re.search m.group"}}'
        )
        stream = f"Writing file.\n```json\n{open_tag}{raw_json}{close_tag}\n```\n"
        expected_content = (
            "# Docs\n"
            "![Logo](https://example.com/logo.png)\n"
            "![Banner](https://cdn.example.com/banner.webp)\n"
            "See https://example.com/docs and [Docs](https://example.com/docs)\n"
            "Refs: gateway.pid README.md subprocess.run resp.read re.search m.group"
        )
        for chunk_size in (1, 4, 11, len(stream)):
            with self.subTest(chunk_size=chunk_size):
                vis, calls = self._feed_parser_chunked(nonce, {"write_file"}, stream, chunk_size)
                self.assertEqual(vis, "Writing file.\n")
                self.assertEqual(len(calls), 1)
                self.assertEqual(calls[0]["name"], "write_file")
                self.assertEqual(calls[0]["arguments"], {"path": "README.md", "content": expected_content})
                self.assertEqual(json.loads(str(calls[0]["arguments_json"])), calls[0]["arguments"])

    def test_streaming_parser_backwards_compat_unfenced_and_nested_fences(self) -> None:
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        payload = '{"name":"bash","arguments":{"cmd":"cat gateway.pid"}}'
        cases = [
            ("bare_unfenced", f"Running.\n{open_tag}{payload}{close_tag}", "Running.\n"),
            ("nested_fence_start", f"{open_tag}\n```json\n{payload}\n```\n{close_tag}", ""),
            ("nested_fence_prose", f"Running.\n{open_tag}\n```json\n{payload}\n```\n{close_tag}", "Running.\n"),
        ]
        for label, stream, expected_vis in cases:
            for chunk_size in (1, 3, 7, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"bash"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(calls[0]["name"], "bash")
                    self.assertEqual(calls[0]["arguments"], {"cmd": "cat gateway.pid"})

    def test_streaming_parser_code_block_immediately_followed_by_fenced_tool_call(self) -> None:
        """Blocker #1: normal code block closing fence immediately followed by fenced tool call across all chunk boundaries."""
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        call = f'{open_tag}{{"name":"read_file","arguments":{{"path":"README.md"}}}}{close_tag}'
        cases = [
            (
                "lf_adjacent",
                f"Example:\n```python\nprint(1)\n```\n```json\n{call}\n```\n",
                "Example:\n```python\nprint(1)\n```\n",
            ),
            (
                "crlf_adjacent",
                f"Example:\r\n```python\r\nprint(1)\r\n```\r\n```json\r\n{call}\r\n```\r\n",
                "Example:\r\n```python\r\nprint(1)\r\n```\r\n",
            ),
        ]
        for label, stream, expected_vis in cases:
            for chunk_size in (1, 2, 3, 5, 6, 7, 10, 16, 30, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"read_file"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertNotIn("```json", vis)
                    self.assertEqual([c["name"] for c in calls], ["read_file"])

    def test_streaming_parser_inline_backticks_and_four_backtick_fences(self) -> None:
        """Medium #2: inline triple/quadruple backticks and 4-backtick outer fences must not corrupt fence state."""
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        call = f'{open_tag}{{"name":"bash","arguments":{{"cmd":"ls"}}}}{close_tag}'
        cases = [
            (
                "inline_triple_backticks",
                f"Do not emit `` ``` `` in prose.\n```json\n{call}\n```\n",
                "Do not emit `` ``` `` in prose.\n",
            ),
            (
                "inline_four_backticks",
                f"Inline ````foo```` here.\n```json\n{call}\n```\n",
                "Inline ````foo```` here.\n",
            ),
            (
                "four_backtick_outer_code_block",
                f"````md\n```json\nfoo\n```\n````\n```json\n{call}\n```\n",
                "````md\n```json\nfoo\n```\n````\n",
            ),
            (
                "four_backtick_fenced_tool_call",
                f"Checking.\n````json\n{call}\n````\n",
                "Checking.\n",
            ),
        ]
        for label, stream, expected_vis in cases:
            for chunk_size in (1, 3, 5, 16, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"bash"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertEqual([c["name"] for c in calls], ["bash"])

    def test_streaming_parser_malformed_fenced_json_followed_by_valid_fenced_call(self) -> None:
        """Medium #3: malformed JSON inside fenced envelope keeps closing-fence cleanup and preserves line break for next call."""
        nonce = "abc12345"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        call_ok = f'{open_tag}{{"name":"bash","arguments":{{"cmd":"pwd"}}}}{close_tag}'
        stream = f"```json\n{open_tag}{{bad json{close_tag}\n```\n```json\n{call_ok}\n```\n"
        for chunk_size in (1, 3, 5, len(stream)):
            with self.subTest(chunk_size=chunk_size):
                vis, calls = self._feed_parser_chunked(nonce, {"bash"}, stream, chunk_size)
                self.assertEqual(vis, "{bad json\n")
                self.assertNotIn("```", vis)
                self.assertEqual([c["name"] for c in calls], ["bash"])
                self.assertEqual(calls[0]["arguments"], {"cmd": "pwd"})

    def test_guarded_turn_does_not_precommit_dangling_fence_or_double_splice(self) -> None:
        """Medium #4: >=360 chars prose ending in \\n```json\\n must not pre-commit prematurely or double-splice fences on retry."""
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "available_models": []}
        long_prose = "P" * 380

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        for scenario in ("dangling_before_release", "dangling_after_release"):
            with self.subTest(scenario=scenario):
                attempts = 0
                observed_retry_prompts: list[str] = []

                def _fake_turn(
                    prompt: str,
                    state: dict[str, object],
                    cookie_str: str,
                    **kwargs: object,
                ) -> dict[str, object]:
                    nonlocal attempts
                    attempts += 1
                    on_frame = kwargs.get("on_frame")
                    nonce = _extract_nonce_from_prompt(prompt)
                    open_tag, close_tag = mb.make_tool_tags(nonce)
                    call_fenced = (
                        "```json\n"
                        f'{open_tag}{{"name":"run_cmd","arguments":{{"cmd":"ls"}}}}{close_tag}\n'
                        "```\n"
                    )

                    if attempts == 1:
                        if scenario == "dangling_before_release":
                            # Frame 1 >= 360 chars ends with dangling ```json\n -> gate must stay buffered!
                            frame1 = long_prose + "\n```json\n"
                            if callable(on_frame):
                                on_frame({"text": frame1, "thoughts": [], "phase": "STREAMING"}, {})
                                on_frame(
                                    {
                                        "text": frame1 + "```python?code_reference&code_event_index=1\nprint(1)",
                                        "thoughts": [],
                                        "phase": "STREAMING",
                                    },
                                    {},
                                )
                            return {"ok": False, "cancelled": True, "http_status": "200", "summary": {"text": frame1}}
                        else:
                            # Frame 1 releases gate on clean prose; Frame 2 appends dangling ```json\n before drifting
                            frame1 = long_prose + "\nChecking now."
                            frame2 = frame1 + "\n```json\n"
                            if callable(on_frame):
                                on_frame({"text": frame1, "thoughts": [], "phase": "STREAMING"}, {})
                                on_frame({"text": frame2, "thoughts": [], "phase": "STREAMING"}, {})
                                on_frame(
                                    {
                                        "text": frame2 + "```python?code_reference&code_event_index=1\nprint(1)",
                                        "thoughts": [],
                                        "phase": "STREAMING",
                                    },
                                    {},
                                )
                            return {"ok": False, "cancelled": True, "http_status": "200", "summary": {"text": frame2}}

                    observed_retry_prompts.append(prompt)
                    retry_text = (long_prose + "\n" + call_fenced) if scenario == "dangling_before_release" else call_fenced
                    if callable(on_frame):
                        on_frame({"text": retry_text, "thoughts": [], "phase": "COMPLETED"}, {})
                    return {"ok": True, "http_status": "200", "summary": {"text": retry_text, "phases": ["COMPLETED"]}}

                srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
                port = srv.server_port
                th = threading.Thread(target=srv.serve_forever, daemon=True)
                th.start()
                try:
                    with mock.patch.object(ga, "stream_gemini_turn", side_effect=_fake_turn):
                        req = urllib.request.Request(
                            f"http://127.0.0.1:{port}/v1/chat/completions",
                            data=json.dumps({
                                "model": "gemini-4-neon",
                                "stream": True,
                                "messages": [{"role": "user", "content": "Run ls"}],
                                "tools": [{"type": "function", "function": {"name": "run_cmd", "parameters": {"type": "object"}}}],
                            }).encode("utf-8"),
                            headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            sse_lines = resp.read().decode("utf-8").splitlines()

                    emitted_content: list[str] = []
                    emitted_tools: list[dict[str, object]] = []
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
                    self.assertEqual(attempts, 2)
                    self.assertNotIn("```", joined_text)
                    self.assertEqual(joined_text.count(long_prose), 1)
                    self.assertEqual(len(emitted_tools), 1)
                    self.assertEqual(emitted_tools[0]["function"]["name"], "run_cmd")
                    if scenario == "dangling_before_release":
                        # Gate was NOT prematurely released, so retry starts from scratch (no already_emitted_text)
                        self.assertIn("Respond cleanly from scratch now", observed_retry_prompts[0])
                    else:
                        # Committed prefix stripped dangling ```json\n before retry prompt
                        self.assertNotIn("```json\n\nImmediately continue", observed_retry_prompts[0])
                finally:
                    srv.shutdown()
                    srv.server_close()

    def test_openai_chat_stop_sequence_backticks_preserves_fenced_tool_call(self) -> None:
        """Medium #5: OpenAI Chat sync & stream with stop=['```'] must not truncate fenced ```json tool envelopes."""
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "available_models": []}

        class _Store:
            def get_config(self) -> dict[str, object]:
                return cfg

            def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
                return "SID=ck", dict(fake_state)

        def _fake_turn(
            prompt: str,
            state: dict[str, object],
            cookie_str: str,
            **kwargs: object,
        ) -> dict[str, object]:
            on_frame = kwargs.get("on_frame")
            if "<agx_call_" in prompt:
                nonce = _extract_nonce_from_prompt(prompt)
                open_tag, close_tag = mb.make_tool_tags(nonce)
                full_text = (
                    "```json\n"
                    f'{open_tag}{{"name":"bash","arguments":{{"cmd":"echo ok"}}}}{close_tag}\n'
                    "```\n"
                )
            else:
                full_text = "Visible intro\n```python\nprint(1)\n```"
            if callable(on_frame):
                # Stream incrementally in small chunks to exercise streaming stop_filter + parser ordering
                acc = ""
                for i in range(0, len(full_text), 4):
                    acc += full_text[i : i + 4]
                    on_frame({"text": acc, "thoughts": [], "phase": "STREAMING"}, {})
            return {
                "ok": True,
                "http_status": "200",
                "summary": {"text": full_text, "thoughts": [], "responseId": "r_stop", "phases": ["COMPLETED"]},
            }

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _Store())  # type: ignore[arg-type]
        port = srv.server_port
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_fake_turn):
                # 1. Sync mode with tools + stop: ["```"]
                req_sync = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": False,
                        "stop": ["```"],
                        "messages": [{"role": "user", "content": "Run echo ok"}],
                        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_sync, timeout=10) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]
                self.assertEqual(choice["finish_reason"], "tool_calls")
                self.assertIsNone(choice["message"]["content"])
                self.assertEqual(len(choice["message"]["tool_calls"]), 1)
                self.assertEqual(choice["message"]["tool_calls"][0]["function"]["name"], "bash")
                self.assertEqual(
                    json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]),
                    {"cmd": "echo ok"},
                )

                # 2. Stream mode with tools + stop: ["```"]
                req_stream = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": True,
                        "stop": ["```"],
                        "messages": [{"role": "user", "content": "Run echo ok"}],
                        "tools": [{"type": "function", "function": {"name": "bash", "parameters": {"type": "object"}}}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_stream, timeout=10) as resp:
                    sse_lines = resp.read().decode("utf-8").splitlines()
                stream_content: list[str] = []
                stream_tools: list[dict[str, object]] = []
                finish_reasons: list[str] = []
                for ln in sse_lines:
                    if ln.startswith("data: ") and ln != "data: [DONE]":
                        obj = json.loads(ln[6:])
                        for ch in obj.get("choices") or []:
                            delta = ch.get("delta") or {}
                            if delta.get("content"):
                                stream_content.append(delta["content"])
                            if delta.get("tool_calls"):
                                stream_tools.extend(delta["tool_calls"])
                            if ch.get("finish_reason"):
                                finish_reasons.append(ch["finish_reason"])
                self.assertEqual("".join(stream_content), "")
                self.assertEqual(len(stream_tools), 1)
                self.assertEqual(stream_tools[0]["function"]["name"], "bash")
                self.assertEqual(json.loads(stream_tools[0]["function"]["arguments"]), {"cmd": "echo ok"})
                self.assertEqual(finish_reasons, ["tool_calls"])

                # 3. Plain prose (no tools) with stop: ["```"] still truncates at ```
                req_plain = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": False,
                        "stop": ["```"],
                        "messages": [{"role": "user", "content": "Say hi"}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_plain, timeout=10) as resp:
                    plain_body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(plain_body["choices"][0]["message"]["content"], "Visible intro\n")
        finally:
            srv.shutdown()
            srv.server_close()

    def test_prompt_consistency_and_lf_crlf_blank_line_before_fenced_tool(self) -> None:
        """Minor #6 & #7: prompt wording consistency across forced/required/retry and LF vs CRLF blank-line parity."""
        nonce = "deadbeef1234"
        open_tag, close_tag = mb.make_tool_tags(nonce)
        tools = [{"name": "bash", "description": "Shell", "parameters": {"type": "object"}}]

        forced_dir = mb.build_tool_protocol_directive(tools, nonce=nonce, mode="forced", forced_name="bash")
        self.assertIn(f'using a ```json fenced {open_tag}...{close_tag} envelope.', forced_dir)
        req_dir = mb.build_tool_protocol_directive(tools, nonce=nonce, mode="required")
        self.assertIn(f"using a ```json fenced {open_tag}...{close_tag} envelope.", req_dir)

        retry = mb.build_tool_drift_retry_prompt("base", nonce=nonce, drift_reason="builtin_code_exec")
        self.assertIn("built-in sandbox execution block", retry)
        self.assertIn(
            f'inside a ```json markdown code fence using {open_tag}{{"name":"...","arguments":{{...}}}}{close_tag}.',
            retry,
        )
        self.assertNotIn("or any runnable code block", retry)

        call = f'{open_tag}{{"name":"bash","arguments":{{"cmd":"ls"}}}}{close_tag}'
        cases = [
            ("lf_blank", f"Checking files.\n\n```json\n{call}\n```\n", "Checking files.\n"),
            ("crlf_blank", f"Checking files.\r\n\r\n```json\r\n{call}\r\n```\r\n", "Checking files.\r\n"),
        ]
        for label, stream, expected_vis in cases:
            for chunk_size in (1, 2, 3, 5, 7, 17, len(stream)):
                with self.subTest(case=label, chunk_size=chunk_size):
                    vis, calls = self._feed_parser_chunked(nonce, {"bash"}, stream, chunk_size)
                    self.assertEqual(vis, expected_vis)
                    self.assertNotIn("```", vis)
                    self.assertEqual([c["name"] for c in calls], ["bash"])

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
