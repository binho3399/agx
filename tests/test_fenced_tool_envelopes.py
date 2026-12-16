from __future__ import annotations

import json
import re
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
import model_bridge as mb
import vertex_gateway as vg


def _extract_nonce_from_prompt(prompt: str) -> str:
    m = re.search(r"<agx_call_([0-9a-f]+)>", prompt)
    if not m:
        raise AssertionError(f"No tool nonce found in prompt: {prompt[:300]}")
    return m.group(1)


class FencedToolEnvelopeTests(unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
