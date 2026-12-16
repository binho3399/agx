from __future__ import annotations

import io
import json
import os
import re
import sys
import threading
import unittest
import urllib.error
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


class _DummyStore:
    def __init__(self, cfg: dict[str, object], state: dict[str, object]) -> None:
        self._cfg = cfg
        self._state = state

    def get_config(self) -> dict[str, object]:
        return self._cfg

    def get_auth_and_state(self) -> tuple[str, dict[str, object]]:
        return "SID=ck", dict(self._state)


class Issue10CannedAndCodeExecTests(unittest.TestCase):
    def _make_gateway_server(self) -> tuple[vg.VertexThreadingHTTPServer, int, threading.Thread]:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "agent_supported": True, "available_models": []}
        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _DummyStore(cfg, fake_state))  # type: ignore[arg-type]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        return srv, srv.server_port, th

    # 1. Evidence A + B: interim canned frame suppressed, final frame canned prefix stripped cleanly
    def test_evidence_a_and_b_interim_canned_suppressed_and_final_prefix_stripped(self) -> None:
        interim_frame = {
            "data": {
                "generate": {
                    "phase": "STREAMING",
                    "conversationId": "c_evab",
                    "requestId": "req_1",
                    "turn": {
                        "response": {
                            "selectedResponseId": "resp_1",
                            "modelResponses": [
                                {
                                    "responseId": "resp_1",
                                    "finalResponse": False,
                                    "thinkingState": {"thoughtSteps": [{"thoughtBody": "Analyzing repo..."}]},
                                }
                            ],
                            "selectedParsedResponse": {
                                "constrainedChildren": [
                                    {
                                        "text": (
                                            "I'm having a hard time fulfilling your request. "
                                            "Can I help you with something else instead?"
                                        )
                                    }
                                ]
                            },
                        }
                    },
                }
            }
        }
        final_frame = {
            "data": {
                "generate": {
                    "phase": "COMPLETED",
                    "conversationId": "c_evab",
                    "requestId": "req_1",
                    "turn": {
                        "response": {
                            "selectedResponseId": "resp_1",
                            "modelResponses": [
                                {
                                    "responseId": "resp_1",
                                    "finalResponse": True,
                                }
                            ],
                            "selectedParsedResponse": {
                                "constrainedChildren": [
                                    {
                                        "text": (
                                            "I'm having a hard time fulfilling your request. "
                                            "Can I help you with something else instead?### Done / Found"
                                        )
                                    },
                                    {"text": "- Checked 16 nodes cleanly."},
                                ]
                            },
                        }
                    },
                }
            }
        }

        snap_interim = ga.extract_frame_snapshot(interim_frame)
        self.assertEqual(snap_interim["text"], "")
        self.assertIn("hard time fulfilling", snap_interim["canned_error"])
        self.assertIn("Analyzing repo...", snap_interim["thoughts"])

        snap_final = ga.extract_frame_snapshot(final_frame)
        self.assertTrue(snap_final["text"].startswith("### Done / Found"))
        self.assertNotIn("hard time fulfilling", snap_final["text"])
        self.assertIn("- Checked 16 nodes cleanly.", snap_final["text"])

        summary = ga.summarize_graphql_items([interim_frame, final_frame], {}, persist_conversation=False)
        self.assertEqual(summary["text"], "### Done / Found\n- Checked 16 nodes cleanly.")
        self.assertEqual(summary["canned_error"], "")
        self.assertFalse(ga.summary_is_failure(summary, http_status="200"))

    # 2. Canned-only final frames across all 3 phrases + Workspace permission notice + curly apostrophes
    def test_canned_only_variants_marked_as_failure(self) -> None:
        variants = [
            "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
            "I\u2019m having a hard time fulfilling your request. Can I help you with something else instead?",
            "I seem to be encountering an error. Can I try something else for you?",
            "I encountered an error doing what you asked. Could you try again?",
            (
                "I encountered an error doing what you asked. Could you try again? "
                "To access Drive, I'll need your permission to turn on the Workspace app."
            ),
            (
                "I encountered an error doing what you asked. Could you try again?\n\n"
                "Before I can do that, I\u2019ll need your permission to turn on the Workspace app."
            ),
            "To do that, I'll need your permission to turn on the Workspace app.",
        ]
        for idx, canned in enumerate(variants):
            with self.subTest(idx=idx, canned=canned[:50]):
                frame = {
                    "data": {
                        "generate": {
                            "phase": "COMPLETED",
                            "conversationId": f"c_{idx}",
                            "turn": {
                                "response": {
                                    "modelResponses": [
                                        {"responseId": f"r_{idx}", "markdownResponse": canned}
                                    ]
                                }
                            },
                        }
                    }
                }
                snap = ga.extract_frame_snapshot(frame)
                self.assertEqual(snap["text"], "")
                self.assertTrue(snap["canned_error"])

                summary = ga.summarize_graphql_items([frame], {}, persist_conversation=False)
                self.assertEqual(summary["text"], "")
                self.assertTrue(summary["canned_error"])
                self.assertTrue(ga.summary_is_failure(summary, http_status="200"))

    # 3. Legitimate mid-text occurrence of canned phrase must NOT be stripped
    def test_canned_phrase_in_middle_of_legitimate_text_is_not_stripped(self) -> None:
        normal = (
            "In issue #10, Gemini Web sometimes injects:\n"
            "I'm having a hard time fulfilling your request. Can I help you with something else instead?\n"
            "We only strip it when it appears at the very start."
        )
        cleaned, matched = mb.strip_canned_web_error_prefix(normal)
        self.assertEqual(cleaned, normal)
        self.assertEqual(matched, "")

    # 4. Gateway tool-call retry on canned-only response: recovers on attempt 2, returns 502 if all 3 fail
    def test_gateway_retries_canned_only_error_and_fails_502_when_exhausted(self) -> None:
        srv, port, _ = self._make_gateway_server()
        try:
            # Case 4a: attempt 1 canned-only, attempt 2 succeeds with tool call -> HTTP 200
            calls_a: list[str] = []

            def _canned_then_ok(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                calls_a.append(prompt)
                on_frame = kwargs.get("on_frame")
                nonce = _extract_nonce_from_prompt(prompt)
                open_tag, close_tag = mb.make_tool_tags(nonce)
                if len(calls_a) == 1:
                    snap = {
                        "text": "",
                        "canned_error": "I'm having a hard time fulfilling your request. Can I help you with something else instead?",
                        "thoughts": [],
                        "responseId": "r_c1",
                        "phase": "COMPLETED",
                        "phases": ["COMPLETED"],
                    }
                    if callable(on_frame):
                        on_frame(snap, {})
                    return {"ok": False, "http_status": "200", "summary": snap, "stderr_text": "canned error"}
                ans = f'{open_tag}{{"name":"read_file","arguments":{{"path":"README.md"}}}}{close_tag}'
                snap = {"text": ans, "thoughts": [], "responseId": "r_c2", "phase": "COMPLETED", "phases": ["COMPLETED"]}
                if callable(on_frame):
                    on_frame(snap, {})
                return {"ok": True, "http_status": "200", "summary": snap}

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_canned_then_ok):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Read README.md"}]}],
                        "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "object"}}]}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    body = json.loads(resp.read().decode("utf-8"))
                    parts = body["candidates"][0]["content"]["parts"]
                    self.assertEqual(parts[0]["functionCall"]["name"], "read_file")

            self.assertEqual(len(calls_a), 2)
            self.assertIn("generic web error notice", calls_a[1])

            # Case 4b: all 3 attempts return canned-only -> HTTP 502 (never fake 200)
            calls_b = 0

            def _always_canned(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                nonlocal calls_b
                calls_b += 1
                on_frame = kwargs.get("on_frame")
                canned_msg = "I seem to be encountering an error. Can I try something else for you?"
                snap = {
                    "text": canned_msg,  # even raw unstripped canned text must be caught by gateway
                    "thoughts": [],
                    "responseId": f"r_bad_{calls_b}",
                    "phase": "COMPLETED",
                    "phases": ["COMPLETED"],
                }
                if callable(on_frame):
                    on_frame(snap, {})
                return {"ok": True, "http_status": "200", "summary": snap}

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_always_canned):
                req2 = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Read README.md"}]}],
                        "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "object"}}]}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req2, timeout=10)
                try:
                    self.assertEqual(ctx.exception.code, 502)
                    err_body = ctx.exception.read().decode("utf-8")
                    self.assertIn("canned_error", err_body)
                finally:
                    ctx.exception.close()
            self.assertEqual(calls_b, vg.GW_TOOL_MAX_DRIFT_RETRIES + 1)
        finally:
            srv.shutdown()
            srv.server_close()

    # 5. Evidence C: extract structured codeExecution.executedCode from frames & summary
    def test_evidence_c_extracts_structured_code_execution(self) -> None:
        ev_c_cmd = "git log -n 5 --oneline && git grep -n 'extract_frame_snapshot' src/"
        frame = {
            "data": {
                "generate": {
                    "phase": "COMPLETED",
                    "conversationId": "c_evc",
                    "turn": {
                        "response": {
                            "selectedResponseId": "resp_c",
                            "modelResponses": [
                                {
                                    "responseId": "resp_c",
                                    "thinkingState": {
                                        "thoughtSteps": [
                                            {
                                                "thoughtBody": "Let me inspect git history.",
                                                "codeExecution": {
                                                    "executedCode": ev_c_cmd,
                                                    "language": "python",
                                                    "lineCount": 1.0,
                                                },
                                            }
                                        ]
                                    },
                                }
                            ],
                        }
                    },
                }
            }
        }
        snap = ga.extract_frame_snapshot(frame)
        self.assertEqual(snap["code_executions"], [{"language": "python", "code": ev_c_cmd}])
        summary = ga.summarize_graphql_items([frame], {}, persist_conversation=False)
        self.assertEqual(summary["code_executions"], [{"language": "python", "code": ev_c_cmd}])

        # Also test fenced ?code_reference extraction (both closed and truncated at EOF)
        closed_txt = "Intro\n```bash?code_reference&code_event_index=1\nls -la\n```\nAfter"
        self.assertEqual(
            mb.extract_builtin_code_exec_blocks(closed_txt),
            [{"language": "bash", "code": "ls -la"}],
        )
        trunc_txt = "Intro\n```python?code_reference\ngit status && git diff"
        self.assertEqual(
            mb.extract_builtin_code_exec_blocks(trunc_txt),
            [{"language": "python", "code": "git status && git diff"}],
        )

    # 6. synthesize_tool_call_from_code_exec unit tests
    def test_synthesize_tool_call_from_code_exec_rules(self) -> None:
        shell_cmd = "git log -n 5 --oneline && git status"
        py_code = "import os\nprint(os.getcwd())"

        # 6a. Shell command labeled language="python" (Evidence C) matches unique run_command / bash
        run_cmd_tool = {
            "name": "run_command",
            "description": "Execute shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        }
        synth = mb.synthesize_tool_call_from_code_exec(
            [{"language": "python", "code": shell_cmd}],
            [run_cmd_tool],
        )
        self.assertEqual(synth, {"name": "run_command", "arguments": {"command": shell_cmd}})

        # 6b. Tool with empty properties/required defaults to "command"
        bare_bash = {"name": "bash", "description": "Shell", "parameters": {"type": "object"}}
        self.assertEqual(
            mb.synthesize_tool_call_from_code_exec([{"language": "bash", "code": "pwd"}], [bare_bash]),
            {"name": "bash", "arguments": {"command": "pwd"}},
        )

        # 6c. Tool with extra required param that HAS schema default -> fills default safely
        defaulted_shell = {
            "name": "bash",
            "description": "Shell",
            "parameters": {
                "type": "object",
                "properties": {
                    "cmd": {"type": "string"},
                    "timeout": {"type": "integer", "default": 30},
                },
                "required": ["cmd", "timeout"],
            },
        }
        self.assertEqual(
            mb.synthesize_tool_call_from_code_exec([{"language": "bash", "code": "ls"}], [defaulted_shell]),
            {"name": "bash", "arguments": {"cmd": "ls", "timeout": 30}},
        )

        # 6d. Tool with extra un-defaulted required params (Cwd, SafeToAutoRun) -> MUST refuse (None)
        strict_run_cmd = {
            "name": "run_command",
            "description": "Run command",
            "parameters": {
                "type": "object",
                "properties": {
                    "CommandLine": {"type": "string"},
                    "Cwd": {"type": "string"},
                    "SafeToAutoRun": {"type": "boolean"},
                },
                "required": ["CommandLine", "Cwd", "SafeToAutoRun"],
            },
        }
        self.assertIsNone(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "python", "code": shell_cmd}],
                [strict_run_cmd],
            )
        )

        # 6e. Multiple ambiguous shell tools -> MUST refuse (None)
        self.assertIsNone(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "bash", "code": "ls"}],
                [run_cmd_tool, bare_bash],
            )
        )

        # 6f. Actual Python syntax when only bash tool exists -> MUST refuse (None)
        self.assertIsNone(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "python", "code": py_code}],
                [bare_bash],
            )
        )

        # 6g. Actual Python syntax matches unique run_python tool
        run_py = {
            "name": "run_python",
            "description": "Run Python",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        }
        self.assertEqual(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "python", "code": py_code}],
                [bare_bash, run_py],
            ),
            {"name": "run_python", "arguments": {"code": py_code}},
        )

    # 7. End-to-end gateway tests (Vertex non-streaming, OpenAI SSE streaming, and 502 when unsafe)
    def test_gateway_synthesizes_tool_call_after_code_exec_retries_exhausted_and_502_when_unsafe(self) -> None:
        srv, port, _ = self._make_gateway_server()
        cmd = "git log -n 5 --oneline && git status"
        try:
            # 7a. Vertex non-streaming: all 3 attempts emit structured codeExecution (silent) -> synthesized HTTP 200
            seen_prompts_v: list[str] = []

            def _always_code_exec_structured(
                prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object
            ) -> dict[str, object]:
                seen_prompts_v.append(prompt)
                on_frame = kwargs.get("on_frame")
                snap = {
                    "text": "",
                    "thoughts": ["Checking git log"],
                    "code_executions": [{"language": "python", "code": cmd}],
                    "responseId": f"r_v_{len(seen_prompts_v)}",
                    "phase": "COMPLETED",
                    "phases": ["COMPLETED"],
                }
                if callable(on_frame):
                    on_frame(snap, {})
                return {"ok": True, "http_status": "200", "summary": snap}

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_always_code_exec_structured):
                req_v = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Show last 5 commits"}]}],
                        "tools": [{
                            "functionDeclarations": [{
                                "name": "run_command",
                                "description": "Run a shell command",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"command": {"type": "string"}},
                                    "required": ["command"],
                                },
                            }]
                        }],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_v, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    data = json.loads(resp.read().decode("utf-8"))
                    parts = data["candidates"][0]["content"]["parts"]
                    fc_parts = [p for p in parts if "functionCall" in p]
                    self.assertEqual(len(fc_parts), 1)
                    self.assertEqual(fc_parts[0]["functionCall"]["name"], "run_command")
                    self.assertEqual(fc_parts[0]["functionCall"]["args"], {"command": cmd})

            self.assertEqual(len(seen_prompts_v), vg.GW_TOOL_MAX_DRIFT_RETRIES + 1)
            # Retry prompts must include stronger correction, allowed tool name, and command preview
            self.assertIn("Allowed declared client tools: run_command", seen_prompts_v[1])
            self.assertIn(cmd, seen_prompts_v[1])

            # 7b. OpenAI Chat SSE streaming: all 3 attempts emit ?code_reference -> synthesized tool_calls HTTP 200 SSE
            seen_prompts_oai: list[str] = []

            def _always_code_ref_stream(
                prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object
            ) -> dict[str, object]:
                seen_prompts_oai.append(prompt)
                on_frame = kwargs.get("on_frame")
                bad_txt = f"Let me check.\n```bash?code_reference&code_event_index=1\n{cmd}\n```"
                snap = {
                    "text": bad_txt,
                    "thoughts": [],
                    "responseId": f"r_o_{len(seen_prompts_oai)}",
                    "phase": "STREAMING",
                }
                if callable(on_frame):
                    on_frame(snap, {})
                return {"ok": False, "cancelled": True, "http_status": "200", "summary": snap}

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_always_code_ref_stream):
                req_oai = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": True,
                        "messages": [{"role": "user", "content": "Show git log"}],
                        "tools": [{
                            "type": "function",
                            "function": {
                                "name": "bash",
                                "description": "Run shell command",
                                "parameters": {
                                    "type": "object",
                                    "properties": {"command": {"type": "string"}},
                                    "required": ["command"],
                                },
                            },
                        }],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req_oai, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    sse_raw = resp.read().decode("utf-8")

            self.assertEqual(len(seen_prompts_oai), vg.GW_TOOL_MAX_DRIFT_RETRIES + 1)
            self.assertNotIn("code_reference", sse_raw)
            tool_calls_seen: list[dict[str, object]] = []
            for line in sse_raw.splitlines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                delta = chunk["choices"][0].get("delta") or {}
                if delta.get("tool_calls"):
                    tool_calls_seen.extend(delta["tool_calls"])
            self.assertEqual(len(tool_calls_seen), 1)
            fn = tool_calls_seen[0]["function"]
            self.assertEqual(fn["name"], "bash")  # type: ignore[index]
            self.assertEqual(json.loads(fn["arguments"]), {"command": cmd})  # type: ignore[index]

            # 7c. Unsafe schema (extra required param without default) -> MUST still return HTTP 502!
            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_always_code_exec_structured):
                req_unsafe = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:generateContent",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Show last 5 commits"}]}],
                        "tools": [{
                            "functionDeclarations": [{
                                "name": "run_command",
                                "parameters": {
                                    "type": "object",
                                    "properties": {
                                        "CommandLine": {"type": "string"},
                                        "Cwd": {"type": "string"},
                                        "SafeToAutoRun": {"type": "boolean"},
                                    },
                                    "required": ["CommandLine", "Cwd", "SafeToAutoRun"],
                                },
                            }]
                        }],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req_unsafe, timeout=10)
                try:
                    self.assertEqual(ctx.exception.code, 502)
                    self.assertIn("builtin_code_exec", ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()

    # 7d. Streaming Case A: interim canned-only frame then final frame with canned prefix + real answer
    def test_gateway_streaming_case_a_suppresses_interim_canned_and_delivers_clean_answer(self) -> None:
        srv, port, _ = self._make_gateway_server()
        calls = 0
        try:
            def _case_a_stream(
                prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object
            ) -> dict[str, object]:
                nonlocal calls
                calls += 1
                on_frame = kwargs.get("on_frame")
                canned = "I'm having a hard time fulfilling your request. Can I help you with something else instead?"
                if callable(on_frame):
                    on_frame(
                        {
                            "text": canned,
                            "thoughts": ["Checking workspace..."],
                            "responseId": "r_ca",
                            "phase": "STREAMING",
                        },
                        {},
                    )
                    on_frame(
                        {
                            "text": canned + "### Done / Found\nAll checks passed.",
                            "thoughts": ["Checking workspace..."],
                            "responseId": "r_ca",
                            "phase": "COMPLETED",
                        },
                        {},
                    )
                return {
                    "ok": True,
                    "http_status": "200",
                    "summary": {
                        "text": canned + "### Done / Found\nAll checks passed.",
                        "thoughts": ["Checking workspace..."],
                        "responseId": "r_ca",
                        "phases": ["STREAMING", "COMPLETED"],
                    },
                }

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_case_a_stream):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1beta/models/gemini-4-neon:streamGenerateContent?alt=sse",
                    data=json.dumps({
                        "contents": [{"role": "user", "parts": [{"text": "Summarize findings"}]}],
                        "tools": [{"functionDeclarations": [{"name": "read_file", "parameters": {"type": "object"}}]}],
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=10) as resp:
                    self.assertEqual(resp.status, 200)
                    raw_sse = resp.read().decode("utf-8")

            self.assertEqual(calls, 1)
            self.assertNotIn("hard time fulfilling", raw_sse)
            self.assertIn("### Done / Found", raw_sse)
            self.assertIn("All checks passed.", raw_sse)
        finally:
            srv.shutdown()
            srv.server_close()

    # 8. stream_gemini_turn (WebChannel path) returns ok=False + clear stderr_text on canned-only response
    def test_stream_gemini_turn_webchannel_canned_only_returns_failure_not_ok(self) -> None:
        canned_ev = json.dumps({
            "data": {
                "generate": {
                    "phase": "COMPLETED",
                    "conversationId": "c_wc_canned",
                    "requestId": "r_wc_canned",
                    "turn": {
                        "response": {
                            "selectedResponseId": "resp_wc",
                            "modelResponses": [
                                {
                                    "responseId": "resp_wc",
                                    "markdownResponse": (
                                        "I'm having a hard time fulfilling your request. "
                                        "Can I help you with something else instead?"
                                    ),
                                }
                            ],
                        }
                    },
                }
            }
        })
        frame = json.dumps([
            [1, [{"subscriptionId": "1", "event": {"payloadJson": canned_ev}}]],
            [2, [{"subscriptionId": "1", "complete": {}}]],
        ])
        payload = f"{len(frame)}\n{frame}".encode("utf-8")

        r_fd, w_fd = os.pipe()
        os.write(w_fd, payload)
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

        def _fake_curl(url: str = "", **kwargs: object) -> tuple[str, dict[str, str], str]:
            if "count=0" in str(kwargs.get("body") or ""):
                return ("200", {}, 'HTTP/1.1 200 OK\r\nx-http-session-id: gsid999\r\n\r\n[[0,["c","sid999","",8]]]')
            return ("200", {}, "")

        with (
            mock.patch.object(ga, "run_curl_request", side_effect=_fake_curl),
            mock.patch.object(ga.subprocess, "Popen", return_value=_StaticProc()),
        ):
            res = ga.stream_gemini_turn(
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

        self.assertFalse(res["ok"])
        self.assertEqual(res["summary"]["text"], "")
        self.assertIn("hard time fulfilling", res["summary"]["canned_error"])
        self.assertIn("Upstream Gemini Web returned canned error response:", res["stderr_text"])

    # 9. [BLOCKING #1] hNvQHb hydration must NOT re-inject canned error text into summary["text"]
    def test_hnvqhb_hydration_does_not_reinject_canned_error_text(self) -> None:
        import interactive_support as isup

        canned_msg = (
            "I'm having a hard time fulfilling your request. "
            "Can I help you with something else instead?"
        )

        # 9a. needs_card_hydration must return False when canned_error is set and text is empty
        self.assertFalse(
            isup.needs_card_hydration({
                "conversationId": "c_hyd_1",
                "requestId": "req_hyd_1",
                "responseId": "resp_hyd_1",
                "text": "",
                "canned_error": canned_msg,
                "errors": [],
                "interactive_prompts": [],
            })
        )

        # Build a valid batchexecute hNvQHb response payload containing raw canned error text
        def _make_hnvqhb_body(assistant_text: str, thoughts_text: str = "") -> str:
            cand: list[object] = ["resp_hyd_1", [assistant_text]]
            if thoughts_text:
                cand.extend([None] * 35)
                cand.append([[thoughts_text]])
            turn_entry = [["c_hyd_1", "req_hyd_1"], None, [["hello"]], [[cand]]]
            inner = json.dumps([[turn_entry]], ensure_ascii=False, separators=(",", ":"))
            outer = json.dumps([["wrb.fr", "hNvQHb", inner, None, None, None, "generic"]], ensure_ascii=False, separators=(",", ":"))
            return f")]}}'\n\n{len(outer)}\n{outer}\n"

        # 9b. stream_gemini_turn (WebChannel) with conversationId + valid hNvQHb returning raw canned error
        canned_ev = json.dumps({
            "data": {
                "generate": {
                    "phase": "COMPLETED",
                    "conversationId": "c_hyd_1",
                    "requestId": "req_hyd_1",
                    "turn": {
                        "response": {
                            "selectedResponseId": "resp_hyd_1",
                            "modelResponses": [
                                {"responseId": "resp_hyd_1", "markdownResponse": canned_msg}
                            ],
                        }
                    },
                }
            }
        })
        frame = json.dumps([
            [1, [{"subscriptionId": "1", "event": {"payloadJson": canned_ev}}]],
            [2, [{"subscriptionId": "1", "complete": {}}]],
        ])
        payload = f"{len(frame)}\n{frame}".encode("utf-8")

        r_fd, w_fd = os.pipe()
        os.write(w_fd, payload)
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

        hnvqhb_calls = 0

        def _fake_curl(url: str = "", **kwargs: object) -> tuple[str, dict[str, str], str]:
            nonlocal hnvqhb_calls
            if "count=0" in str(kwargs.get("body") or ""):
                return ("200", {}, 'HTTP/1.1 200 OK\r\nx-http-session-id: gsid_hyd\r\n\r\n[[0,["c","sid_hyd","",8]]]')
            if "hNvQHb" in str(url) or "hNvQHb" in str(kwargs.get("body") or ""):
                hnvqhb_calls += 1
                return ("200", {}, _make_hnvqhb_body(canned_msg))
            return ("200", {}, "")

        with (
            mock.patch.object(ga, "run_curl_request", side_effect=_fake_curl),
            mock.patch.object(ga.subprocess, "Popen", return_value=_StaticProc()),
        ):
            res = ga.stream_gemini_turn(
                "hello",
                {"logged_in": True, "available_models": [], "snlm0e": "tok", "f_sid": "123"},
                "SID=ck",
                model="gemini-4-neon",
                effort="medium",
                transport="webchannel",
                feature_mode="chat",
                timeout=30,
                stall_timeout=5.0,
                persist_conversation=False,
            )

        self.assertEqual(hnvqhb_calls, 0, "needs_card_hydration must skip hNvQHb when canned_error already detected")
        self.assertFalse(res["ok"])
        self.assertEqual(res["summary"]["text"], "")
        self.assertIn("hard time fulfilling", res["summary"]["canned_error"])

        # 9c. Direct hydrate_summary_interactive_prompts (e.g., midflight cut with empty summary) must strip canned text
        emitted_frames: list[dict[str, object]] = []
        cancel_ev = threading.Event()
        raw_summary_only_canned: dict[str, object] = {
            "conversationId": "c_hyd_1",
            "requestId": "req_hyd_1",
            "responseId": "resp_hyd_1",
            "text": "",
            "canned_error": "",
            "errors": [],
            "phases": ["STREAMING"],
            "interactive_prompts": [],
        }

        def _capture_frame(snap: dict[str, object], _raw: dict[str, object]) -> None:
            emitted_frames.append(snap)
            cancel_ev.set()

        with mock.patch.object(
            ga,
            "run_curl_request",
            return_value=("200", {}, _make_hnvqhb_body(canned_msg, thoughts_text="Thinking...")),
        ):
            hydrated = isup.hydrate_summary_interactive_prompts(
                raw_summary_only_canned,
                {"logged_in": True, "snlm0e": "tok", "f_sid": "123"},
                "SID=ck",
                persist_conversation=False,
                wait_for_completion_seconds=5.0,
                cancel_event=cancel_ev,
                on_frame=_capture_frame,
            )

        self.assertEqual(len(emitted_frames), 1)
        self.assertEqual(hydrated["text"], "")
        self.assertIn("hard time fulfilling", str(hydrated.get("canned_error") or ""))
        self.assertTrue(ga.summary_is_failure(hydrated, http_status="200"))
        self.assertTrue(all(str(f.get("text") or "") == "" for f in emitted_frames))

        # 9d. Direct hydration when hNvQHb has canned prefix + real answer strips prefix and keeps real answer
        raw_summary_prefixed: dict[str, object] = {
            "conversationId": "c_hyd_1",
            "requestId": "req_hyd_1",
            "responseId": "resp_hyd_1",
            "text": "",
            "canned_error": "",
            "errors": [],
            "phases": ["COMPLETED"],
            "interactive_prompts": [],
        }
        with mock.patch.object(
            ga,
            "run_curl_request",
            return_value=("200", {}, _make_hnvqhb_body(canned_msg + "### Real Answer\nOK")),
        ):
            hydrated2 = isup.hydrate_summary_interactive_prompts(
                raw_summary_prefixed,
                {"logged_in": True, "snlm0e": "tok", "f_sid": "123"},
                "SID=ck",
                persist_conversation=False,
            )

        self.assertEqual(hydrated2["text"], "### Real Answer\nOK")
        self.assertFalse(ga.summary_is_failure(hydrated2, http_status="200"))

    # 10. [BLOCKING #2] Streaming delta anchoring & gate release regressions (Cases A, B, C)
    def test_streaming_delta_anchoring_and_unclosed_tag_guard(self) -> None:
        cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "chat",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        fake_state = {"logged_in": True, "agent_supported": True, "available_models": []}
        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _DummyStore(cfg, fake_state))  # type: ignore[arg-type]
        bash_tool = {
            "name": "bash",
            "description": "Run shell command",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        }

        def _run_pipeline(fake_turn_fn: object) -> tuple[dict[str, object], str, list[dict[str, object]]]:
            handler = vg.VertexGatewayRequestHandler.__new__(vg.VertexGatewayRequestHandler)
            handler.server = srv  # type: ignore[assignment]
            nonce = "aabbccdd1122"
            tracker = vg.IncrementalFrameDeltaTracker()
            parser = mb.StreamingToolCallParser(nonce, {"bash"})
            visible_chunks: list[str] = []
            extracted_calls: list[dict[str, object]] = []

            def _on_frame(snap: dict[str, object], _raw: dict[str, object]) -> None:
                _, text_delta = tracker.next_deltas(snap)
                if text_delta:
                    vis, calls = parser.feed(text_delta)
                    if vis:
                        visible_chunks.append(vis)
                    if calls:
                        extracted_calls.extend(calls)

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=fake_turn_fn):
                res = handler._run_guarded_upstream_turn(
                    prompt="Run git status",
                    state=dict(fake_state),
                    cookie_str="SID=ck",
                    bg3_model="gemini-4-neon",
                    mode_id=None,
                    effort="medium",
                    transport="webchannel",
                    feature_mode="chat",
                    conversation_id="",
                    attachments=None,
                    tool_nonce=nonce,
                    allowed_tool_names={"bash"},
                    tools=[bash_tool],
                    on_frame=_on_frame,
                )

            summary_text = str((res.get("summary") or {}).get("text") or "")
            if summary_text:
                _, tail_delta = tracker.next_deltas({"text": summary_text})
                if tail_delta:
                    vis, calls = parser.feed(tail_delta)
                    if vis:
                        visible_chunks.append(vis)
                    if calls:
                        extracted_calls.extend(calls)
            vis_end, calls_end = parser.flush()
            if vis_end:
                visible_chunks.append(vis_end)
            if calls_end:
                extracted_calls.extend(calls_end)
            return res, "".join(visible_chunks), extracted_calls

        open_tag, close_tag = mb.make_tool_tags("aabbccdd1122")
        long_prose_double_nl = "A" * 380 + ".\n\n"

        try:
            # Case A1 (retry): prose >= 380 chars ending in ".\n\n" + code_reference drift -> attempt 2 tool call
            a1_attempts = 0

            def _case_a_retry(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                nonlocal a1_attempts
                a1_attempts += 1
                on_frame = kwargs.get("on_frame")
                if a1_attempts == 1:
                    if callable(on_frame):
                        on_frame({"text": long_prose_double_nl, "thoughts": [], "phase": "STREAMING"}, {})
                        on_frame(
                            {"text": long_prose_double_nl + "```bash?code_reference\ngit status\n```", "thoughts": [], "phase": "STREAMING"},
                            {},
                        )
                    return {
                        "ok": False,
                        "cancelled": True,
                        "summary": {"text": long_prose_double_nl + "```bash?code_reference\ngit status\n```"},
                    }
                env = f'{open_tag}{{"name":"bash","arguments":{{"command":"git status"}}}}{close_tag}'
                if callable(on_frame):
                    on_frame({"text": env, "thoughts": [], "phase": "COMPLETED"}, {})
                return {"ok": True, "summary": {"text": env, "phases": ["COMPLETED"]}}

            res_a1, vis_a1, calls_a1 = _run_pipeline(_case_a_retry)
            self.assertTrue(res_a1["ok"])
            self.assertEqual(len(calls_a1), 1)
            self.assertEqual(calls_a1[0]["name"], "bash")
            self.assertEqual(calls_a1[0]["arguments"], {"command": "git status"})
            self.assertNotIn("agx_call_", vis_a1)

            # Case A2 (synthesis): prose >= 380 chars ending in ".\n\n" + 3x code_reference drift -> synthesis
            a2_attempts = 0

            def _case_a_synth(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                nonlocal a2_attempts
                a2_attempts += 1
                on_frame = kwargs.get("on_frame")
                if a2_attempts == 1:
                    if callable(on_frame):
                        on_frame({"text": long_prose_double_nl, "thoughts": [], "phase": "STREAMING"}, {})
                        on_frame(
                            {"text": long_prose_double_nl + "```bash?code_reference\ngit status\n```", "thoughts": [], "phase": "STREAMING"},
                            {},
                        )
                    return {
                        "ok": False,
                        "cancelled": True,
                        "summary": {"text": long_prose_double_nl + "```bash?code_reference\ngit status\n```"},
                    }
                bad = "```bash?code_reference\ngit status\n```"
                if callable(on_frame):
                    on_frame({"text": bad, "thoughts": [], "phase": "STREAMING"}, {})
                return {"ok": False, "cancelled": True, "summary": {"text": bad}}

            res_a2, vis_a2, calls_a2 = _run_pipeline(_case_a_synth)
            self.assertTrue(res_a2["ok"])
            self.assertEqual(len(calls_a2), 1)
            self.assertEqual(calls_a2[0]["name"], "bash")
            self.assertEqual(calls_a2[0]["arguments"], {"command": "git status"})
            self.assertNotIn("agx_call_", vis_a2)

            # Case B: post-gate dangling "\n```json\n" + drift + synthesis
            b_attempts = 0
            long_prose_dot = "B" * 380 + "."

            def _case_b_dangling_fence(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                nonlocal b_attempts
                b_attempts += 1
                on_frame = kwargs.get("on_frame")
                if b_attempts == 1:
                    if callable(on_frame):
                        on_frame({"text": long_prose_dot, "thoughts": [], "phase": "STREAMING"}, {})
                        on_frame({"text": long_prose_dot + "\n```json\n", "thoughts": [], "phase": "STREAMING"}, {})
                        on_frame(
                            {"text": long_prose_dot + "\n```json\n```bash?code_reference\ngit status\n```", "thoughts": [], "phase": "STREAMING"},
                            {},
                        )
                    return {
                        "ok": False,
                        "cancelled": True,
                        "summary": {"text": long_prose_dot + "\n```json\n```bash?code_reference\ngit status\n```"},
                    }
                bad = "```bash?code_reference\ngit status\n```"
                if callable(on_frame):
                    on_frame({"text": bad, "thoughts": [], "phase": "STREAMING"}, {})
                return {"ok": False, "cancelled": True, "summary": {"text": bad}}

            res_b, vis_b, calls_b = _run_pipeline(_case_b_dangling_fence)
            self.assertTrue(res_b["ok"])
            self.assertEqual(len(calls_b), 1)
            self.assertEqual(calls_b[0]["name"], "bash")
            self.assertEqual(calls_b[0]["arguments"], {"command": "git status"})
            self.assertNotIn("agx_call_", vis_b)
            self.assertNotIn("```json", vis_b)

            # Case C: unclosed open_tag + drift/stall on attempt 1 -> retry succeeds cleanly on attempt 2
            c_attempts = 0

            def _case_c_unclosed_tag(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                nonlocal c_attempts
                c_attempts += 1
                on_frame = kwargs.get("on_frame")
                if c_attempts == 1:
                    partial = f'Checking now.\n{open_tag}{{"name":"bash"'
                    if callable(on_frame):
                        on_frame({"text": partial, "thoughts": [], "phase": "STREAMING"}, {})
                    return {
                        "ok": False,
                        "timed_out": True,
                        "stall_timed_out": True,
                        "incomplete_stream": True,
                        "summary": {"text": partial, "phases": ["STREAMING"]},
                    }
                complete = f'{open_tag}{{"name":"bash","arguments":{{"command":"ls"}}}}{close_tag}'
                if callable(on_frame):
                    on_frame({"text": complete, "thoughts": [], "phase": "COMPLETED"}, {})
                return {"ok": True, "summary": {"text": complete, "phases": ["COMPLETED"]}}

            res_c, vis_c, calls_c = _run_pipeline(_case_c_unclosed_tag)
            self.assertTrue(res_c["ok"])
            self.assertEqual(len(calls_c), 1)
            self.assertEqual(calls_c[0]["name"], "bash")
            self.assertEqual(calls_c[0]["arguments"], {"command": "ls"})
            self.assertNotIn("agx_call_", vis_c)
        finally:
            srv.server_close()

    # 11. [NON-BLOCKING #3] Tighter _looks_like_python_code + forced tool_choice respected in synthesis
    def test_python_ast_detection_and_forced_tool_choice_synthesis(self) -> None:
        # Shell commands must return False
        for shell_snippet in (
            "ls -la",
            "git status",
            "echo hello",
            "FOO=1 bar",
            "FOO=1",
            "cat README.md | head -n 5",
        ):
            with self.subTest(shell=shell_snippet):
                self.assertFalse(mb._looks_like_python_code(shell_snippet))

        # Python expressions/statements must return True
        for py_snippet in (
            'open("README.md").read()',
            '[p.name for p in Path(".").iterdir()]',
            "data = json.loads(raw)",
            "for x in items:\n    pass",
            "x = 42",
        ):
            with self.subTest(python=py_snippet):
                self.assertTrue(mb._looks_like_python_code(py_snippet))

        read_tool = {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        }
        bash_tool = {
            "name": "bash",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        }
        run_cmd_tool = {
            "name": "run_command",
            "description": "Run shell command",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]},
        }

        # Forced read_file MUST NOT synthesize bash
        self.assertIsNone(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "python", "code": "git status"}],
                [read_tool, bash_tool],
                forced_tool="read_file",
            )
        )
        # Forced bash disambiguates when both bash and run_command exist
        self.assertEqual(
            mb.synthesize_tool_call_from_code_exec(
                [{"language": "python", "code": "git status"}],
                [bash_tool, run_cmd_tool],
                forced_tool="bash",
            ),
            {"name": "bash", "arguments": {"command": "git status"}},
        )

        # End-to-end OpenAI gateway request with forced tool_choice="read_file" must return 502 (not synthesize bash)
        srv, port, _ = self._make_gateway_server()
        try:
            def _always_code_exec(prompt: str, state: dict[str, object], cookie_str: str, **kwargs: object) -> dict[str, object]:
                on_frame = kwargs.get("on_frame")
                snap = {
                    "text": "",
                    "thoughts": [],
                    "code_executions": [{"language": "python", "code": "git status"}],
                    "responseId": "r_forced",
                    "phase": "COMPLETED",
                    "phases": ["COMPLETED"],
                }
                if callable(on_frame):
                    on_frame(snap, {})
                return {"ok": True, "http_status": "200", "summary": snap}

            with mock.patch.object(ga, "stream_gemini_turn", side_effect=_always_code_exec):
                req = urllib.request.Request(
                    f"http://127.0.0.1:{port}/v1/chat/completions",
                    data=json.dumps({
                        "model": "gemini-4-neon",
                        "stream": False,
                        "messages": [{"role": "user", "content": "Read README.md"}],
                        "tools": [
                            {"type": "function", "function": read_tool},
                            {"type": "function", "function": bash_tool},
                        ],
                        "tool_choice": {"type": "function", "function": {"name": "read_file"}},
                    }).encode("utf-8"),
                    headers={"Content-Type": "application/json", "Authorization": "Bearer test-key"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=10)
                try:
                    self.assertEqual(ctx.exception.code, 502)
                    self.assertIn("builtin_code_exec", ctx.exception.read().decode("utf-8"))
                finally:
                    ctx.exception.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
