from __future__ import annotations

import json
import select
import socket
import ssl
import sys
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import account_pool as ap
import agx_cli as ga
import interactive_support as isup
import vertex_gateway as vg


def _watcher_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith("agx-client-disconnect-watcher-")]


def _make_two_slots() -> list[ap.AccountSlot]:
    state = {"logged_in": True, "agent_supported": True, "available_models": []}
    return [
        ap.AccountSlot(
            name="slot1",
            is_legacy_root=False,
            account_dir=Path("/tmp/agx-test-slot1"),
            cookie_file=Path("/tmp/agx-test-slot1/cookie.txt"),
            state_file=Path("/tmp/agx-test-slot1/state.json"),
            cdp_profile_dir=Path("/tmp/agx-test-slot1/cdp-profile"),
            cookie_str="SID=ck1",
            state=dict(state),
            enabled=True,
            is_active=True,
        ),
        ap.AccountSlot(
            name="slot2",
            is_legacy_root=False,
            account_dir=Path("/tmp/agx-test-slot2"),
            cookie_file=Path("/tmp/agx-test-slot2/cookie.txt"),
            state_file=Path("/tmp/agx-test-slot2/state.json"),
            cdp_profile_dir=Path("/tmp/agx-test-slot2/cdp-profile"),
            cookie_str="SID=ck2",
            state=dict(state),
            enabled=True,
            is_active=False,
        ),
    ]


class _StaticStore:
    def __init__(self) -> None:
        self._cfg = {
            "host": "127.0.0.1",
            "port": 0,
            "project": "agx-test",
            "location": "global",
            "feature_mode": "",
            "keys": [{"id": "k1", "key": "test-key", "enabled": True}],
        }
        self._state = {"logged_in": True, "agent_supported": True, "available_models": []}

    def get_config(self) -> dict[str, Any]:
        return self._cfg

    def get_auth_and_state(self) -> tuple[str, dict[str, Any]]:
        return "SID=ck", dict(self._state)


def _send_raw_http_post(
    port: int,
    path: str,
    payload: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> socket.socket:
    body_bytes = json.dumps(payload).encode("utf-8")
    hdrs = {
        "Host": f"127.0.0.1:{port}",
        "Content-Type": "application/json",
        "Content-Length": str(len(body_bytes)),
        "Connection": "keep-alive",
    }
    if headers:
        hdrs.update(headers)
    head = f"POST {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in hdrs.items()) + "\r\n"
    sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
    sock.sendall(head.encode("ascii") + body_bytes)
    return sock


class ClientDisconnectWatcherUnitTests(unittest.TestCase):
    def test_non_socket_and_none_yield_unset_event_without_spawning_thread(self) -> None:
        class _DummyConn:
            pass

        for obj in (None, _DummyConn(), "not-a-socket"):
            before = set(_watcher_threads())
            with vg._watch_client_disconnect(obj, poll_interval=0.05) as ev:
                self.assertIsInstance(ev, threading.Event)
                self.assertFalse(ev.is_set())
                self.assertEqual(set(_watcher_threads()) - before, set())

    def test_pipelined_unread_bytes_do_not_trigger_false_disconnect_or_busyspin(self) -> None:
        s_server, s_client = socket.socketpair()
        peek_calls = 0

        class _CountingSocket(socket.socket):
            def __init__(self, real_sock: socket.socket) -> None:
                super().__init__(fileno=real_sock.detach())

            def recv(self, bufsize: int, flags: int = 0) -> bytes:
                nonlocal peek_calls
                if flags & socket.MSG_PEEK:
                    peek_calls += 1
                return super().recv(bufsize, flags)

        wrapped = _CountingSocket(s_server)
        try:
            # Send pipelined unread bytes while keeping client connected.
            s_client.sendall(b"GET /next HTTP/1.1\r\n\r\n")
            with vg._watch_client_disconnect(wrapped, poll_interval=0.05) as ev:
                time.sleep(0.22)
                self.assertFalse(ev.is_set(), "Unread pipelined bytes must not trigger disconnect")
                self.assertGreaterEqual(peek_calls, 1)
                self.assertLessEqual(peek_calls, 10, f"Watcher busy-spun on pipelined bytes ({peek_calls} peeks)")
                # Drain the unread bytes, then close client -> must now detect disconnect.
                drained = wrapped.recv(64)
                self.assertTrue(drained)
                s_client.close()
                self.assertTrue(ev.wait(1.0), "Closing peer socket should trigger disconnect")
        finally:
            wrapped.close()
            try:
                s_client.close()
            except OSError:
                pass
        self.assertEqual(_watcher_threads(), [])

    def test_watcher_select_fallback_detects_disconnect_and_exits_cleanly(self) -> None:
        s_server, s_client = socket.socketpair()
        try:
            with mock.patch.object(select, "poll", None):
                with vg._watch_client_disconnect(s_server, poll_interval=0.05) as ev:
                    self.assertFalse(ev.is_set())
                    s_client.close()
                    self.assertTrue(ev.wait(1.0))
        finally:
            s_server.close()
            try:
                s_client.close()
            except OSError:
                pass
        self.assertEqual(_watcher_threads(), [])

    def test_watcher_guards_value_error_and_not_implemented_on_msg_peek(self) -> None:
        for exc_cls in (ValueError, NotImplementedError, ssl.SSLError):
            s_server, s_client = socket.socketpair()
            try:
                # Subclass socket.socket delegating fileno() to real socket but failing MSG_PEEK.
                class _PeekFailSocket(socket.socket):
                    def __init__(self, real_sock: socket.socket) -> None:
                        super().__init__(fileno=real_sock.detach())

                    def recv(self, bufsize: int, flags: int = 0) -> bytes:
                        if flags & socket.MSG_PEEK:
                            raise exc_cls("MSG_PEEK unsupported")
                        return super().recv(bufsize, flags)

                wrapped = _PeekFailSocket(s_server)
                try:
                    s_client.sendall(b"x")
                    with vg._watch_client_disconnect(wrapped, poll_interval=0.05) as ev:
                        time.sleep(0.15)
                        self.assertFalse(ev.is_set(), f"{exc_cls.__name__} must not false-positive disconnect")
                finally:
                    wrapped.close()
            finally:
                try:
                    s_client.close()
                except OSError:
                    pass
        self.assertEqual(_watcher_threads(), [])

    def test_composite_cancel_event_wait_wakes_on_primary_secondary_and_nested(self) -> None:
        # 1) Secondary wake-up + comp.set() sets secondary without setting primary
        p_sec = threading.Event()
        s_sec = threading.Event()
        comp_sec = vg._CompositeCancelEvent(p_sec, s_sec)

        t0 = time.monotonic()
        self.assertFalse(comp_sec.wait(0.06))
        self.assertGreaterEqual(time.monotonic() - t0, 0.04)

        sec_timer = threading.Timer(0.05, comp_sec.set)
        sec_timer.start()
        try:
            t1 = time.monotonic()
            self.assertTrue(comp_sec.wait(2.0))
            self.assertLess(time.monotonic() - t1, 0.5)
            self.assertTrue(comp_sec.is_set())
            self.assertTrue(s_sec.is_set())
            self.assertFalse(p_sec.is_set(), "Composite .set() must only set secondary, never primary")
        finally:
            sec_timer.join(timeout=2.0)

        # 2) Nested composite: setting root primary wakes nested wait promptly
        p = threading.Event()
        s = threading.Event()
        c1 = vg._CompositeCancelEvent(p, s)
        d = threading.Event()
        nested = vg._CompositeCancelEvent(c1, d)

        t2 = time.monotonic()
        self.assertFalse(nested.wait(0.06))
        self.assertGreaterEqual(time.monotonic() - t2, 0.04)

        prim_timer = threading.Timer(0.05, p.set)
        prim_timer.start()
        try:
            t3 = time.monotonic()
            self.assertTrue(nested.wait(2.0))
            self.assertLess(time.monotonic() - t3, 0.5)
            self.assertTrue(nested.is_set())
            self.assertFalse(s.is_set())
            self.assertFalse(d.is_set())
        finally:
            prim_timer.join(timeout=2.0)


class GatewayClientDisconnectCancellationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.logged_entries: list[dict[str, Any]] = []
        self.log_event = threading.Event()

        def _on_log(entry: dict[str, Any]) -> None:
            self.logged_entries.append(entry)
            self.log_event.set()

        self.srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _StaticStore(), on_log=_on_log)  # type: ignore[arg-type]
        self.port = self.srv.server_port
        self.srv_thread = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.srv_thread.start()

    def tearDown(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()
        self.srv_thread.join(timeout=2.0)

    def _run_disconnect_scenario(
        self,
        *,
        path: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        use_two_slot_pool: bool = True,
    ) -> dict[str, Any]:
        started = threading.Event()
        finished = threading.Event()
        calls: list[dict[str, Any]] = []
        cancel_elapsed: list[float] = []
        cancel_seen: list[bool] = []

        def _blocking_turn(
            prompt: str,
            state: dict[str, Any],
            cookie_str: str,
            **kwargs: Any,
        ) -> dict[str, Any]:
            calls.append({"cookie": cookie_str, "has_cancel": kwargs.get("cancel_event") is not None})
            started.set()
            cev = kwargs.get("cancel_event")
            t0 = time.monotonic()
            was_cancelled = bool(cev.wait(10.0)) if cev is not None else False
            cancel_elapsed.append(time.monotonic() - t0)
            cancel_seen.append(was_cancelled)
            finished.set()
            return {
                "ok": False,
                "http_status": "200",
                "cancelled": was_cancelled,
                "timed_out": False,
                "summary": {},
            }

        slots = _make_two_slots()
        record_failure_mock = mock.Mock()
        patches = [
            mock.patch.object(ga, "stream_gemini_turn", side_effect=_blocking_turn),
            mock.patch.object(ap, "record_account_failure", record_failure_mock),
            mock.patch.object(ap, "record_account_success"),
            mock.patch.object(ap, "save_slot_runtime_state"),
        ]
        if use_two_slot_pool:
            patches.extend([
                mock.patch.object(vg.VertexGatewayRequestHandler, "_is_pool_routing_enabled", return_value=True),
                mock.patch.object(ap, "select_candidate_slots", return_value=slots),
            ])

        with (
            patches[0],
            patches[1],
            patches[2],
            patches[3],
            patches[4] if use_two_slot_pool else mock.MagicMock(),
            patches[5] if use_two_slot_pool else mock.MagicMock(),
        ):
            sock = _send_raw_http_post(self.port, path, payload, headers=headers)
            try:
                self.assertTrue(started.wait(3.0), "Upstream stub did not start in time")
                time.sleep(0.1)
                close_t0 = time.monotonic()
                sock.close()
                self.assertTrue(finished.wait(1.5), "Upstream stub did not abort within 1.5s of client disconnect")
                abort_delay = time.monotonic() - close_t0
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

            self.assertTrue(self.log_event.wait(2.0), "Gateway did not log completed request")

        return {
            "calls": calls,
            "cancel_seen": cancel_seen,
            "cancel_elapsed": cancel_elapsed,
            "abort_delay": abort_delay,
            "record_failure_mock": record_failure_mock,
            "logs": list(self.logged_entries),
        }

    def test_vertex_stream_with_tools_cancels_immediately_without_drift_retry_or_failover(self) -> None:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "List files"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "list_dir",
                            "description": "List directory",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        }
                    ]
                }
            ],
        }
        res = self._run_disconnect_scenario(
            path="/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:streamGenerateContent?alt=sse",
            payload=payload,
            headers={"x-goog-api-key": "test-key"},
            use_two_slot_pool=True,
        )
        self.assertEqual(len(res["calls"]), 1, "Must not run drift retry or fail over to 2nd pool slot")
        self.assertEqual(res["calls"][0]["cookie"], "SID=ck1")
        self.assertEqual(res["cancel_seen"], [True])
        self.assertLess(res["abort_delay"], 1.5)
        res["record_failure_mock"].assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in res["logs"]), f"Expected 499 log, got {res['logs']}")
        self.assertEqual(_watcher_threads(), [], "Watcher thread leaked after request exit")

    def test_openai_chat_sse_disconnect_cancels_upstream_and_logs_499(self) -> None:
        payload = {
            "model": "gemini-4-neon",
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        res = self._run_disconnect_scenario(
            path="/v1/chat/completions",
            payload=payload,
            headers={"Authorization": "Bearer test-key"},
            use_two_slot_pool=True,
        )
        self.assertEqual(len(res["calls"]), 1)
        self.assertEqual(res["cancel_seen"], [True])
        self.assertLess(res["abort_delay"], 1.5)
        res["record_failure_mock"].assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in res["logs"]))
        self.assertEqual(_watcher_threads(), [])

    def test_anthropic_messages_sse_disconnect_cancels_upstream_and_logs_499(self) -> None:
        payload = {
            "model": "gemini-4-neon",
            "max_tokens": 256,
            "stream": True,
            "messages": [{"role": "user", "content": "Hello"}],
        }
        res = self._run_disconnect_scenario(
            path="/v1/messages",
            payload=payload,
            headers={"x-api-key": "test-key", "anthropic-version": "2023-06-01"},
            use_two_slot_pool=True,
        )
        self.assertEqual(len(res["calls"]), 1)
        self.assertEqual(res["cancel_seen"], [True])
        self.assertLess(res["abort_delay"], 1.5)
        res["record_failure_mock"].assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in res["logs"]))
        self.assertEqual(_watcher_threads(), [])

    def test_vertex_non_streaming_generate_content_disconnect_cancels_upstream_and_logs_499(self) -> None:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "Explain quantum computing"}]}],
        }
        res = self._run_disconnect_scenario(
            path="/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:generateContent",
            payload=payload,
            headers={"x-goog-api-key": "test-key"},
            use_two_slot_pool=True,
        )
        self.assertEqual(len(res["calls"]), 1)
        self.assertEqual(res["cancel_seen"], [True])
        self.assertLess(res["abort_delay"], 1.5)
        res["record_failure_mock"].assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in res["logs"]))
        self.assertEqual(_watcher_threads(), [])

    def test_openai_responses_non_streaming_disconnect_cancels_upstream_and_logs_499(self) -> None:
        payload = {
            "model": "gemini-4-neon",
            "stream": False,
            "input": "Hello",
        }
        res = self._run_disconnect_scenario(
            path="/v1/responses",
            payload=payload,
            headers={"Authorization": "Bearer test-key"},
            use_two_slot_pool=True,
        )
        self.assertEqual(len(res["calls"]), 1)
        self.assertEqual(res["cancel_seen"], [True])
        self.assertLess(res["abort_delay"], 1.5)
        res["record_failure_mock"].assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in res["logs"]))
        self.assertEqual(_watcher_threads(), [])

    def test_normal_connected_requests_return_200_with_no_false_disconnect_and_clean_watcher_exit(self) -> None:
        def _ok_turn(prompt: str, state: dict[str, Any], cookie_str: str, **kwargs: Any) -> dict[str, Any]:
            cev = kwargs.get("cancel_event")
            time.sleep(0.35)  # Longer than default 0.25s poll_interval to verify zero false positives
            self.assertFalse(cev is not None and cev.is_set(), "Connected client must not trigger cancel_event")
            snap = {"text": "Hello from Gemini", "thoughts": [], "responseId": "resp-ok", "phase": "COMPLETED"}
            if callable(kwargs.get("on_frame")):
                kwargs["on_frame"](snap, {})
            return {"ok": True, "http_status": "200", "summary": snap}

        with mock.patch.object(ga, "stream_gemini_turn", side_effect=_ok_turn):
            # 1) Non-streaming Vertex generateContent
            req1 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:generateContent",
                data=json.dumps({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                method="POST",
            )
            with urllib.request.urlopen(req1, timeout=5) as resp1:
                self.assertEqual(resp1.status, 200)
                data1 = json.loads(resp1.read().decode("utf-8"))
                self.assertEqual(data1["candidates"][0]["content"]["parts"][0]["text"], "Hello from Gemini")

            # 2) Streaming Vertex streamGenerateContent (SSE)
            req2 = urllib.request.Request(
                f"http://127.0.0.1:{self.port}/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:streamGenerateContent?alt=sse",
                data=json.dumps({"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "x-goog-api-key": "test-key"},
                method="POST",
            )
            with urllib.request.urlopen(req2, timeout=5) as resp2:
                self.assertEqual(resp2.status, 200)
                body2 = resp2.read().decode("utf-8")
                self.assertIn("Hello from Gemini", body2)

        # Wait briefly for handler finally blocks to finish
        time.sleep(0.05)
        self.assertEqual(_watcher_threads(), [], "No watcher threads should linger after normal requests")

    def test_vertex_stream_header_commit_broken_pipe_sets_client_disconnected_and_returns_499(self) -> None:
        cancel_seen_after_emit: list[bool] = []

        def _emit_turn(prompt: str, state: dict[str, Any], cookie_str: str, **kwargs: Any) -> dict[str, Any]:
            snap = {"text": "Chunk 1", "thoughts": [], "responseId": "r1", "phase": "STREAMING"}
            on_frame = kwargs.get("on_frame")
            cev = kwargs.get("cancel_event")
            if callable(on_frame):
                on_frame(snap, {})
            cancel_seen_after_emit.append(bool(cev is not None and cev.is_set()))
            return {"ok": True, "http_status": "200", "summary": snap}

        # Simulate BrokenPipeError occurring specifically during header commit (end_headers)
        with (
            mock.patch.object(ga, "stream_gemini_turn", side_effect=_emit_turn),
            mock.patch.object(
                vg.VertexGatewayRequestHandler,
                "end_headers",
                side_effect=BrokenPipeError("peer reset on header commit"),
            ),
        ):
            sock = _send_raw_http_post(
                self.port,
                "/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:streamGenerateContent?alt=sse",
                {"contents": [{"role": "user", "parts": [{"text": "Hi"}]}]},
                headers={"x-goog-api-key": "test-key"},
            )
            try:
                self.assertTrue(self.log_event.wait(3.0))
            finally:
                sock.close()

        self.assertEqual(cancel_seen_after_emit, [True], "Header commit BrokenPipeError must set cancel_event")
        self.assertTrue(
            any(entry.get("status") == 499 for entry in self.logged_entries),
            f"Expected 499 log on header commit BrokenPipeError, got {self.logged_entries}",
        )
        self.assertEqual(_watcher_threads(), [])

    def test_vertex_stream_disconnect_during_drift_retry_attempt_2_cancels_cleanly(self) -> None:
        attempt2_started = threading.Event()
        attempt2_finished = threading.Event()
        calls: list[dict[str, Any]] = []
        attempt2_cancelled: list[bool] = []

        def _drift_then_block_turn(
            prompt: str,
            state: dict[str, Any],
            cookie_str: str,
            **kwargs: Any,
        ) -> dict[str, Any]:
            attempt_num = len(calls) + 1
            calls.append({"attempt": attempt_num, "cookie": cookie_str})
            if attempt_num == 1:
                # Trigger a real drift retry (stall_timed_out -> drift_reason="stream_stall")
                return {
                    "ok": False,
                    "http_status": "200",
                    "cancelled": False,
                    "timed_out": True,
                    "stall_timed_out": True,
                    "summary": {"text": "", "thoughts": [], "phases": ["STREAMING"]},
                }
            attempt2_started.set()
            cev = kwargs.get("cancel_event")
            was_cancelled = bool(cev.wait(10.0)) if cev is not None else False
            attempt2_cancelled.append(was_cancelled)
            attempt2_finished.set()
            return {
                "ok": False,
                "http_status": "200",
                "cancelled": was_cancelled,
                "timed_out": False,
                "summary": {},
            }

        slots = _make_two_slots()
        record_failure_mock = mock.Mock()
        payload = {
            "contents": [{"role": "user", "parts": [{"text": "Inspect directory"}]}],
            "tools": [
                {
                    "functionDeclarations": [
                        {
                            "name": "list_dir",
                            "description": "List directory",
                            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                        }
                    ]
                }
            ],
        }

        with (
            mock.patch.object(ga, "stream_gemini_turn", side_effect=_drift_then_block_turn),
            mock.patch.object(vg.VertexGatewayRequestHandler, "_is_pool_routing_enabled", return_value=True),
            mock.patch.object(ap, "select_candidate_slots", return_value=slots),
            mock.patch.object(ap, "record_account_failure", record_failure_mock),
            mock.patch.object(ap, "record_account_success"),
            mock.patch.object(ap, "save_slot_runtime_state"),
        ):
            sock = _send_raw_http_post(
                self.port,
                "/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:streamGenerateContent?alt=sse",
                payload,
                headers={"x-goog-api-key": "test-key"},
            )
            try:
                self.assertTrue(attempt2_started.wait(3.0), "Drift retry attempt #2 did not start")
                time.sleep(0.05)
                close_t0 = time.monotonic()
                sock.close()
                self.assertTrue(
                    attempt2_finished.wait(1.5),
                    "Drift retry attempt #2 did not abort within 1.5s of client disconnect",
                )
                abort_delay = time.monotonic() - close_t0
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

            self.assertTrue(self.log_event.wait(2.0), "Gateway did not log completed request")

        self.assertEqual(len(calls), 2, f"Expected exactly 2 attempts (no attempt 3, no failover), got {calls}")
        self.assertEqual([c["cookie"] for c in calls], ["SID=ck1", "SID=ck1"])
        self.assertEqual(attempt2_cancelled, [True])
        self.assertLess(abort_delay, 1.5)
        record_failure_mock.assert_not_called()
        self.assertTrue(
            any(entry.get("status") == 499 for entry in self.logged_entries),
            f"Expected 499 log on drift retry attempt #2 disconnect, got {self.logged_entries}",
        )
        self.assertEqual(_watcher_threads(), [])


class CancellationHardeningTests(unittest.TestCase):
    def test_stream_gemini_turn_skips_initial_xsrf_refresh_when_already_cancelled(self) -> None:
        cancel_ev = threading.Event()
        cancel_ev.set()
        state: dict[str, Any] = {"logged_in": True, "available_models": []}
        xsrf_mock = mock.Mock(return_value="xsrf-tok")
        http_mock = mock.Mock()
        auth_mock = mock.Mock()

        with (
            mock.patch.object(ga, "_refresh_xsrf_threadsafe", xsrf_mock),
            mock.patch.object(ga, "_stream_http_raw_callback", http_mock),
            mock.patch.object(ga, "_try_auto_refresh_session", auth_mock),
        ):
            res = ga.stream_gemini_turn(
                "hello",
                state,
                "SID=ck1",
                transport="http",
                cancel_event=cancel_ev,
            )

        self.assertFalse(res["ok"])
        self.assertTrue(res["cancelled"])
        self.assertEqual(res["summary"], {})
        xsrf_mock.assert_not_called()
        http_mock.assert_not_called()
        auth_mock.assert_not_called()

    def test_stream_gemini_turn_skips_xsrf_400_retry_and_chrome_refresh_when_cancelled(self) -> None:
        # Case 1: cancel_event set during first stream returning XSRF 400 -> skip retry XSRF refresh
        cancel_ev = threading.Event()
        state: dict[str, Any] = {"logged_in": True, "graphql_xsrf": "old-xsrf", "available_models": []}

        def _http_xsrf_400(**kwargs: Any) -> tuple[str, str, list[Any], bool, str, bool]:
            cancel_ev.set()
            return ("400", "XSRF token expired", [], False, "", False)

        xsrf_mock = mock.Mock(return_value="new-xsrf")
        auth_mock = mock.Mock()
        with (
            mock.patch.object(ga, "_stream_http_raw_callback", side_effect=_http_xsrf_400) as http_mock,
            mock.patch.object(ga, "_is_xsrf_400_error", return_value=True),
            mock.patch.object(ga, "_refresh_xsrf_threadsafe", xsrf_mock),
            mock.patch.object(ga, "_has_auth_expiry_error", return_value=True),
            mock.patch.object(ga, "_try_auto_refresh_session", auth_mock),
        ):
            res = ga.stream_gemini_turn("hello", state, "SID=ck1", transport="http", cancel_event=cancel_ev)

        self.assertFalse(res["ok"])
        self.assertTrue(res["cancelled"])
        self.assertEqual(http_mock.call_count, 1)
        xsrf_mock.assert_not_called()
        auth_mock.assert_not_called()

        # Case 2: cancel_event set during XSRF-400 refresh -> skip second stream call
        cancel_ev2 = threading.Event()
        state2: dict[str, Any] = {"logged_in": True, "graphql_xsrf": "old-xsrf", "available_models": []}

        def _refresh_sets_cancel(*args: Any, **kwargs: Any) -> str:
            cancel_ev2.set()
            return "fresh-xsrf"

        with (
            mock.patch.object(
                ga,
                "_stream_http_raw_callback",
                return_value=("400", "XSRF", [], False, "", False),
            ) as http_mock2,
            mock.patch.object(ga, "_is_xsrf_400_error", return_value=True),
            mock.patch.object(ga, "_refresh_xsrf_threadsafe", side_effect=_refresh_sets_cancel),
            mock.patch.object(ga, "_has_auth_expiry_error", return_value=True),
            mock.patch.object(ga, "_try_auto_refresh_session", auth_mock),
        ):
            res2 = ga.stream_gemini_turn("hello", state2, "SID=ck1", transport="http", cancel_event=cancel_ev2)

        self.assertFalse(res2["ok"])
        self.assertTrue(res2["cancelled"])
        self.assertEqual(http_mock2.call_count, 1)
        auth_mock.assert_not_called()

        # Case 3: cancel_event set during Chrome/CDP auth refresh -> persist cookie & do not recurse
        cancel_ev3 = threading.Event()
        state3: dict[str, Any] = {"logged_in": True, "graphql_xsrf": "tok", "available_models": []}

        def _auth_refresh_sets_cancel(*args: Any, **kwargs: Any) -> tuple[bool, str, dict[str, Any]]:
            cancel_ev3.set()
            return (True, "SID=new_ck", {"graphql_xsrf": "tok2"})

        with (
            mock.patch.object(
                ga,
                "_stream_http_raw_callback",
                return_value=("401", "1061", [], False, "", False),
            ) as http_mock3,
            mock.patch.object(ga, "_is_xsrf_400_error", return_value=False),
            mock.patch.object(ga, "_has_auth_expiry_error", return_value=True),
            mock.patch.object(ga, "_try_auto_refresh_session", side_effect=_auth_refresh_sets_cancel),
        ):
            res3 = ga.stream_gemini_turn("hello", state3, "SID=ck1", transport="http", cancel_event=cancel_ev3)

        self.assertFalse(res3["ok"])
        self.assertTrue(res3["cancelled"])
        self.assertEqual(http_mock3.call_count, 1, "Must not recursively call stream_gemini_turn after cancel")
        self.assertEqual(state3.get("_refreshed_cookie"), "SID=new_ck")
        self.assertEqual(state3.get("graphql_xsrf"), "tok2")

    def test_hydrate_summary_interactive_prompts_skips_fetch_when_cancelled(self) -> None:
        # Case 1: already cancelled before entering loop -> fetch_conversation_turns is never called
        cancel_ev = threading.Event()
        cancel_ev.set()
        summary = {
            "conversationId": "c_test",
            "requestId": "req_1",
            "responseId": "resp_1",
            "text": "",
            "phases": ["STREAMING"],
        }
        fetch_mock = mock.Mock(return_value=[])
        frame_mock = mock.Mock()

        with mock.patch.object(isup, "fetch_conversation_turns", fetch_mock):
            out = isup.hydrate_summary_interactive_prompts(
                summary,
                {},
                "SID=ck1",
                wait_for_completion_seconds=30.0,
                cancel_event=cancel_ev,
                on_frame=frame_mock,
            )

        self.assertIs(out, summary)
        fetch_mock.assert_not_called()
        frame_mock.assert_not_called()

        # Case 2: cancelled while fetch_conversation_turns is in-flight -> breaks before emitting frames
        cancel_ev2 = threading.Event()
        summary2 = {
            "conversationId": "c_test",
            "requestId": "req_1",
            "responseId": "resp_1",
            "text": "",
            "phases": ["STREAMING"],
        }

        def _fetch_sets_cancel(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            cancel_ev2.set()
            return [
                {
                    "requestId": "req_1",
                    "responseId": "resp_1",
                    "thoughts": ["thinking..."],
                    "assistant_text": "done",
                    "interactive_prompts": [],
                }
            ]

        frame_mock2 = mock.Mock()
        with mock.patch.object(isup, "fetch_conversation_turns", side_effect=_fetch_sets_cancel):
            out2 = isup.hydrate_summary_interactive_prompts(
                summary2,
                {},
                "SID=ck1",
                wait_for_completion_seconds=30.0,
                cancel_event=cancel_ev2,
                on_frame=frame_mock2,
            )

        self.assertEqual(out2.get("text"), "")
        frame_mock2.assert_not_called()

    def test_execute_pooled_gateway_turn_persists_refreshed_cookie_on_client_disconnect(self) -> None:
        slots = _make_two_slots()
        save_mock = mock.Mock()
        record_failure_mock = mock.Mock()
        record_success_mock = mock.Mock()

        started = threading.Event()
        finished = threading.Event()

        def _turn_refreshes_then_cancels(
            prompt: str,
            state: dict[str, Any],
            cookie_str: str,
            **kwargs: Any,
        ) -> dict[str, Any]:
            state["_refreshed_cookie"] = "SID=fresh_cookie_after_refresh"
            state["graphql_xsrf"] = "fresh_xsrf"
            started.set()
            cev = kwargs.get("cancel_event")
            was_cancelled = bool(cev.wait(5.0)) if cev is not None else False
            finished.set()
            return {
                "ok": False,
                "http_status": "200",
                "cancelled": was_cancelled,
                "timed_out": False,
                "summary": {},
            }

        logged: list[dict[str, Any]] = []
        log_ev = threading.Event()

        def _on_log(entry: dict[str, Any]) -> None:
            logged.append(entry)
            log_ev.set()

        srv = vg.VertexThreadingHTTPServer(("127.0.0.1", 0), _StaticStore(), on_log=_on_log)  # type: ignore[arg-type]
        srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_thread.start()
        try:
            with (
                mock.patch.object(ga, "stream_gemini_turn", side_effect=_turn_refreshes_then_cancels),
                mock.patch.object(vg.VertexGatewayRequestHandler, "_is_pool_routing_enabled", return_value=True),
                mock.patch.object(ap, "select_candidate_slots", return_value=slots),
                mock.patch.object(ap, "save_slot_runtime_state", save_mock),
                mock.patch.object(ap, "record_account_failure", record_failure_mock),
                mock.patch.object(ap, "record_account_success", record_success_mock),
            ):
                sock = _send_raw_http_post(
                    srv.server_port,
                    "/v1beta1/projects/agx-test/locations/global/publishers/google/models/gemini-4-neon:generateContent",
                    {"contents": [{"role": "user", "parts": [{"text": "hi"}]}]},
                    headers={"x-goog-api-key": "test-key"},
                )
                try:
                    self.assertTrue(started.wait(3.0))
                    time.sleep(0.05)
                    sock.close()
                    self.assertTrue(finished.wait(1.5))
                finally:
                    try:
                        sock.close()
                    except OSError:
                        pass
                self.assertTrue(log_ev.wait(2.0))
        finally:
            srv.shutdown()
            srv.server_close()
            srv_thread.join(timeout=2.0)

        save_mock.assert_called_once()
        _, save_kwargs = save_mock.call_args
        self.assertEqual(save_kwargs.get("cookie_str"), "SID=fresh_cookie_after_refresh")
        self.assertFalse(save_kwargs.get("persist_conversation"))
        record_failure_mock.assert_not_called()
        record_success_mock.assert_not_called()
        self.assertTrue(any(entry.get("status") == 499 for entry in logged))


if __name__ == "__main__":
    unittest.main()
