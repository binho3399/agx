from __future__ import annotations

import http.client
import json
import queue
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import agx_cli as ga
import mcp_http
import mcp_server as ms


class McpSessionStoreUnitTests(unittest.TestCase):
    def test_get_or_restore_rehydrates_and_reuses_session(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=4, ttl_sec=60.0)
        sid = "bb-cached-session_01.v2~ok"

        sess1, restored1 = store.get_or_restore(
            sid,
            token_fp="master:aaa",
            scope="full",
            transport="streamable_http",
        )
        self.assertIsNotNone(sess1)
        self.assertTrue(restored1)
        assert sess1 is not None
        self.assertEqual(sess1["session_id"], sid)
        self.assertEqual(sess1["token_fp"], "master:aaa")
        self.assertEqual(sess1["scope"], "full")
        self.assertEqual(sess1["active_sse"], 0)
        self.assertEqual(store.count(), 1)

        sess2, restored2 = store.get_or_restore(
            sid,
            token_fp="master:aaa",
            scope="full",
            transport="streamable_http",
        )
        self.assertIs(sess2, sess1)
        self.assertFalse(restored2)
        self.assertEqual(store.count(), 1)

    def test_get_or_restore_rejects_cross_token_hijack(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=4, ttl_sec=60.0)
        s1 = store.create(token_fp="ephemeral:tokA", scope="full", transport="streamable_http")

        other, restored = store.get_or_restore(
            s1["session_id"],
            token_fp="ephemeral:tokB",
            scope="full",
            transport="streamable_http",
        )
        self.assertIsNone(other)
        self.assertFalse(restored)

        # Original session remains intact and bound to tokA
        verified = store.get_verified(s1["session_id"], token_fp="ephemeral:tokA")
        self.assertIs(verified, s1)

    def test_get_or_restore_rejects_malformed_session_ids(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=4, ttl_sec=60.0)
        bad_ids = [
            "",
            "has space",
            "has/slash",
            "has\r\ninjection",
            "has\nnewline",
            "a" * 129,
            "bad@char",
            "bad:colon",
        ]
        for bad in bad_ids:
            sess, restored = store.get_or_restore(
                bad,
                token_fp="master:aaa",
                scope="full",
                transport="streamable_http",
            )
            self.assertIsNone(sess, f"expected rejection for {bad!r}")
            self.assertFalse(restored)
        self.assertEqual(store.count(), 0)

        # Boundary: exactly 128 valid characters is accepted
        max_valid = "A" * 128
        sess, restored = store.get_or_restore(
            max_valid,
            token_fp="master:aaa",
            scope="full",
            transport="streamable_http",
        )
        self.assertIsNotNone(sess)
        self.assertTrue(restored)
        self.assertEqual(store.count(), 1)

    def test_lru_eviction_prefers_same_token_fp_then_global_oldest(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=3, ttl_sec=3600.0)
        a1 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")
        b1 = store.create(token_fp="tok:B", scope="full", transport="streamable_http")
        a2 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")

        # Creating a new session for tok:A should evict tok:A's oldest (a1), not b1
        a3 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")
        self.assertEqual(store.count(), 3)
        self.assertIsNone(store.get_verified(a1["session_id"], token_fp="tok:A"))
        # Order after creation of a3: [b1, a2, a3].
        # Touching b1 moves it to the end -> [a2, a3, b1], making a2 globally oldest.
        store.touch(b1["session_id"])
        # Evicted session's sse_queue receives sentinel None
        self.assertIsNone(a1["sse_queue"].get_nowait())

        # Creating for tok:C (no existing tok:C sessions) should evict globally oldest (a2)
        c1 = store.create(token_fp="tok:C", scope="full", transport="streamable_http")
        self.assertEqual(store.count(), 3)
        self.assertIsNone(store.get_verified(a2["session_id"], token_fp="tok:A"))
        self.assertIsNotNone(store.get_verified(a3["session_id"], token_fp="tok:A"))
        self.assertIsNotNone(store.get_verified(b1["session_id"], token_fp="tok:B"))
        self.assertIsNotNone(store.get_verified(c1["session_id"], token_fp="tok:C"))

    def test_active_sse_protected_from_lru_and_ttl_and_overflows_when_all_active(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=2, ttl_sec=0.05)
        s1 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")
        s2 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")

        # Mark s1 as having an active SSE stream
        store.acquire_sse(s1["session_id"])

        # Let idle TTL elapse; s1 must survive while idle s2 expires
        time.sleep(0.08)
        self.assertEqual(store.count(), 1)
        self.assertIsNotNone(store.get_verified(s1["session_id"], token_fp="tok:A"))
        self.assertIsNone(store.get_verified(s2["session_id"], token_fp="tok:A"))

        # Fill second slot and mark it active SSE too
        s3 = store.create(token_fp="tok:B", scope="full", transport="streamable_http")
        store.acquire_sse(s3["session_id"])

        # All slots have active SSE -> both create() and get_or_restore() must raise OverflowError
        with self.assertRaises(OverflowError):
            store.create(token_fp="tok:A", scope="full", transport="streamable_http")
        with self.assertRaises(OverflowError):
            store.get_or_restore("new-sid-overflow", token_fp="tok:A", scope="full", transport="streamable_http")

        # Releasing s1 (including extra release clamped to 0) makes it evictable again
        store.release_sse(s1["session_id"])
        store.release_sse(s1["session_id"])
        self.assertEqual(s1["active_sse"], 0)

        s4, restored = store.get_or_restore("restored-after-release", token_fp="tok:C", scope="full", transport="streamable_http")
        self.assertIsNotNone(s4)
        self.assertTrue(restored)
        self.assertIsNone(store.get_verified(s1["session_id"], token_fp="tok:A"))
        self.assertIsNotNone(store.get_verified(s3["session_id"], token_fp="tok:B"))

    def test_token_mismatched_get_or_restore_does_not_refresh_lru_or_timestamp(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=2, ttl_sec=3600.0)
        s1 = store.create(token_fp="tok:A", scope="full", transport="streamable_http")
        s2 = store.create(token_fp="tok:B", scope="full", transport="streamable_http")
        orig_ts = s1["updated_ts"]
        self.assertEqual(list(store._sessions.keys()), [s1["session_id"], s2["session_id"]])

        time.sleep(0.02)
        other, restored = store.get_or_restore(
            s1["session_id"],
            token_fp="tok:B",
            scope="full",
            transport="streamable_http",
        )
        self.assertIsNone(other)
        self.assertFalse(restored)
        self.assertEqual(s1["updated_ts"], orig_ts)
        self.assertEqual(list(store._sessions.keys()), [s1["session_id"], s2["session_id"]])

        # Confirm s1 is still LRU oldest and gets evicted when a third token creates a session
        s3 = store.create(token_fp="tok:C", scope="full", transport="streamable_http")
        self.assertIsNone(store.get_verified(s1["session_id"], token_fp="tok:A"))
        self.assertIsNotNone(store.get_verified(s2["session_id"], token_fp="tok:B"))
        self.assertIsNotNone(store.get_verified(s3["session_id"], token_fp="tok:C"))

    def test_sse_identity_guard_prevents_aba_race(self) -> None:
        store = mcp_http.McpSessionStore(max_sessions=4, ttl_sec=3600.0)
        sid = "aba-unit-sid-01"
        sess1, restored1 = store.get_or_restore(sid, token_fp="tok:A", scope="full", transport="streamable_http")
        assert sess1 is not None and restored1
        self.assertTrue(store.acquire_sse(sid, sess=sess1))
        self.assertEqual(sess1["active_sse"], 1)

        # Delete sess1 and recreate sess2 with the exact same sid
        self.assertTrue(store.delete(sid, token_fp="tok:A"))
        sess2, restored2 = store.get_or_restore(sid, token_fp="tok:A", scope="full", transport="streamable_http")
        assert sess2 is not None and restored2
        self.assertIsNot(sess2, sess1)
        self.assertTrue(store.acquire_sse(sid, sess=sess2))
        self.assertEqual(sess2["active_sse"], 1)
        orig_ts2 = sess2["updated_ts"]

        # Stale operations referencing sess1 must be ignored without mutating sess2
        time.sleep(0.02)
        self.assertFalse(store.acquire_sse(sid, sess=sess1))
        self.assertFalse(store.touch(sid, sess=sess1))
        self.assertFalse(store.release_sse(sid, sess=sess1))
        self.assertEqual(sess2["active_sse"], 1)
        self.assertEqual(sess2["updated_ts"], orig_ts2)

        # Operations referencing sess2 succeed normally
        self.assertTrue(store.touch(sid, sess=sess2))
        self.assertGreater(sess2["updated_ts"], orig_ts2)
        self.assertTrue(store.release_sse(sid, sess=sess2))
        self.assertEqual(sess2["active_sse"], 0)


class HardenedMcpHttpIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self._tmp.name)
        self._base_patch = mock.patch.object(ga, "BASE_DIR", self.tmp_dir)
        self._ts_patch = mock.patch.object(mcp_http, "detect_tailscale_dns_name", return_value="")
        self._base_patch.start()
        self._ts_patch.start()

        self.cfg, _ = mcp_http.ensure_mcp_http_config(
            host="127.0.0.1",
            port=0,
            read_only=False,
            allow_query_token=False,
            idle_timeout_minutes=0,
        )
        self.path_secret = self.cfg["path_secret"]
        self.master_key = self.cfg["master_key"]
        self.tok_a = mcp_http.issue_ephemeral_token(self.cfg, ttl_seconds=600, scope="full")["token"]
        self.tok_b = mcp_http.issue_ephemeral_token(self.cfg, ttl_seconds=600, scope="full")["token"]
        self.tok_ro = mcp_http.issue_ephemeral_token(self.cfg, ttl_seconds=600, scope="readonly")["token"]

        self.srv = mcp_http.HardenedMcpHttpServer(("127.0.0.1", 0), mcp_http.HardenedMcpRequestHandler)
        self.port = int(self.srv.server_port)
        self._thread = threading.Thread(target=self.srv.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        self._thread.start()

    def tearDown(self) -> None:
        self.srv.shutting_down.set()
        self.srv.sessions.close_all()
        self.srv.shutdown()
        self.srv.server_close()
        self._thread.join(timeout=3.0)
        self._ts_patch.stop()
        self._base_patch.stop()
        self._tmp.cleanup()

    def _request(
        self,
        method: str,
        subpath: str,
        *,
        token: str | None = None,
        headers: dict[str, str] | None = None,
        body: dict | list | None = None,
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            req_headers = {"Host": f"127.0.0.1:{self.port}"}
            if token is not None:
                req_headers["Authorization"] = f"Bearer {token}"
            if headers:
                req_headers.update(headers)
            raw_body: bytes | None = None
            if body is not None:
                raw_body = json.dumps(body).encode("utf-8")
                req_headers["Content-Type"] = "application/json"
            conn.request(method, f"/{self.path_secret}/{subpath}", body=raw_body, headers=req_headers)
            resp = conn.getresponse()
            data = resp.read()
            resp_headers = {k.lower(): v for k, v in resp.getheaders()}
            return resp.status, resp_headers, data
        finally:
            conn.close()

    def _read_audit_events(self) -> list[dict]:
        ap = mcp_http._audit_file()
        if not ap.is_file():
            return []
        return [json.loads(line) for line in ap.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_post_mcp_restores_stale_session_and_reuses_without_duplicates(self) -> None:
        stale_sid = "post-restart-bb-session-01"

        # 1) tools/list with unknown/post-restart Mcp-Session-Id restores exact sid
        status, hdrs, raw = self._request(
            "POST",
            "mcp",
            token=self.master_key,
            headers={"Mcp-Session-Id": stale_sid},
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("mcp-session-id"), stale_sid)
        doc = json.loads(raw.decode("utf-8"))
        self.assertIn("tools", doc.get("result", {}))
        self.assertEqual(self.srv.sessions.count(), 1)

        # 2) Subsequent tools/call with same sid reuses existing session (no duplicate, no second session_restored)
        with mock.patch.dict(ms._TOOL_HANDLERS, {"agx_auth_status": lambda _args: {"ok": True, "source": "test"}}):
            status2, hdrs2, raw2 = self._request(
                "POST",
                "mcp",
                token=self.master_key,
                headers={"Mcp-Session-Id": stale_sid},
                body={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "agx_auth_status", "arguments": {}},
                },
            )
        self.assertEqual(status2, 200)
        self.assertEqual(hdrs2.get("mcp-session-id"), stale_sid)
        doc2 = json.loads(raw2.decode("utf-8"))
        self.assertFalse(doc2.get("result", {}).get("isError", False))
        self.assertEqual(self.srv.sessions.count(), 1)

        events = self._read_audit_events()
        restored_events = [e for e in events if e["event"] == "session_restored"]
        self.assertEqual(len(restored_events), 1)
        rpc_events = [e for e in events if e["event"] == "rpc_call"]
        self.assertEqual(len(rpc_events), 2)

    def test_get_mcp_sse_restores_stale_session(self) -> None:
        stale_sid = "sse-post-restart-session-02"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            conn.request(
                "GET",
                f"/{self.path_secret}/mcp",
                headers={
                    "Host": f"127.0.0.1:{self.port}",
                    "Authorization": f"Bearer {self.master_key}",
                    "Mcp-Session-Id": stale_sid,
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/event-stream", (resp.getheader("Content-Type") or "").lower())
            self.assertEqual(resp.getheader("Mcp-Session-Id"), stale_sid)
            first_line = resp.readline()
            self.assertEqual(first_line, b": connected\n")
            self.assertEqual(self.srv.sessions.count(), 1)
        finally:
            conn.close()

        events = self._read_audit_events()
        self.assertEqual(sum(1 for e in events if e["event"] == "session_restored"), 1)
        self.assertEqual(sum(1 for e in events if e["event"] == "sse_mcp_open"), 1)

    def test_cross_token_isolation_defense_layer_7(self) -> None:
        # Token A initializes session S1
        status, hdrs, _ = self._request(
            "POST",
            "mcp",
            token=self.tok_a,
            body={"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        )
        self.assertEqual(status, 200)
        s1 = hdrs["mcp-session-id"]
        self.assertTrue(s1)

        # Token B tries POST /mcp with S1 -> 404
        st_post, _, _ = self._request(
            "POST",
            "mcp",
            token=self.tok_b,
            headers={"Mcp-Session-Id": s1},
            body={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        self.assertEqual(st_post, 404)

        # Token B tries GET /mcp with S1 -> 400
        st_get, _, _ = self._request(
            "GET",
            "mcp",
            token=self.tok_b,
            headers={"Mcp-Session-Id": s1},
        )
        self.assertEqual(st_get, 400)

        # Token B tries DELETE /mcp with S1 -> 404
        st_del, _, _ = self._request(
            "DELETE",
            "mcp",
            token=self.tok_b,
            headers={"Mcp-Session-Id": s1},
        )
        self.assertEqual(st_del, 404)

        # Token A's S1 remains valid and untouched
        st_ok, hdrs_ok, _ = self._request(
            "POST",
            "mcp",
            token=self.tok_a,
            headers={"Mcp-Session-Id": s1},
            body={"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}},
        )
        self.assertEqual(st_ok, 200)
        self.assertEqual(hdrs_ok.get("mcp-session-id"), s1)
        self.assertEqual(sum(1 for e in self._read_audit_events() if e["event"] == "session_restored"), 0)

    def test_malformed_session_id_rejected(self) -> None:
        bad_ids = [
            "bad id with space",
            "bad/slash",
            "x" * 129,
            "bad@symbol",
            "bad;semi",
        ]
        for bad in bad_ids:
            st_post, _, _ = self._request(
                "POST",
                "mcp",
                token=self.master_key,
                headers={"Mcp-Session-Id": bad},
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            self.assertEqual(st_post, 404, f"POST /mcp should reject {bad!r} with 404")

            st_get, _, _ = self._request(
                "GET",
                "mcp",
                token=self.master_key,
                headers={"Mcp-Session-Id": bad},
            )
            self.assertEqual(st_get, 400, f"GET /mcp should reject {bad!r} with 400")

        # Empty Mcp-Session-Id on GET /mcp -> 400
        st_empty_get, _, _ = self._request("GET", "mcp", token=self.master_key)
        self.assertEqual(st_empty_get, 400)
        self.assertEqual(self.srv.sessions.count(), 0)

    def test_readonly_subtoken_restoring_stale_session_stays_readonly(self) -> None:
        stale_sid = "ro-restored-session-01"

        # tools/list restores session with readonly scope and exposes only READONLY_TOOL_NAMES
        st1, hdrs1, raw1 = self._request(
            "POST",
            "mcp",
            token=self.tok_ro,
            headers={"Mcp-Session-Id": stale_sid},
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        self.assertEqual(st1, 200)
        self.assertEqual(hdrs1.get("mcp-session-id"), stale_sid)
        tools = json.loads(raw1.decode("utf-8"))["result"]["tools"]
        tool_names = {t["name"] for t in tools}
        self.assertTrue(tool_names.issubset(ms.READONLY_TOOL_NAMES))
        self.assertNotIn("agx_task_start", tool_names)

        # Calling a write tool on the restored session is blocked by readonly policy
        st2, _, raw2 = self._request(
            "POST",
            "mcp",
            token=self.tok_ro,
            headers={"Mcp-Session-Id": stale_sid},
            body={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "agx_task_start", "arguments": {"prompt": "test"}},
            },
        )
        self.assertEqual(st2, 200)
        res2 = json.loads(raw2.decode("utf-8"))["result"]
        self.assertTrue(res2.get("isError"))
        self.assertIn("readonly", res2["content"][0]["text"].lower())

        # Only one session_restored audit entry
        self.assertEqual(sum(1 for e in self._read_audit_events() if e["event"] == "session_restored"), 1)

    def test_delete_mcp_and_legacy_messages_stay_strict(self) -> None:
        st_del, _, _ = self._request(
            "DELETE",
            "mcp",
            token=self.master_key,
            headers={"Mcp-Session-Id": "never-existed-sid"},
        )
        self.assertEqual(st_del, 404)
        self.assertEqual(self.srv.sessions.count(), 0)

        st_msg, _, _ = self._request(
            "POST",
            "messages?session_id=never-existed-legacy",
            token=self.master_key,
            body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
        )
        self.assertEqual(st_msg, 403)
        self.assertEqual(self.srv.sessions.count(), 0)

    def test_http_lru_eviction_and_active_sse_429_backpressure(self) -> None:
        self.srv.sessions.max_sessions = 2

        # Creating 3 idle sessions via initialize evicts LRU instead of returning 429
        created_sids: list[str] = []
        for idx in range(3):
            st, hdrs, _ = self._request(
                "POST",
                "mcp",
                token=self.master_key,
                body={"jsonrpc": "2.0", "id": idx + 1, "method": "initialize", "params": {}},
            )
            self.assertEqual(st, 200)
            created_sids.append(hdrs["mcp-session-id"])
        self.assertEqual(self.srv.sessions.count(), 2)
        self.assertIsNone(self.srv.sessions.get_verified(created_sids[0], token_fp=self._master_fp()))

        # Open 2 live SSE streams occupying both slots (short keepalive so closing socket releases active_sse quickly)
        sse_conns: list[http.client.HTTPConnection] = []
        with mock.patch.object(mcp_http, "SSE_KEEPALIVE_SECONDS", 0.05):
            try:
                for sid in created_sids[1:]:
                    conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
                    conn.request(
                        "GET",
                        f"/{self.path_secret}/mcp",
                        headers={
                            "Host": f"127.0.0.1:{self.port}",
                            "Authorization": f"Bearer {self.master_key}",
                            "Mcp-Session-Id": sid,
                        },
                    )
                    resp = conn.getresponse()
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.readline(), b": connected\n")
                    sse_conns.append(conn)

                # With all slots actively streaming SSE:
                # 1) initialize -> 429
                st_init, _, _ = self._request(
                    "POST",
                    "mcp",
                    token=self.master_key,
                    body={"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}},
                )
                self.assertEqual(st_init, 429)

                # 2) POST /mcp with new unknown sid -> 429
                st_post_restore, _, _ = self._request(
                    "POST",
                    "mcp",
                    token=self.master_key,
                    headers={"Mcp-Session-Id": "overflow-restore-post"},
                    body={"jsonrpc": "2.0", "id": 11, "method": "tools/list", "params": {}},
                )
                self.assertEqual(st_post_restore, 429)

                # 3) GET /mcp with new unknown sid -> 429
                st_get_restore, _, _ = self._request(
                    "GET",
                    "mcp",
                    token=self.master_key,
                    headers={"Mcp-Session-Id": "overflow-restore-get"},
                )
                self.assertEqual(st_get_restore, 429)

                # Close only the first client SSE socket (without deleting the session);
                # server keepalive detects BrokenPipe/ConnectionReset and decrements active_sse -> 0.
                sse_conns[0].close()
                deadline = time.monotonic() + 3.0
                sess_first = self.srv.sessions.get_verified(created_sids[1], token_fp=self._master_fp())
                self.assertIsNotNone(sess_first)
                assert sess_first is not None
                while time.monotonic() < deadline and sess_first["active_sse"] > 0:
                    time.sleep(0.02)
                self.assertEqual(sess_first["active_sse"], 0)
                self.assertEqual(self.srv.sessions.count(), 2)

                # Now created_sids[1] is idle (active_sse == 0) so LRU eviction reclaims its slot
                st_recovered, hdrs_rec, _ = self._request(
                    "POST",
                    "mcp",
                    token=self.master_key,
                    headers={"Mcp-Session-Id": "recovered-after-sse-close"},
                    body={"jsonrpc": "2.0", "id": 12, "method": "tools/list", "params": {}},
                )
                self.assertEqual(st_recovered, 200)
                self.assertEqual(hdrs_rec.get("mcp-session-id"), "recovered-after-sse-close")
                self.assertIsNone(self.srv.sessions.get_verified(created_sids[1], token_fp=self._master_fp()))
                self.assertIsNotNone(self.srv.sessions.get_verified(created_sids[2], token_fp=self._master_fp()))
            finally:
                for conn in sse_conns:
                    conn.close()

    def test_existing_active_sse_session_serves_post_when_all_slots_active(self) -> None:
        self.srv.sessions.max_sessions = 2
        sids = ["active-full-slot-1", "active-full-slot-2"]
        sse_conns: list[http.client.HTTPConnection] = []
        try:
            for sid in sids:
                conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
                conn.request(
                    "GET",
                    f"/{self.path_secret}/mcp",
                    headers={
                        "Host": f"127.0.0.1:{self.port}",
                        "Authorization": f"Bearer {self.master_key}",
                        "Mcp-Session-Id": sid,
                    },
                )
                resp = conn.getresponse()
                self.assertEqual(resp.status, 200)
                self.assertEqual(resp.readline(), b": connected\n")
                sse_conns.append(conn)

            # New session is rejected with 429 because all slots have active SSE
            st_new, _, _ = self._request(
                "POST",
                "mcp",
                token=self.master_key,
                headers={"Mcp-Session-Id": "active-full-slot-3"},
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            self.assertEqual(st_new, 429)

            # Existing active SSE session still serves POST /mcp with 200
            st_existing, hdrs_existing, raw_existing = self._request(
                "POST",
                "mcp",
                token=self.master_key,
                headers={"Mcp-Session-Id": sids[0]},
                body={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
            )
            self.assertEqual(st_existing, 200)
            self.assertEqual(hdrs_existing.get("mcp-session-id"), sids[0])
            self.assertIn("tools", json.loads(raw_existing.decode("utf-8")).get("result", {}))
        finally:
            for conn in sse_conns:
                conn.close()

    def test_get_mcp_readonly_subtoken_restore_stays_readonly(self) -> None:
        stale_sid = "ro-sse-restored-session-01"
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        try:
            conn.request(
                "GET",
                f"/{self.path_secret}/mcp",
                headers={
                    "Host": f"127.0.0.1:{self.port}",
                    "Authorization": f"Bearer {self.tok_ro}",
                    "Mcp-Session-Id": stale_sid,
                },
            )
            resp = conn.getresponse()
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.getheader("Mcp-Session-Id"), stale_sid)
            self.assertEqual(resp.readline(), b": connected\n")

            # POST /mcp tools/list on the GET-restored session exposes only readonly tools
            st_list, _, raw_list = self._request(
                "POST",
                "mcp",
                token=self.tok_ro,
                headers={"Mcp-Session-Id": stale_sid},
                body={"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            )
            self.assertEqual(st_list, 200)
            tool_names = {t["name"] for t in json.loads(raw_list.decode("utf-8"))["result"]["tools"]}
            self.assertTrue(tool_names.issubset(ms.READONLY_TOOL_NAMES))
            self.assertNotIn("agx_task_start", tool_names)

            # Attempting a write tool stays denied/readonly
            st_call, _, raw_call = self._request(
                "POST",
                "mcp",
                token=self.tok_ro,
                headers={"Mcp-Session-Id": stale_sid},
                body={
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "agx_task_start", "arguments": {"prompt": "test"}},
                },
            )
            self.assertEqual(st_call, 200)
            res = json.loads(raw_call.decode("utf-8"))["result"]
            self.assertTrue(res.get("isError"))
            self.assertIn("readonly", res["content"][0]["text"].lower())
        finally:
            conn.close()

        self.assertEqual(sum(1 for e in self._read_audit_events() if e["event"] == "session_restored"), 1)

    def test_max_sse_streams_429_does_not_leak_active_sse(self) -> None:
        conn1 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        with mock.patch.object(mcp_http, "MAX_SSE_STREAMS", 1):
            try:
                conn1.request(
                    "GET",
                    f"/{self.path_secret}/mcp",
                    headers={
                        "Host": f"127.0.0.1:{self.port}",
                        "Authorization": f"Bearer {self.master_key}",
                        "Mcp-Session-Id": "sse-limit-slot-1",
                    },
                )
                resp1 = conn1.getresponse()
                self.assertEqual(resp1.status, 200)
                self.assertEqual(resp1.readline(), b": connected\n")

                # Second SSE stream hits MAX_SSE_STREAMS -> 429 and leaves active_sse == 0
                st2, _, _ = self._request(
                    "GET",
                    "mcp",
                    token=self.master_key,
                    headers={"Mcp-Session-Id": "sse-limit-slot-2"},
                )
                self.assertEqual(st2, 429)
                sess2 = self.srv.sessions.get_verified("sse-limit-slot-2", token_fp=self._master_fp())
                self.assertIsNotNone(sess2)
                assert sess2 is not None
                self.assertEqual(sess2["active_sse"], 0)
                self.assertEqual(self.srv.active_sse_streams, 1)
            finally:
                conn1.close()

    def test_http_sse_aba_race_delete_and_reconnect_same_sid(self) -> None:
        sid = "aba-http-sid-01"
        conn1 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        conn2 = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5.0)
        old_release_entered = threading.Event()
        allow_old_release = threading.Event()
        old_release_done = threading.Event()
        old_release_results: list[bool] = []
        orig_release = self.srv.sessions.release_sse

        try:
            # 1) Open first SSE stream with S1 -> sess1 active_sse == 1
            conn1.request(
                "GET",
                f"/{self.path_secret}/mcp",
                headers={
                    "Host": f"127.0.0.1:{self.port}",
                    "Authorization": f"Bearer {self.master_key}",
                    "Mcp-Session-Id": sid,
                },
            )
            resp1 = conn1.getresponse()
            self.assertEqual(resp1.status, 200)
            self.assertEqual(resp1.readline(), b": connected\n")

            sess1 = self.srv.sessions.get_verified(sid, token_fp=self._master_fp())
            self.assertIsNotNone(sess1)
            assert sess1 is not None
            self.assertEqual(sess1["active_sse"], 1)

            def _gated_release(rel_sid: str, *, sess: dict | None = None) -> bool:
                if sess is sess1:
                    old_release_entered.set()
                    allow_old_release.wait(timeout=5.0)
                    res = orig_release(rel_sid, sess=sess)
                    old_release_results.append(res)
                    old_release_done.set()
                    return res
                return orig_release(rel_sid, sess=sess)

            with mock.patch.object(self.srv.sessions, "release_sse", side_effect=_gated_release):
                # 2) DELETE /mcp removes sess1 and wakes Thread 1, which pauses before release_sse
                st_del, _, _ = self._request(
                    "DELETE",
                    "mcp",
                    token=self.master_key,
                    headers={"Mcp-Session-Id": sid},
                )
                self.assertEqual(st_del, 200)
                self.assertTrue(old_release_entered.wait(timeout=3.0), "old SSE stream did not reach release_sse")

                # 3) Reconnect GET /mcp with the same S1 -> restores sess2 with active_sse == 1
                conn2.request(
                    "GET",
                    f"/{self.path_secret}/mcp",
                    headers={
                        "Host": f"127.0.0.1:{self.port}",
                        "Authorization": f"Bearer {self.master_key}",
                        "Mcp-Session-Id": sid,
                    },
                )
                resp2 = conn2.getresponse()
                self.assertEqual(resp2.status, 200)
                self.assertEqual(resp2.readline(), b": connected\n")

                sess2 = self.srv.sessions.get_verified(sid, token_fp=self._master_fp())
                self.assertIsNotNone(sess2)
                assert sess2 is not None
                self.assertIsNot(sess2, sess1)
                self.assertEqual(sess2["active_sse"], 1)

                # 4) Let old stream's finally: execute release_sse(S1, sess=sess1)
                allow_old_release.set()
                self.assertTrue(old_release_done.wait(timeout=3.0), "old release_sse did not finish")

                # 5) sess2's active_sse MUST still be 1 (not decremented by Thread 1)
                self.assertEqual(old_release_results, [False])
                self.assertEqual(sess2["active_sse"], 1)
        finally:
            allow_old_release.set()
            conn1.close()
            conn2.close()

    def _master_fp(self) -> str:
        ok, _reason, _scope, fp = mcp_http.verify_access_token(self.master_key, self.cfg, "127.0.0.1")
        self.assertTrue(ok)
        return fp


if __name__ == "__main__":
    unittest.main()
