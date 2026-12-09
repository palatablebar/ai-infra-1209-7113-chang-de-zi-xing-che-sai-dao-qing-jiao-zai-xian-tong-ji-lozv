"""End-to-end integration tests covering orchestrator, HTTP JSON API, and CLI workflows."""

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from velodrome_track_rank.cli import main as cli_main
from velodrome_track_rank.rank_orchestrator import VelodromeRankOrchestrator
from velodrome_track_rank.server import create_server


class TestEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_e2e_")
        self.db_path = Path(self.tmpdir.name) / "e2e.sqlite3"
        self.orch = VelodromeRankOrchestrator(db_path=self.db_path)
        self.server = create_server(host="127.0.0.1", port=0, orchestrator=self.orch)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2)
        self.tmpdir.cleanup()

    def _request(self, method: str, path: str, payload: dict | None = None, raw_bytes: bytes | None = None) -> tuple[int, dict]:
        url = f"http://127.0.0.1:{self.port}{path}"
        data = raw_bytes
        headers = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    def test_healthz_and_routes_manifest(self) -> None:
        code, health = self._request("GET", "/healthz")
        self.assertEqual(code, 200)
        self.assertTrue(health["ok"])
        code_r, routes = self._request("GET", "/routes")
        self.assertEqual(code_r, 200)
        paths = {item["path"] for item in routes["routes"]}
        self.assertIn("/api/track/rank", paths)
        self.assertIn("/api/policy/publish", paths)

    def test_full_http_rank_diversify_maint_policy_and_journal_flow(self) -> None:
        root = Path(__file__).resolve().parents[1]
        dirty_doc = json.loads((root / "sample_data/rider_candidates_dirty.json").read_text(encoding="utf-8"))
        maint_doc = json.loads((root / "sample_data/maint_windows_dirty.json").read_text(encoding="utf-8"))
        valid_windows = [w for w in maint_doc["maint_windows"] if int(w["start_min"]) < int(w["end_min"])]

        code, rank_resp = self._request(
            "POST",
            "/api/track/rank",
            {
                "rider": dirty_doc["rider_requests"][0],
                "candidates": dirty_doc["slot_candidates"],
                "maint_windows": valid_windows,
            },
        )
        self.assertEqual(code, 200)
        self.assertTrue(rank_resp["ok"])
        self.assertTrue(rank_resp["diversity_mix"]["quota_sum_conserved"])
        kept_ids = {s["slot_id"] for s in rank_resp["maint_rerank"]["kept_slots"]}
        # SLOT-1400-SP overlaps MW-VARNISH-1400 [840, 900) on sprinter_lane and must be excluded
        self.assertNotIn("SLOT-1400-SP", kept_ids)

        # Policy publish & rollback roundtrip
        code_s, state = self._request("GET", "/api/policy/state")
        self.assertEqual(code_s, 200)
        cur_policy = dict(state["active_policy"]["policy"])
        cur_policy["temperature"] = 1.75
        code_p, pub = self._request(
            "POST",
            "/api/policy/publish",
            {"expected_version": 1, "policy": cur_policy, "author": "e2e", "reason": "bump_temp"},
        )
        self.assertEqual(code_p, 200)
        self.assertEqual(pub["transition"]["active_version"], 2)

        # Stale version rejected with HTTP 409
        code_stale, stale_err = self._request(
            "POST",
            "/api/policy/publish",
            {"expected_version": 1, "policy": cur_policy},
        )
        self.assertEqual(code_stale, 409)
        self.assertEqual(stale_err["error_code"], "STALE_POLICY_VERSION")

        # Rollback back to version 1
        code_rb, rb = self._request(
            "POST",
            "/api/policy/rollback",
            {"target_version": 1, "expected_version": 2, "author": "e2e", "reason": "revert"},
        )
        self.assertEqual(code_rb, 200)
        self.assertEqual(rb["transition"]["active_version"], 3)

        # Journal chain remains valid
        code_j, journal = self._request("GET", "/api/journal/chain")
        self.assertEqual(code_j, 200)
        self.assertTrue(journal["journal_chain"]["valid"])
        self.assertEqual(journal["journal_chain"]["total_entries"], 1)

    def test_malformed_and_invalid_http_requests_return_400_json(self) -> None:
        code_bad_json, err1 = self._request("POST", "/api/track/rank", raw_bytes=b"{not-json")
        self.assertEqual(code_bad_json, 400)
        self.assertEqual(err1["error_code"], "MALFORMED_JSON")

        code_bad_bike, err2 = self._request(
            "POST",
            "/api/track/rank",
            {
                "rider": {
                    "rider_id": "BAD",
                    "bike_type": "road_freewheel",
                    "max_bank_deg": 40,
                    "target_pace_group": "sprint",
                    "preferred_window": "08:00-10:00",
                },
                "candidates": [],
            },
        )
        self.assertEqual(code_bad_bike, 400)
        self.assertFalse(err2["ok"])

    def test_standalone_diversify_maint_filter_and_eval_endpoints(self) -> None:
        code_d, div_resp = self._request(
            "POST",
            "/api/track/diversify",
            {
                "top_k": 4,
                "ranked_slots": [
                    {"slot_id": "A", "pace_group": "sprint", "calibrated_prob": 0.4},
                    {"slot_id": "B", "pace_group": "sprint", "calibrated_prob": 0.3},
                    {"slot_id": "C", "pace_group": "pursuit", "calibrated_prob": 0.2},
                    {"slot_id": "D", "pace_group": "endurance", "calibrated_prob": 0.1},
                ],
            },
        )
        self.assertEqual(code_d, 200)
        self.assertTrue(div_resp["diversity_mix"]["quota_sum_conserved"])

        code_m, maint_resp = self._request(
            "POST",
            "/api/track/maint-filter",
            {
                "items": [
                    {"slot_id": "ADJ", "start_min": 480, "end_min": 540, "zone": "all", "base_score": 0.8},
                    {"slot_id": "HIT", "start_min": 540, "end_min": 600, "zone": "all", "base_score": 0.9},
                ],
                "maint_windows": [
                    {"window_id": "MW", "start_min": 540, "end_min": 600, "zone": "all", "activity": "sanding"}
                ],
            },
        )
        self.assertEqual(code_m, 200)
        self.assertEqual([s["slot_id"] for s in maint_resp["maint_rerank"]["kept_slots"]], ["ADJ"])

        root = Path(__file__).resolve().parents[1]
        eval_doc = json.loads((root / "sample_data/pace_eval_cases.json").read_text(encoding="utf-8"))
        code_e, eval_resp = self._request("POST", "/api/eval/rank", eval_doc)
        self.assertEqual(code_e, 200)
        self.assertEqual(eval_resp["eval_report"]["empty_relevant_count"], 1)
        self.assertEqual(eval_resp["eval_report"]["all_negative_count"], 1)

    def test_cli_demo_and_degraded_modes_exit_zero(self) -> None:
        self.assertEqual(cli_main(["--db", str(self.db_path), "demo"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "degraded"]), 0)
        self.assertEqual(cli_main(["--db", str(self.db_path), "eval"]), 0)


if __name__ == "__main__":
    unittest.main()
