"""Unit tests for velodrome_journal module."""

import json
import tempfile
import unittest
from pathlib import Path

from velodrome_track_rank.velodrome_journal import (
    GENESIS_PREV_HASH,
    VelodromeJournalService,
)
from velodrome_track_rank.velodrome_wal_db import VelodromeWalDb


class TestVelodromeJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory(prefix="velo_journal_")
        self.db = VelodromeWalDb(Path(self.tmpdir.name) / "journal.sqlite3")
        self.journal = VelodromeJournalService(self.db)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_append_links_sha256_chain_from_genesis(self) -> None:
        e1 = self.journal.append_decision("req-1", "cfg-1", {"kept": ["S1"]})
        e2 = self.journal.append_decision("req-2", "cfg-1", {"kept": ["S2"]})
        self.assertEqual(e1.prev_hash, GENESIS_PREV_HASH)
        self.assertEqual(e2.prev_hash, e1.entry_hash)
        report = self.journal.verify_chain("cfg-1")
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 2)
        self.assertEqual(report.head_hash, e2.entry_hash)

    def test_tampering_payload_breaks_chain_verification(self) -> None:
        self.journal.append_decision("req-1", "cfg-1", {"kept": ["S1"]})
        self.journal.append_decision("req-2", "cfg-1", {"kept": ["S2"]})
        with self.db.immediate_tx() as conn:
            conn.execute(
                "UPDATE velodrome_journal_entries SET payload_json = '{\"kept\":[\"TAMPERED\"]}' WHERE seq = 1"
            )
        report = self.journal.verify_chain("cfg-1")
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, 1)
        self.assertIn("ENTRY_DIGEST_MISMATCH", report.failure_reason)

    def test_tampering_prev_hash_link_detected_at_second_entry(self) -> None:
        self.journal.append_decision("req-1", "cfg-1", {"kept": ["S1"]})
        self.journal.append_decision("req-2", "cfg-1", {"kept": ["S2"]})
        with self.db.immediate_tx() as conn:
            conn.execute(
                "UPDATE velodrome_journal_entries SET prev_hash = ? WHERE seq = 2",
                ("f" * 64,),
            )
        report = self.journal.verify_chain("cfg-1")
        self.assertFalse(report.valid)
        self.assertEqual(report.broken_seq, 2)
        self.assertIn("PREV_HASH_MISMATCH", report.failure_reason)

    def test_atomic_json_export_writes_valid_snapshot(self) -> None:
        self.journal.append_decision("req-1", "cfg-1", {"kept": ["S1", "S2"]})
        out_path = Path(self.tmpdir.name) / "exports/journal_snapshot.json"
        meta = self.journal.export_atomic_json(out_path, expected_config_hash="cfg-1")
        self.assertTrue(out_path.is_file())
        self.assertTrue(meta["chain_valid"])
        loaded = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(loaded["total_entries"], 1)
        self.assertEqual(loaded["entries"][0]["entry_id"], "req-1")

    def test_verification_cache_hits_and_invalidates_on_config_hash_change(self) -> None:
        self.journal.append_decision("req-1", "cfg-a", {"kept": ["S1"]})
        r1 = self.journal.verify_chain("cfg-a")
        self.assertFalse(r1.cache_hit)
        r2 = self.journal.verify_chain("cfg-a")
        self.assertTrue(r2.cache_hit)
        self.journal.invalidate_cache("cfg-b")
        r3 = self.journal.verify_chain("cfg-b")
        self.assertFalse(r3.cache_hit)
        self.assertEqual(r3.active_config_hash, "cfg-b")

    def test_empty_journal_verifies_valid_with_genesis_head(self) -> None:
        report = self.journal.verify_chain("cfg-empty")
        self.assertTrue(report.valid)
        self.assertEqual(report.total_entries, 0)
        self.assertEqual(report.head_hash, GENESIS_PREV_HASH)


if __name__ == "__main__":
    unittest.main()
