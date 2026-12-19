import csv
import hashlib
import json
import unittest
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from tickmark.data import MANIFEST
from tickmark.t4_data import _verify_minutes, iter_pairs, preflight
from tickmark.t4_fixture import write_fixture
from tickmark.minutes import STEP


class T4DataTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = write_fixture(Path(temporary.name) / "engineering" / "fixtures" / "delivery")
        self.manifest = self.root / MANIFEST
        self.body = json.loads(self.manifest.read_text(encoding="utf8"))

    def save(self):
        self.manifest.write_text(json.dumps(self.body), encoding="utf8")

    def edit_rows(self, role, edit):
        part = next(p for p in self.body["partitions"] if p["role"] == role)
        path = self.root / part["path"]
        with path.open(encoding="utf8", newline="") as src:
            rows = list(csv.DictReader(src))
        edit(rows)
        with path.open("w", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        part["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        self.save()

    def test_calendar_order_full_fit_and_block_invariance(self):
        self.assertTrue(preflight(self.root)["ready"])
        def summary(size):
            return [(a["decision_at"], a["asset"], a["features"], a["y"], b["y"])
                    for a, b in iter_pairs(self.root, block_size=size)]
        large = summary(2048)
        small = summary(13)
        self.assertEqual(small, large)
        self.assertEqual(len(large), 55 * 2)
        self.assertEqual(large, sorted(large))
        self.assertTrue(all(features and buy is not None and sell is not None
                            for _, _, features, buy, sell in large))
        self.assertEqual(write_fixture(self.root), self.root)

    def test_missing_minutes_and_late_daily_preserve_eligible_orders(self):
        self.body["t4"]["minute_parts"].pop()
        def late(rows):
            rows[0]["published_at"] = "2024-01-03T16:00:00+00:00"
        self.edit_rows("prices", late)
        first, second = iter_pairs(self.root), iter_pairs(self.root)
        a, b = next(first)
        self.assertEqual(a["missing_reason"], "prior_daily_missing")
        self.assertIsNotNone(b["y"])
        next(second)
        for row in next(second):
            self.assertEqual(row["asset"], "SYNB")
            self.assertIsNone(row["features"])
            self.assertIsNone(row["y"])

    def test_parquet_dates_in_membership(self):
        part = next(p for p in self.body["partitions"] if p["role"] == "universe")
        before = self.root / part["path"]
        with before.open(encoding="utf8") as source:
            rows = list(csv.DictReader(source))
        for row in rows:
            for key in ("valid_from", "valid_to"):
                row[key] = date.fromisoformat(row[key])
        after = before.with_suffix(".parquet")
        pq.write_table(pa.Table.from_pylist(rows), after)
        part.update(path=after.relative_to(self.root).as_posix(),
                    sha256=hashlib.sha256(after.read_bytes()).hexdigest())
        self.save()
        a, b = next(iter_pairs(self.root))
        self.assertTrue(a["features"])
        self.assertIsNotNone(b["y"])

    def test_revised_membership_prevents_resurrecting_older_interval(self):
        def revise(rows):
            original = rows[0]
            rows.append(dict(original, valid_to="2024-01-03", published_at="2024-01-04T14:00:00+00:00"))
        self.edit_rows("universe", revise)
        it = iter_pairs(self.root)
        assets = [next(it)[0]["asset"] for _ in range(3)]
        self.assertEqual(assets, ["SYNA", "SYNB", "SYNB"])

    def test_calendar_commitment_and_membership_bounds(self):
        self.edit_rows("calendar", lambda rows: rows.pop(4))
        with self.assertRaisesRegex(ValueError, "calendar"):
            next(iter_pairs(self.root))
        self.edit_rows("universe", lambda rows: rows[0].update(valid_to="2025-04-01"))
        with self.assertRaisesRegex(ValueError, "membership"):
            next(iter_pairs(self.root))

    def test_data_evidence_mixed_knowledge_and_changed_minutes(self):
        spec = self.body["t4"]
        evidence = spec["evidence"].pop("minute_first_publication_and_revisions")
        self.save()
        self.assertIn("minute_first", preflight(self.root)["missing"][0])
        spec["evidence"]["minute_first_publication_and_revisions"] = evidence
        item = spec["minute_parts"][0]
        actual = item["last_knowledge_date"]
        item["last_knowledge_date"] = self.body["exclusive_cutoff"]
        self.save()
        self.assertIn("mixed-boundary", preflight(self.root)["missing"][0])
        item.update(last_knowledge_date=actual, sha256="0"*64)
        self.save()
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            next(iter_pairs(self.root))

    def test_cross_boundary_session_metadata_rejected_before_full_file_hash(self):
        part = self.body["t4"]["minute_parts"][0]
        source = self.root / "minutes" / "syncster" / "year=2024" / "2023Q4" / "SYNA.parquet"
        table = pq.ParquetFile(source).read_row_group(0)
        sessions = pa.array(["2025-01-02"] * table.num_rows)
        table = table.set_column(table.schema.get_field_index("session"), "session", sessions)
        pq.write_table(table, source)
        with patch("tickmark.t4_data.hashlib.file_digest", side_effect=AssertionError("read mixed file")):
            with self.assertRaisesRegex(ValueError, "session crosses"):
                _verify_minutes(source, part, STEP)

    def test_target_sidecar_shared_roles_and_scoped_supplement(self):
        # Every row is artificial; the real declaration kind exercises physical-path checks.
        sidecar = self.root / "T4" / MANIFEST
        sidecar.parent.mkdir()
        self.body["kind"] = "real"
        prices = next(p for p in self.body["partitions"] if p["role"] == "prices")
        old = self.root / prices["path"]
        new = sidecar.parent / prices["path"]
        new.parent.mkdir(parents=True)
        old.rename(new)
        prices["path"] = new.relative_to(self.root).as_posix()
        self.manifest.unlink()
        (sidecar.parent / "sources.json").write_text(json.dumps(self.body), encoding="utf8")
        self.assertFalse(preflight(self.root)["ready"])
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertTrue(preflight(self.root)["ready"])
        self.assertTrue(next(iter_pairs(self.root))[0]["features"])
        foreign = self.root / "T1" / new.relative_to(sidecar.parent)
        foreign.parent.mkdir(parents=True)
        new.rename(foreign)
        prices["path"] = foreign.relative_to(self.root).as_posix()
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertIn("physically bounded", preflight(self.root)["missing"][0])

    def test_overlay_pins_authoritative_shared_manifest(self):
        from tickmark.data import _delivery_id
        certificate = self.body.pop("t4")
        self.save()
        shared_bytes = self.manifest.read_bytes()
        sidecar = self.root / "T4" / MANIFEST
        sidecar.parent.mkdir()
        overlay = {"shared_delivery_id": _delivery_id(self.body), "t4": certificate}
        sidecar.write_text(json.dumps(overlay), encoding="utf8")
        self.assertEqual(self.manifest.read_bytes(), shared_bytes)
        self.assertTrue(preflight(self.root)["ready"])
        self.assertTrue(next(iter_pairs(self.root))[0]["features"])
        self.body["version"] += "-changed"
        self.save()
        self.assertIn("different shared delivery", preflight(self.root)["missing"][0])

    def test_registered_delivery_change_precedes_any_payload(self):
        registered = preflight(self.root)["delivery_id"]
        self.assertIsNotNone(next(iter_pairs(self.root, expected_delivery_id=registered))[0]["y"])
        self.body["version"] += "-revision"
        self.save()
        with patch("tickmark.t4_data._tables", side_effect=AssertionError("read unregistered observations")):
            with self.assertRaisesRegex(ValueError, "changed after trial registration"):
                next(iter_pairs(self.root, expected_delivery_id=registered))

    def test_new_provider_scoped_and_attested(self):
        from tickmark import t4_samples
        from tickmark.minutes import read_minutes
        sidecar = self.root / "T4" / MANIFEST
        sidecar.parent.mkdir()
        directory = sidecar.parent / "minutes"
        (self.root / "minutes").rename(directory)
        provider = "engineering-itch"
        (directory / "syncster").rename(directory / provider)
        spec = self.body["t4"]
        spec.update(source=provider, minute_root="T4/minutes")
        self.body["kind"] = "real"  # All test prices and clocks remain synthetic.
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertTrue(preflight(self.root)["ready"])
        with patch("tickmark.t4_samples.prepare_minutes", wraps=t4_samples.prepare_minutes) as prepare:
            buy, sell = next(iter_pairs(self.root))
            self.assertTrue(buy["features"])
            self.assertIsNotNone(sell["y"])
            bars = prepare.call_args_list[0].kwargs["minutes"]
            self.assertEqual({b["source"] for b in bars}, {provider})
            self.assertEqual({b["source_label"] for b in bars}, {"synthetic_first_release"})
        with self.assertRaisesRegex(ValueError, "invalid source"):
            list(read_minutes(directory, source=provider, quarter="2023Q4", asset="SYNA", sessions={},
                              start="2024-01-03T14:30:00Z", end="2024-01-03T15:20:00Z",
                              bar_label="start", clock_evidence="artificial"))
        spec["minute_parts"][0]["sha256"] = "0"*64
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        with patch("tickmark.t4_data._normalized_minutes", side_effect=AssertionError("read without digest")):
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                next(iter_pairs(self.root))

        source_file = directory / provider / "year=2024" / "2023Q4" / "SYNA.parquet"
        table = pq.ParquetFile(source_file).read()
        source_idx = table.schema.get_field_index("source")
        table = table.set_column(source_idx, "source", pa.nulls(table.num_rows, type=pa.string()))
        pq.write_table(table, source_file)
        spec["minute_parts"][0]["sha256"] = hashlib.sha256(source_file.read_bytes()).hexdigest()
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "uncertified source label"):
            next(iter_pairs(self.root))

    def test_new_provider_requires_t4_domain_and_provenance(self):
        spec = self.body["t4"]
        spec["source"] = "engineering-itch"
        self.save()
        self.assertIn("frozen T4-domain", preflight(self.root)["missing"][0])
        sidecar = self.root / "T4" / MANIFEST
        sidecar.parent.mkdir()
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertIn("frozen T4-domain", preflight(self.root)["missing"][0])
        spec.update(minute_root="T4/minutes", source="../outside")
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertIn("safe source slug", preflight(self.root)["missing"][0])
        spec.update(source="engineering-itch", minute_root="../sibling")
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertFalse(preflight(self.root)["ready"])
        spec["minute_root"] = "T4/minutes"
        spec["evidence"].pop("minute_first_publication_and_revisions")
        sidecar.write_text(json.dumps(self.body), encoding="utf8")
        self.assertIn("minute_first_publication", preflight(self.root)["missing"][0])
        self.assertIn("T4-domain", preflight(self.root, target="t7")["missing"][0])
