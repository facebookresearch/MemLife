import unittest
from types import SimpleNamespace
from memlife.memory.experience_export import export_entries, revocations


class ExportTests(unittest.TestCase):
    def setUp(self):
        self.store = SimpleNamespace(stream_id="synthetic", entries=[
            dict(segment_id="a", abs_start=0, abs_end=30, description="secret", transcript="secret"),
            dict(segment_id="b", abs_start=30, abs_end=60, description="future")])
        self.options = dict(scope="consumer", selected_ids=["a", "b"], now=45, start=0, end=60)

    def test_causal_and_private(self):
        records = export_entries(self.store, **self.options)["records"]
        self.assertEqual([r["segment_id"] for r in records], ["a"])
        self.assertNotIn("description", records[0])
        self.assertNotIn("transcript", records[0])

    def test_revocation(self):
        record = export_entries(self.store, **self.options)["records"][0]
        self.assertEqual(revocations(self.store, scope="consumer", revoked_ids=["a"])["revoke"],
                         [record["memory_id"]])
        self.assertEqual(export_entries(self.store, **self.options, revoked_ids=["a"])["records"], [])

    def test_redaction(self):
        with self.assertRaises(ValueError):
            export_entries(self.store, **self.options, include_description=True)
        out = export_entries(self.store, **self.options, include_description=True,
                             redact=lambda _: "[redacted]")
        self.assertEqual(out["records"][0]["description"], "[redacted]")

    def test_unknown_selection(self):
        with self.assertRaises(ValueError):
            export_entries(self.store, **dict(self.options, selected_ids=["unknown"]))


if __name__ == "__main__":
    unittest.main()
