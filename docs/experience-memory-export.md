# Selected experience memory export

This experimental extension works with the existing MemoryStore and Entry
objects. It exports selected absolute-clock intervals only if the complete
segment ends by the supplied causal cutoff. It does not alter retrieval or
published benchmarks. Example (synthetic data):

    from memlife.memory.store import Entry, MemoryStore
    from memlife.memory.experience_export import export_entries, revocations

    store = MemoryStore("example", [
        Entry("segment-1", "video-1", 0, 0, 30, 0, 30, "example", "")
    ])
    result = export_entries(store, scope="consumer", selected_ids=["segment-1"],
                            now=30, start=0, end=30)
    removed = revocations(store, scope="consumer", revoked_ids=["segment-1"])

Descriptions are omitted unless explicitly enabled with a redaction callback;
transcripts, video and audio are never exported by this utility. Segment
and stream identifiers themselves may be sensitive: select synthetic or
approved records and review the result before sharing. Stable IDs are not
anonymization. Revocation records tell a consumer which ID to delete;
they do not erase copies elsewhere or establish an authorization boundary.

An independently maintained personal assistant such as
[LifeCanvas OS](https://github.com/suhasagg/LifeCanvas-OS) could consume these
records through a future importer. No importer or live integration is claimed.

Run from the repository root after installing the package:
    python -m unittest discover -s tests -p test_experience_export.py
    ruff check memlife/memory/experience_export.py tests/test_experience_export.py

AI-assisted initial implementation. Unit and live validation have not been run.
