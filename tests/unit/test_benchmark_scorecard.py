from benchmarks.run_scorecard import canonical_sha256, collect_metrics


def test_scorecard_digest_is_canonical():
    assert canonical_sha256({"b": 2, "a": 1}) == canonical_sha256({"a": 1, "b": 2})


def test_scorecard_marks_unavailable_runners_pending(monkeypatch):
    def missing_extension(_name):
        raise ImportError("extension is not built")

    monkeypatch.setattr("benchmarks.run_scorecard.importlib.import_module", missing_extension)

    metrics = collect_metrics()

    assert [metric["status"] for metric in metrics] == ["PENDING", "PENDING", "PENDING"]
    assert metrics[0]["reason"] == "Compiled rust_ext.RustPDILGatekeeper is unavailable in this checkout."
    assert "fabricates scores" in metrics[1]["reason"]
