import json

from nnunet_comparison.compare_variants import compare, load, paired_cases


def _s(mean, cases):
    return {"mean": mean, "topo": 0.4, "sdice": 0.9, "voi": 0.6, "per_case": cases}


def test_paired_counts_and_largest():
    p = paired_cases({"a": 0.5, "b": 0.5, "c": 0.5}, {"a": 0.6, "b": 0.49, "c": 0.5})
    assert p["n"] == 3 and p["better"] == 1 and p["worse"] == 1
    assert abs(p["mean"] - 0.03) < 1e-9 and abs(p["without_largest"] - (-0.005)) < 1e-9


def test_robust_rule_rejects_one_volume_gain():
    base = _s(0.5, {"a": 0.5, "b": 0.5, "c": 0.5})
    lumpy = _s(0.53, {"a": 0.6, "b": 0.495, "c": 0.495})       # one big gain, two small losses
    steady = _s(0.51, {"a": 0.51, "b": 0.51, "c": 0.51})
    rows = compare([("base", base), ("lumpy", lumpy), ("steady", steady)])
    assert rows[1].endswith("REJECT") and rows[2].endswith("ACCEPT")


def test_load_uses_last_line(tmp_path):
    f = tmp_path / "s.json"
    f.write_text("log line\n" + json.dumps(_s(0.5, {"a": 0.5})) + "\n")
    assert load(f)["mean"] == 0.5


def test_missing_variant_is_skipped_not_fatal(tmp_path):
    from nnunet_comparison.compare_variants import try_load
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_s(0.5, {"a": 0.5, "b": 0.5})) + "\n")
    empty = tmp_path / "empty.json"
    empty.write_text("")
    for path in (tmp_path / "absent.json", empty):
        summary, reason = try_load(path)
        assert summary is None and reason
    other = _s(0.51, {"c": 0.51})                                 # no volume in common with the baseline
    rows = compare([("base", load(good)), ("gone", None), ("other", other)], reasons={"gone": "FileNotFoundError"})
    assert rows[1] == "gone: unavailable (FileNotFoundError) -> SKIP"
    assert rows[2].startswith("other: unavailable") and rows[2].endswith("SKIP")


def test_missing_baseline_stops(tmp_path):
    import pytest
    with pytest.raises(SystemExit):
        compare([("base", None), ("x", _s(0.5, {"a": 0.5}))])
