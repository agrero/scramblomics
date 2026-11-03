from protein_scramble.legacy_comparison import compare_legacy_behavior


def test_legacy_comparison_reports_expected_difference_categories():
    report = compare_legacy_behavior({"same": 1, "changed": 1, "missing": 1}, {"same": 1, "changed": 2, "added": 1})
    assert report == {"missing_from_rewrite": ("missing",), "added_by_rewrite": ("added",), "unchanged": ("same",), "changed": ("changed",)}


def test_failed_fixture_record_does_not_hide_successful_records():
    report = compare_legacy_behavior({"ok": "success", "bad": "failure"}, {"ok": "success"})
    assert report["unchanged"] == ("ok",)
    assert report["missing_from_rewrite"] == ("bad",)
