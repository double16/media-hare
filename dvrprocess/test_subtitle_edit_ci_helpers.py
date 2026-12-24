import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "subtitle-edit-existing-pr.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("subtitle_edit_existing_pr", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_module()


def _pr(**overrides):
    pr = {
        "number": 42,
        "title": "Update Subtitle-Edit to 4.0.0",
        "state": "open",
        "mergedAt": None,
        "url": "https://example.invalid/pull/42",
        "headRefName": "update-subtitle-edit",
    }
    pr.update(overrides)
    return pr


def _run_cli(args):
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _write_prs(tmp_path, payload, name="prs.json"):
    prs_file = tmp_path / name
    if isinstance(payload, str):
        prs_file.write_text(payload, encoding="utf-8")
    else:
        prs_file.write_text(json.dumps(payload), encoding="utf-8")
    return prs_file


def test_expected_title():
    assert helper.expected_title("4.0.0") == "Update Subtitle-Edit to 4.0.0"


def test_open_pr_matching_tag_returns_it():
    pr = _pr()
    assert helper.find_existing_pr([pr], "4.0.0") is pr


def test_closed_unmerged_match_returns_it():
    pr = _pr(state="closed", mergedAt=None)
    assert helper.find_existing_pr([pr], "4.0.0") is pr


def test_closed_merged_match_returns_it():
    pr = _pr(state="closed", mergedAt="2026-12-24T00:00:00Z")
    assert helper.find_existing_pr([pr], "4.0.0") is pr


def test_empty_list_returns_none():
    assert helper.find_existing_pr([], "4.0.0") is None


def test_pr_for_different_tag_on_same_branch_returns_none():
    assert helper.find_existing_pr([_pr(title="Update Subtitle-Edit to 3.9.0")], "4.0.0") is None


def test_title_differing_only_by_case_returns_none():
    assert helper.find_existing_pr([_pr(title="update Subtitle-Edit to 4.0.0")], "4.0.0") is None


def test_first_match_is_returned():
    first = _pr(number=42)
    second = _pr(number=43)
    assert helper.find_existing_pr([first, second], "4.0.0") is first


@pytest.mark.parametrize("field", ["title", "state"])
def test_entry_missing_title_or_state_raises(field):
    pr = _pr()
    del pr[field]
    with pytest.raises(ValueError):
        helper.find_existing_pr([pr], "4.0.0")


def test_entry_with_non_string_title_raises():
    with pytest.raises(ValueError):
        helper.find_existing_pr([_pr(title=42)], "4.0.0")


def test_non_dict_entry_raises():
    with pytest.raises(ValueError):
        helper.find_existing_pr(["not-a-pr"], "4.0.0")


def test_cli_github_output_writes_found_true_for_match(tmp_path):
    prs_file = _write_prs(tmp_path, [_pr()])
    output_file = tmp_path / "github-output.txt"

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file), "--github-output", str(output_file)])

    assert result.returncode == 0
    assert output_file.read_text(encoding="utf-8") == "found=true\n"
    assert (
        "::notice::Existing Subtitle Edit 4.0.0 PR #42 is open "
        "(https://example.invalid/pull/42) — skipping upgrade" in result.stdout
    )


def test_cli_github_output_writes_found_false_for_no_match(tmp_path):
    prs_file = _write_prs(tmp_path, [_pr(title="Update Subtitle-Edit to 3.9.0")])
    output_file = tmp_path / "github-output.txt"

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file), "--github-output", str(output_file)])

    assert result.returncode == 0
    assert output_file.read_text(encoding="utf-8") == "found=false\n"


def test_cli_without_github_output_prints_found(tmp_path):
    prs_file = _write_prs(tmp_path, [])

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 0
    assert "found=false" in result.stdout.splitlines()


def test_cli_without_github_output_prints_found_true_for_match(tmp_path):
    prs_file = _write_prs(tmp_path, [_pr()])

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 0
    assert "found=true" in result.stdout.splitlines()


def test_cli_exits_1_on_invalid_utf8(tmp_path):
    prs_file = tmp_path / "prs.json"
    prs_file.write_bytes(b"\xff\xfe not utf-8")

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 1
    assert result.stderr.strip()


def test_cli_exits_1_on_malformed_json(tmp_path):
    prs_file = _write_prs(tmp_path, "{not json")

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 1
    assert result.stderr.strip()


def test_cli_exits_1_on_non_list_payload(tmp_path):
    prs_file = _write_prs(tmp_path, {"number": 42})

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 1
    assert result.stderr.strip()


def test_cli_exits_1_on_malformed_entry(tmp_path):
    pr = _pr()
    del pr["title"]
    prs_file = _write_prs(tmp_path, [pr])

    result = _run_cli(["--release-tag", "4.0.0", "--prs", str(prs_file)])

    assert result.returncode == 1
    assert result.stderr.strip()


OCR_SCRIPT_PATH = Path(__file__).resolve().parents[1] / ".github" / "scripts" / "subtitle-edit-ocr-results.py"


def _load_ocr_module():
    spec = importlib.util.spec_from_file_location("subtitle_edit_ocr_results", OCR_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ocr_helper = _load_ocr_module()


def _write_junit(tmp_path, name="junit.xml", **attributes):
    values = {"tests": "6", "failures": "0", "errors": "0", "skipped": "0"}
    values.update({key: str(value) for key, value in attributes.items()})
    attrs = " ".join(f'{key}="{value}"' for key, value in values.items())
    junit_file = tmp_path / name
    junit_file.write_text(f"<testsuite {attrs} />\n", encoding="utf-8")
    return junit_file


def _run_ocr_cli(args):
    return subprocess.run(
        [sys.executable, str(OCR_SCRIPT_PATH), *args],
        capture_output=True,
        text=True,
        check=False,
    )


def test_ocr_expected_tests_is_six():
    assert ocr_helper.EXPECTED_TESTS == 6


def test_ocr_results_pass_for_six_passing_tests(tmp_path):
    assert ocr_helper.assert_ocr_results(_write_junit(tmp_path)) is None


def test_ocr_results_sum_across_multiple_testsuites(tmp_path):
    junit_file = tmp_path / "junit.xml"
    junit_file.write_text(
        "<testsuites>"
        '<testsuite tests="3" failures="0" errors="0" skipped="0" />'
        '<testsuite tests="3" failures="0" errors="0" skipped="0" />'
        "</testsuites>\n",
        encoding="utf-8",
    )

    assert ocr_helper.assert_ocr_results(junit_file) is None


def test_ocr_results_reject_all_tests_skipped(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, skipped="6"))


def test_ocr_results_reject_one_failure(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, failures="1"))


def test_ocr_results_reject_one_error(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, errors="1"))


def test_ocr_results_reject_fewer_than_expected_tests(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, tests="5"))


def test_ocr_results_reject_more_than_expected_tests(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, tests="7"))


def test_ocr_results_reject_zero_testsuites(tmp_path):
    junit_file = tmp_path / "junit.xml"
    junit_file.write_text("<testsuites />\n", encoding="utf-8")

    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(junit_file)


def test_ocr_results_reject_malformed_xml(tmp_path):
    junit_file = tmp_path / "junit.xml"
    junit_file.write_text("<testsuite tests=", encoding="utf-8")

    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(junit_file)


def test_ocr_results_reject_nonexistent_file(tmp_path):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(tmp_path / "missing.xml")


@pytest.mark.parametrize("field", ["tests", "failures", "errors", "skipped"])
def test_ocr_results_reject_missing_attribute(tmp_path, field):
    junit_file = tmp_path / "junit.xml"
    attributes = {"tests": "6", "failures": "0", "errors": "0", "skipped": "0"}
    del attributes[field]
    attrs = " ".join(f'{key}="{value}"' for key, value in attributes.items())
    junit_file.write_text(f"<testsuite {attrs} />\n", encoding="utf-8")

    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(junit_file)


@pytest.mark.parametrize("field", ["tests", "failures", "errors", "skipped"])
def test_ocr_results_reject_non_integer_attribute(tmp_path, field):
    with pytest.raises(ValueError):
        ocr_helper.assert_ocr_results(_write_junit(tmp_path, **{field: "six"}))


def test_ocr_cli_exits_0_on_passing_report(tmp_path):
    result = _run_ocr_cli(["--junitxml", str(_write_junit(tmp_path))])

    assert result.returncode == 0


def test_ocr_cli_exits_1_on_skipped_report(tmp_path):
    result = _run_ocr_cli(["--junitxml", str(_write_junit(tmp_path, skipped="6"))])

    assert result.returncode == 1
    assert result.stderr.strip()


def test_ocr_cli_exits_1_on_nonexistent_file(tmp_path):
    result = _run_ocr_cli(["--junitxml", str(tmp_path / "missing.xml")])

    assert result.returncode == 1
    assert result.stderr.strip()
