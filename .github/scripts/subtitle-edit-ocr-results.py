#!/usr/bin/env python3
"""Assert that an OCR JUnit report shows all expected tests passing."""

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

EXPECTED_TESTS = 6

_ATTRIBUTES = ("tests", "failures", "errors", "skipped")


def assert_ocr_results(junit_path: Path) -> None:
    """Require exactly EXPECTED_TESTS tests with no failures, errors, or skips.

    Counts are summed over every ``<testsuite>`` element. A missing file,
    malformed XML, or a missing or non-integer attribute raises ValueError.
    """
    try:
        root = ET.parse(junit_path).getroot()
    except OSError as error:
        raise ValueError(f"Unable to read JUnit results from {junit_path}: {error}") from error
    except ET.ParseError as error:
        raise ValueError(f"Malformed JUnit XML in {junit_path}: {error}") from error

    totals = {name: 0 for name in _ATTRIBUTES}
    for suite in root.iter("testsuite"):
        for name in _ATTRIBUTES:
            raw_value = suite.get(name)
            if raw_value is None:
                raise ValueError(f"JUnit testsuite in {junit_path} is missing the {name!r} attribute.")
            try:
                value = int(raw_value)
            except ValueError as error:
                raise ValueError(
                    f"JUnit testsuite in {junit_path} has a non-integer {name!r} attribute: {raw_value!r}."
                ) from error
            totals[name] += value

    if totals["tests"] != EXPECTED_TESTS:
        raise ValueError(f"Expected {EXPECTED_TESTS} OCR tests, found {totals['tests']}.")
    if totals["failures"] != 0:
        raise ValueError(f"Expected 0 OCR test failures, found {totals['failures']}.")
    if totals["errors"] != 0:
        raise ValueError(f"Expected 0 OCR test errors, found {totals['errors']}.")
    if totals["skipped"] != 0:
        raise ValueError(f"Expected 0 skipped OCR tests, found {totals['skipped']}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--junitxml", required=True, type=Path, help="JUnit XML report to check")
    args = parser.parse_args()

    try:
        assert_ocr_results(args.junitxml)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
