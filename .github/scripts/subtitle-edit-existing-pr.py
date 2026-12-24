#!/usr/bin/env python3
"""Report whether a Subtitle Edit upgrade PR already exists for a release tag."""

import argparse
import json
import sys
from pathlib import Path


def expected_title(release_tag: str) -> str:
    """Return the exact PR title for a Subtitle Edit release tag."""
    return f"Update Subtitle-Edit to {release_tag}"


def find_existing_pr(pull_requests: list[dict], release_tag: str) -> dict | None:
    """Return the first PR whose title exactly matches the release tag.

    Open and closed PRs both count: a closed PR for a tag means the upgrade
    for that version was already attempted and must not be recreated.
    """
    for entry in pull_requests:
        if not isinstance(entry, dict):
            raise ValueError("Each pull request entry must be an object.")
        if not isinstance(entry.get("title"), str):
            raise ValueError("Each pull request entry must have a string title.")
        if not isinstance(entry.get("state"), str):
            raise ValueError("Each pull request entry must have a string state.")
    for entry in pull_requests:
        if entry["title"] == expected_title(release_tag):
            return entry
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-tag", required=True, help="Candidate Subtitle Edit release tag")
    parser.add_argument("--prs", required=True, type=Path, help="JSON file containing a list of pull requests")
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Append found=true/false to this file instead of printing it to stdout",
    )
    args = parser.parse_args()

    try:
        data = json.loads(args.prs.read_text(encoding="utf-8"))
    except OSError as error:
        print(f"error: unable to read pull requests from {args.prs}: {error}", file=sys.stderr)
        return 1
    except json.JSONDecodeError as error:
        print(f"error: malformed JSON in {args.prs}: {error}", file=sys.stderr)
        return 1
    except UnicodeDecodeError as error:
        print(f"error: invalid UTF-8 in {args.prs}: {error}", file=sys.stderr)
        return 1

    if not isinstance(data, list):
        print("error: pull request payload must be a JSON list", file=sys.stderr)
        return 1

    try:
        match = find_existing_pr(data, args.release_tag)
    except ValueError as error:
        print(f"error: malformed pull request entry: {error}", file=sys.stderr)
        return 1

    found = match is not None
    if found:
        number = match.get("number")
        url = match.get("url")
        if isinstance(number, bool) or not isinstance(number, int) or not isinstance(url, str):
            print("error: matching pull request entry must have an integer number and a string url", file=sys.stderr)
            return 1
        print(
            f"::notice::Existing Subtitle Edit {args.release_tag} PR #{number} "
            f"is {match['state']} ({url}) — skipping upgrade"
        )

    try:
        if args.github_output is not None:
            with args.github_output.open("a", encoding="utf-8") as handle:
                handle.write(f"found={'true' if found else 'false'}\n")
        else:
            print(f"found={'true' if found else 'false'}")
    except OSError as error:
        print(f"error: unable to write found output: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
