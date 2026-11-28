#!/usr/bin/env python3
"""Zero-skips & zero-failures verification gate: Parses pytest JUnit XML output and enforces
that zero tests were skipped, failed, or errored (including collection errors).
"""

import sys
import xml.etree.ElementTree as ET
from pathlib import Path


def check_no_skips(xml_path: str) -> int:
    path = Path(xml_path)
    if not path.exists():
        print(f"[-] FATAL: JUnit XML test report not found at {xml_path}", file=sys.stderr)
        return 1

    try:
        tree = ET.parse(path)
        root = tree.getroot()
    except Exception as e:
        print(f"[-] FATAL: Failed to parse JUnit XML {xml_path}: {e}", file=sys.stderr)
        return 1

    skipped_tests = []
    failed_tests = []
    errored_tests = []
    total_tests = 0
    suite_errors = 0
    suite_failures = 0

    suites = root.findall(".//testsuite") if root.tag == "testsuites" else [root]
    for suite in suites:
        total_tests += int(suite.attrib.get("tests", 0))
        suite_errors += int(suite.attrib.get("errors", 0))
        suite_failures += int(suite.attrib.get("failures", 0))

    for testcase in root.findall(".//testcase"):
        classname = testcase.attrib.get("classname", "")
        name = testcase.attrib.get("name", "")
        fqn = f"{classname}::{name}"

        skipped_elem = testcase.find("skipped")
        if skipped_elem is not None:
            message = skipped_elem.attrib.get("message", "") or skipped_elem.text or "No message"
            skipped_tests.append((fqn, message.strip()))

        failure_elem = testcase.find("failure")
        if failure_elem is not None:
            message = failure_elem.attrib.get("message", "") or failure_elem.text or "Failure"
            failed_tests.append((fqn, message.strip()))

        error_elem = testcase.find("error")
        if error_elem is not None:
            message = error_elem.attrib.get("message", "") or error_elem.text or "Error"
            errored_tests.append((fqn, message.strip()))

    failed = False
    if total_tests == 0 and suite_errors == 0 and suite_failures == 0:
        print("[-] GATE FAILED: 0 tests collected.", file=sys.stderr)
        failed = True

    if suite_errors > 0 or errored_tests:
        print(f"\n[-] GATE FAILED: Found {max(suite_errors, len(errored_tests))} error(s) (including collection errors):", file=sys.stderr)
        for name, msg in errored_tests:
            print(f"    - {name}: {msg}", file=sys.stderr)
        failed = True

    if suite_failures > 0 or failed_tests:
        print(f"\n[-] GATE FAILED: Found {max(suite_failures, len(failed_tests))} failure(s):", file=sys.stderr)
        for name, msg in failed_tests:
            print(f"    - {name}: {msg}", file=sys.stderr)
        failed = True

    if skipped_tests:
        print(f"\n[-] ZERO-SKIPS GATE FAILED: Found {len(skipped_tests)} skipped test(s):", file=sys.stderr)
        for name, msg in skipped_tests:
            print(f"    - {name}: {msg}", file=sys.stderr)
        failed = True

    if failed:
        return 1

    print(f"[+] TEST GATE PASSED: 0 skipped, 0 failed, 0 errors out of {total_tests} executed tests in {path.name}.")
    return 0


def main():
    xml_file = sys.argv[1] if len(sys.argv) > 1 else "test-results.xml"
    sys.exit(check_no_skips(xml_file))


if __name__ == "__main__":
    main()
