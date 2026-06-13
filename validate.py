"""
Validation script for the NovaPay RAG API Service.

This script:
1. Calls POST /index to build the retrieval index
2. Loads ground truth test cases from ground_truth.json
3. Calls POST /ask for each test case
4. Validates responses against expected outcomes
5. Prints a summary report

Usage:
    First start the server:  uvicorn main:app --port 8000
    Then run:                 python validate.py
"""

import json
import sys
import requests

BASE_URL = "http://localhost:8000"
GROUND_TRUTH_FILE = "ground_truth.json"


def load_ground_truth() -> list[dict]:
    """Load test cases from the ground truth JSON file."""
    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
        return json.load(f)


def call_index() -> dict:
    """Call POST /index to build the retrieval index."""
    response = requests.post(f"{BASE_URL}/index")
    response.raise_for_status()
    return response.json()


def call_ask(question: str) -> dict:
    """Call POST /ask with a question."""
    response = requests.post(f"{BASE_URL}/ask", json={"question": question})
    response.raise_for_status()
    return response.json()


def validate_response(test_case: dict, response: dict) -> dict:
    """
    Validate a single response against the expected ground truth.
    Returns a result dict with pass/fail details.
    """
    result = {
        "question": test_case["question"],
        "description": test_case["description"],
        "passed": True,
        "checks": [],
    }

    # Check 1: Confidence field matches expected
    expected_confidence = test_case["expected_confidence"]
    actual_confidence = response.get("confidence", "")
    confidence_match = actual_confidence == expected_confidence
    result["checks"].append({
        "name": "confidence",
        "passed": confidence_match,
        "expected": expected_confidence,
        "actual": actual_confidence,
    })
    if not confidence_match:
        result["passed"] = False

    # Check 2: Expected keywords found in answer (only for answered_from_docs)
    if expected_confidence == "answered_from_docs":
        answer = response.get("answer", "").lower()
        keywords = test_case["expected_keywords"]
        missing_keywords = []
        for kw in keywords:
            if kw.lower() not in answer:
                missing_keywords.append(kw)

        keywords_match = len(missing_keywords) == 0
        result["checks"].append({
            "name": "keywords_in_answer",
            "passed": keywords_match,
            "expected_keywords": keywords,
            "missing_keywords": missing_keywords,
        })
        if not keywords_match:
            result["passed"] = False

    # Check 3: Expected source document appears in sources (only for answered_from_docs)
    if expected_confidence == "answered_from_docs" and test_case.get("expected_source"):
        sources = response.get("sources", [])
        source_files = [s.get("source", "") for s in sources]
        expected_source = test_case["expected_source"]
        source_match = expected_source in source_files
        result["checks"].append({
            "name": "source_document",
            "passed": source_match,
            "expected_source": expected_source,
            "actual_sources": source_files,
        })
        if not source_match:
            result["passed"] = False

    # Check 4: For insufficient_context, answer should NOT make claims
    if expected_confidence == "insufficient_context":
        answer = response.get("answer", "")
        # The answer should indicate lack of information
        has_disclaimer = any(phrase in answer.lower() for phrase in [
            "don't have enough information",
            "no relevant information",
            "insufficient",
            "not found",
            "cannot answer",
        ])
        result["checks"].append({
            "name": "disclaimer_present",
            "passed": has_disclaimer,
            "actual_answer_preview": answer[:100],
        })
        if not has_disclaimer:
            result["passed"] = False

    result["actual_answer"] = response.get("answer", "")[:200]
    return result


def print_report(results: list[dict], index_stats: dict):
    """Print a formatted validation report."""
    print("=" * 70)
    print("NovaPay RAG Pipeline - Validation Report")
    print("=" * 70)
    print()
    print(f"Index Stats: {index_stats['num_documents']} documents, "
          f"{index_stats['num_chunks']} chunks indexed")
    print()
    print("-" * 70)

    passed = 0
    failed = 0

    for i, r in enumerate(results, 1):
        status = "PASS" if r["passed"] else "FAIL"
        icon = "✓" if r["passed"] else "✗"
        print(f"\n  [{icon}] Test {i}: {r['description']}")
        print(f"      Question: {r['question']}")
        print(f"      Status:   {status}")

        if not r["passed"]:
            for check in r["checks"]:
                if not check["passed"]:
                    print(f"      Failed Check: {check['name']}")
                    if "expected" in check:
                        print(f"        Expected: {check['expected']}")
                        print(f"        Actual:   {check['actual']}")
                    if "missing_keywords" in check:
                        print(f"        Missing keywords: {check['missing_keywords']}")
                    if "expected_source" in check:
                        print(f"        Expected source: {check['expected_source']}")
                        print(f"        Actual sources:  {check['actual_sources']}")

        if r["passed"]:
            passed += 1
        else:
            failed += 1

    print()
    print("-" * 70)
    print(f"\n  SUMMARY: {passed}/{len(results)} passed, {failed}/{len(results)} failed")
    print(f"  Pass Rate: {passed / len(results) * 100:.1f}%")
    print()
    print("=" * 70)

    return failed == 0


def test_error_handling():
    """Test error handling scenarios."""
    print("\n" + "=" * 70)
    print("Error Handling Tests")
    print("=" * 70)

    errors_passed = 0
    errors_total = 0

    # Test: empty question
    errors_total += 1
    try:
        resp = requests.post(f"{BASE_URL}/ask", json={"question": ""})
        if resp.status_code == 400:
            print("  [✓] Empty question returns 400")
            errors_passed += 1
        else:
            print(f"  [✗] Empty question returned {resp.status_code}, expected 400")
    except Exception as e:
        print(f"  [✗] Empty question test failed: {e}")

    # Test: whitespace-only question
    errors_total += 1
    try:
        resp = requests.post(f"{BASE_URL}/ask", json={"question": "   "})
        if resp.status_code == 400:
            print("  [✓] Whitespace-only question returns 400")
            errors_passed += 1
        else:
            print(f"  [✗] Whitespace-only question returned {resp.status_code}, expected 400")
    except Exception as e:
        print(f"  [✗] Whitespace-only question test failed: {e}")

    print(f"\n  Error Handling: {errors_passed}/{errors_total} passed")
    return errors_passed == errors_total


def main():
    print("\nStarting NovaPay RAG Pipeline Validation...")
    print(f"Target: {BASE_URL}")
    print()

    # Step 1: Index documents
    print("Step 1: Indexing documents...")
    try:
        index_stats = call_index()
        print(f"  ✓ Indexed {index_stats['num_documents']} documents, "
              f"{index_stats['num_chunks']} chunks")
    except requests.ConnectionError:
        print("  ✗ ERROR: Cannot connect to server. Is it running?")
        print(f"    Start with: uvicorn main:app --port 8000")
        sys.exit(1)
    except Exception as e:
        print(f"  ✗ ERROR: Indexing failed: {e}")
        sys.exit(1)

    # Step 2: Load ground truth
    print("\nStep 2: Loading ground truth test cases...")
    test_cases = load_ground_truth()
    print(f"  ✓ Loaded {len(test_cases)} test cases")

    # Step 3: Run test cases
    print("\nStep 3: Running test cases...")
    results = []
    for tc in test_cases:
        try:
            response = call_ask(tc["question"])
            result = validate_response(tc, response)
            results.append(result)
        except Exception as e:
            results.append({
                "question": tc["question"],
                "description": tc["description"],
                "passed": False,
                "checks": [{"name": "request_error", "passed": False, "error": str(e)}],
                "actual_answer": f"ERROR: {e}",
            })

    # Step 4: Print report
    all_passed = print_report(results, index_stats)

    # Step 5: Error handling tests
    errors_passed = test_error_handling()

    # Exit code
    if all_passed and errors_passed:
        print("\n  All validations PASSED. Pipeline is working correctly.")
        sys.exit(0)
    else:
        print("\n  Some validations FAILED. Review the report above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
