
import re
from typing import Optional


def normalize_text(text: str) -> str:
    """Normalize text for keyword comparison."""
    return re.sub(
        r"\s+", " ", text.lower()
    ).strip()


def evaluate_response(
    response: str,
    expected_keywords: list[str],
    min_length: int = 20,
    max_length: int = 2000,
    latency_seconds: Optional[float] = None,
    max_latency_seconds: float = 10.0,
    token_usage: Optional[dict] = None
) -> dict:
    """
    Evaluate an LLM response using deterministic checks.

    Keyword coverage is a basic relevance proxy,
    not a semantic relevance score.
    """

    normalized_response = normalize_text(response)

    # 1. Response completeness
    is_not_empty = bool(normalized_response)

    # 2. Response length
    response_length = len(response)
    length_valid = (
        min_length <= response_length <= max_length
    )

    # 3. Keyword coverage
    matched_keywords = [
        keyword for keyword in expected_keywords
        if normalize_text(keyword) in normalized_response
    ]

    missing_keywords = [
        keyword for keyword in expected_keywords
        if normalize_text(keyword) not in normalized_response
    ]

    keyword_coverage = (
        len(matched_keywords) / len(expected_keywords)
        if expected_keywords else 1.0
    )

    relevance_passed = keyword_coverage >= 0.5

    # 4. Latency
    latency_passed = (
        latency_seconds is None
        or latency_seconds <= max_latency_seconds
    )

    # 5. Token usage
    token_usage_valid = (
        token_usage is None
        or (
            token_usage.get("input_tokens", 0) >= 0
            and token_usage.get("output_tokens", 0) >= 0
        )
    )

    checks = {
        "response_not_empty": is_not_empty,
        "response_length_valid": length_valid,
        "keyword_relevance_passed": relevance_passed,
        "latency_passed": latency_passed,
        "token_usage_valid": token_usage_valid
    }

    passed_checks = sum(checks.values())
    total_checks = len(checks)

    return {
        "status": (
            "PASS"
            if all(checks.values())
            else "FAIL"
        ),
        "score": round(
            passed_checks / total_checks * 100, 2
        ),
        "checks": checks,
        "response_length": response_length,
        "keyword_coverage": round(
            keyword_coverage * 100, 2
        ),
        "matched_keywords": matched_keywords,
        "missing_keywords": missing_keywords,
        "latency_seconds": latency_seconds,
        "token_usage": token_usage
    }
