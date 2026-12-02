
from src.llm.evaluator import evaluate_response


def test_successful_response_evaluation():

    response = (
        "ETL testing includes data validation "
        "and checking duplicate records."
    )

    result = evaluate_response(
        response=response,
        expected_keywords=[
            "ETL",
            "data validation",
            "duplicate records"
        ],
        latency_seconds=2.5,
        token_usage={
            "input_tokens": 20,
            "output_tokens": 40
        }
    )

    assert result["status"] == "PASS"
    assert result["score"] == 100.0
    assert result["keyword_coverage"] == 100.0


def test_missing_keywords():

    response = (
        "ETL testing validates data "
        "during data migration."
    )

    result = evaluate_response(
        response=response,
        expected_keywords=[
            "ETL",
            "data validation",
            "duplicate records"
        ]
    )

    assert result["keyword_coverage"] < 100
    assert "duplicate records" in result["missing_keywords"]


def test_empty_response():

    result = evaluate_response(
        response="",
        expected_keywords=["ETL"]
    )

    assert result["status"] == "FAIL"
    assert result["checks"]["response_not_empty"] is False


def test_latency_failure():

    result = evaluate_response(
        response="ETL testing validates data quality.",
        expected_keywords=["ETL"],
        latency_seconds=15,
        max_latency_seconds=10
    )

    assert result["checks"]["latency_passed"] is False
    assert result["status"] == "FAIL"


def test_response_length_failure():

    result = evaluate_response(
        response="Short",
        expected_keywords=["ETL"],
        min_length=20
    )

    assert result["checks"]["response_length_valid"] is False
    assert result["status"] == "FAIL"
