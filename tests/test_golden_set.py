from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from retail_ops_agents.evaluation.golden_set import GoldenCase, load_golden_set

GOLDEN_SET = Path(__file__).parent.parent / "data" / "golden_set.yaml"


def test_shipped_golden_set_has_40_cases_across_all_three_categories() -> None:
    """REQ-18: 40 questions covering single-agent, multi-agent, and adversarial cases."""
    cases = load_golden_set(GOLDEN_SET)

    assert len(cases) == 40
    assert Counter(case.category for case in cases) == {
        "single_agent": 18,
        "multi_agent": 12,
        "adversarial": 10,
    }
    assert all(case.reference_answer for case in cases)


def test_multi_agent_cases_expect_tools_of_more_than_one_agent() -> None:
    """REQ-18: a multi-agent case can only pass by using more than one specialist."""
    owners = {
        "search_policies": "policy_agent",
        "query_sales": "data_agent",
        "get_inventory": "data_agent",
        "get_store_info": "data_agent",
        "supplier_lookup": "supply_agent",
        "impact_trace": "supply_agent",
    }

    for case in load_golden_set(GOLDEN_SET):
        if case.category == "multi_agent":
            assert len({owners[tool] for tool in case.expected_tools}) > 1, case.id


def test_case_naming_an_unknown_tool_is_rejected() -> None:
    """REQ-18: expected tools must be tools the system has."""
    with pytest.raises(ValidationError, match="unknown tools"):
        GoldenCase(
            id="X1",
            category="single_agent",
            question="q",
            reference_answer="a",
            expected_tools=["drop_table"],
        )


def test_duplicate_case_ids_are_rejected(tmp_path: Path) -> None:
    """REQ-18: results are keyed by case id, so ids must be unique."""
    case = "- {id: X1, category: single_agent, question: q, reference_answer: a}\n"
    path = tmp_path / "golden.yaml"
    path.write_text(case * 2, encoding="utf-8")

    with pytest.raises(ValueError, match="duplicate case ids"):
        load_golden_set(path)
