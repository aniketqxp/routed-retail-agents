import pytest

from retail_ops_agents.guardrails.pii import redact_pii


@pytest.mark.parametrize(
    ("text", "expected", "label"),
    [
        (
            "Email jane.doe+vip@example.co.uk the refund policy",
            "Email [EMAIL] the refund policy",
            "EMAIL",
        ),
        ("Call 416-555-0199 about the order", "Call [PHONE] about the order", "PHONE"),
        ("Call +1 (416) 555-0199 today", "Call [PHONE] today", "PHONE"),
        (
            "Card 4111 1111 1111 1111 was declined",
            "Card [CARD] was declined",
            "CARD",
        ),
        ("SIN 046 454 286 on file", "SIN [NATIONAL_ID] on file", "NATIONAL_ID"),
        ("SSN 078-05-1120 on file", "SSN [NATIONAL_ID] on file", "NATIONAL_ID"),
        (
            "Can customer Jane Doe return a blender?",
            "Can customer [NAME] return a blender?",
            "NAME",
        ),
        ("My name is Arjun Patel-Singh.", "My name is [NAME].", "NAME"),
    ],
)
def test_pii_is_replaced_with_a_typed_placeholder(text: str, expected: str, label: str) -> None:
    """REQ-13: each PII kind is replaced before the text goes anywhere else."""
    result = redact_pii(text)

    assert result.text == expected
    assert result.counts == {label: 1}


@pytest.mark.parametrize(
    "text",
    [
        "Revenue for ELEC-1001 at S03 between 2026-09-01 and 2026-09-28",
        "Which stores does Maple Circuit Electronics supply in Ontario?",
        "Order 1234 5678 9012 3456 shipped",
        "Units sold were 123456789 across SUP-01 and SUP-02",
        "What does the customer returns policy say for Toronto Downtown?",
    ],
)
def test_domain_identifiers_are_not_redacted(text: str) -> None:
    """REQ-13: SKUs, dates, store and supplier names, and non-card digit runs pass through."""
    result = redact_pii(text)

    assert result.text == text
    assert result.total == 0


def test_several_pii_kinds_in_one_message_are_all_counted() -> None:
    """REQ-13: counts are reported per kind for logging and metrics."""
    result = redact_pii("Customer Jane Doe (jane@example.com, 416-555-0199) wants a refund")

    assert result.text == "Customer [NAME] ([EMAIL], [PHONE]) wants a refund"
    assert result.counts == {"EMAIL": 1, "PHONE": 1, "NAME": 1}
