import re
from collections.abc import Callable

from pydantic import BaseModel

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
# Canadian SIN (3-3-3) and US SSN (3-2-4); both need separators so that plain
# nine-digit quantities and identifiers are left alone.
_NATIONAL_ID = re.compile(r"\b(?:\d{3}[ -]\d{3}[ -]\d{3}|\d{3}-\d{2}-\d{4})\b")
_PHONE = re.compile(r"(?<![\w-])(?:\+?1[ .-]?)?(?:\(\d{3}\)\s?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])")
# Names are recognized only after a cue. Store, supplier, and product names in
# this domain are capitalized too, so capitalization alone would over-redact.
_NAME = re.compile(
    r"(?P<cue>\b(?i:my name is|customer named|employee named|customer|employee|cashier"
    r"|shopper|mr\.?|mrs\.?|ms\.?|dr\.?)\s+)"
    r"(?P<name>[A-Z][a-z]+(?:[ -][A-Z][a-z]+){0,2})"
)


class RedactionResult(BaseModel):
    text: str
    counts: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.counts.values())


def _passes_luhn(candidate: str) -> bool:
    digits = [int(char) for char in candidate if char.isdigit()]
    checksum = 0
    for index, digit in enumerate(reversed(digits)):
        doubled = digit * 2 if index % 2 else digit
        checksum += doubled - 9 if doubled > 9 else doubled
    return checksum % 10 == 0


def redact_pii(text: str) -> RedactionResult:
    """Replace emails, card and national ID numbers, phones, and cued names with placeholders."""
    counts: dict[str, int] = {}

    def replace_with(
        label: str, keep: Callable[[re.Match[str]], bool] = lambda _: False
    ) -> Callable[[re.Match[str]], str]:
        def replace(match: re.Match[str]) -> str:
            if keep(match):
                return match.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"{match.groupdict().get('cue') or ''}[{label}]"

        return replace

    # Cards before national IDs and phones: a card number contains shorter digit
    # groups that the later patterns would otherwise claim.
    text = _EMAIL.sub(replace_with("EMAIL"), text)
    text = _CARD.sub(replace_with("CARD", lambda match: not _passes_luhn(match.group(0))), text)
    text = _NATIONAL_ID.sub(replace_with("NATIONAL_ID"), text)
    text = _PHONE.sub(replace_with("PHONE"), text)
    text = _NAME.sub(replace_with("NAME"), text)
    return RedactionResult(text=text, counts=counts)
