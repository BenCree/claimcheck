"""What makes a row a hit, so that a hit rate always comes with the rule behind it.

A hit rate of 12% can mean many things. A hit can be a pKD of 6 or more in a binding assay, or a yes from a cell
screen, and the two rates cannot be compared. So `rate` does not return a bare number. It returns the rate together
with its `LabelRule`, and `LabelRule.comparable_to` says whether two rates can stand side by side.

This is for your own scripts. No other part of claimcheck uses it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from claimcheck.exceptions import UnusableLabelRule

__all__ = ["LabelRule", "UnusableLabelRule", "rate"]


@dataclass(frozen=True)
class LabelRule:
    """The rule that says which rows are hits. The first four fields are required.

    Raises
    ------
    UnusableLabelRule
        If one of the four is empty, because then nobody can compare the rule with another one.
    """

    name: str
    #: How it was measured, for example `biophysical_binding`, `hts_dose_response` or `cell_viability`. People tend to
    #: leave this out, but a pIC50 of 6 from cells and a pKD of 6 from SPR do not say the same thing.
    assay: str
    #: What was measured: `pKD`, `pIC50`, or `binary_call` for a yes or no.
    endpoint: str
    #: The rule in words, exact enough to apply it to the raw values again.
    statement: str
    #: False if the data came as yes or no. The threshold behind them is then unknown, so nobody can ask how the rate
    #: changes with it.
    thresholdable: bool = True
    citation: str | None = None
    note: str | None = None

    def __post_init__(self) -> None:
        missing = [f for f in ("name", "assay", "endpoint", "statement") if not getattr(self, f)]
        if missing:
            raise UnusableLabelRule(
                f"label rule {self.name or '<unnamed>'} is missing {missing}; "
                f"without them it cannot be compared with another rule"
            )

    def describe(self) -> str:
        """The rule in a few words, for a table or the caption of a figure."""
        return f"{self.name} ({self.assay}, {self.endpoint})"

    def comparable_to(self, other: LabelRule) -> tuple[bool, str]:
        """Whether rates from the two rules can stand side by side, and a sentence that says why.

        They need the same assay and the same endpoint. Thresholds that look alike are not enough.
        """
        if self.assay != other.assay:
            return False, (
                f"{self.name} is {self.assay} and {other.name} is "
                f"{other.assay}; rates from different assays are not "
                f"comparable"
            )
        if self.endpoint != other.endpoint:
            return False, (f"{self.name} thresholds {self.endpoint} and {other.name} thresholds {other.endpoint}")
        return True, f"both {self.assay} on {self.endpoint}"

    def as_dict(self) -> dict:
        """All fields of the rule, to write them next to the rate."""
        return asdict(self)


def rate(n_positive: int, n_total: int, rule: LabelRule) -> dict:
    """The share of hits, together with the rule that defines a hit.

    It is a dictionary and not a number on purpose. A number is soon copied somewhere without its rule.

    Raises
    ------
    ValueError
        If there are no rows, or if the number of hits is below zero or above the number of rows.

    Examples
    --------
    >>> rule = LabelRule("strong", "biophysical_binding", "pKD", "pKD >= 6.0 measured by SPR at 25 C")
    >>> hits = rate(12, 100, rule)
    >>> hits["rate"], hits["label_rule"]
    (0.12, 'strong (biophysical_binding, pKD)')
    """
    if n_total <= 0:
        raise ValueError("a rate over zero rows is not a rate")
    if not 0 <= n_positive <= n_total:
        raise ValueError(f"{n_positive} positives out of {n_total} rows")
    return {
        "n_positive": int(n_positive),
        "n_total": int(n_total),
        "rate": n_positive / n_total,
        "label_rule": rule.describe(),
        **{f"label_{k}": v for k, v in rule.as_dict().items()},
    }
