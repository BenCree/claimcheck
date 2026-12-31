"""Units: whether two columns can be compared, and how to get from one unit to another.

Two units are comparable if they measure the same quantity and the factor between them is known. kcal/mol and kJ/mol
both measure a molar energy, and one kcal is 4.184 kJ. An energy and a length are not comparable. You can still ask
whether one goes up with the other, but a slope between them then has a unit of its own.

`compatible` says yes in both cases, and its sentence tells you which one it is. `convert` does the conversion. If it
does not know the factor, it raises `UnknownUnit`. It does not hand back the number as it was, because that would look
like a conversion.

`None` as a unit means that nobody declared one. A number that has no unit, such as a ratio, has the unit `"1"`.

These functions are for your own scripts. `relate` does not call them. It wants a unit for every column of a claim,
and where a method needs columns in the same unit, it compares the units as they are written.
"""

from __future__ import annotations

from dataclasses import dataclass

from claimcheck.exceptions import UnknownUnit

__all__ = ["UNITS", "Unit", "UnknownUnit", "compatible", "convert"]


@dataclass(frozen=True)
class Unit:
    """One unit: how it is written, which quantity it measures, and what to know about it."""

    symbol: str
    quantity: str
    note: str = ""


#: The units that claimcheck knows. A unit gets in here when somebody needs it and has checked what it measures.
UNITS: dict[str, Unit] = {
    "1": Unit("1", "dimensionless", "declared dimensionless, not undeclared"),
    "g/mol": Unit("g/mol", "molar mass"),
    "Da": Unit("Da", "molar mass", "numerically equal to g/mol"),
    "kcal/mol": Unit("kcal/mol", "molar energy"),
    "kJ/mol": Unit("kJ/mol", "molar energy"),
    # The energy of one particle. kcal/mol is the energy of a mole of them, which is another quantity, so the two
    # cannot be converted here.
    "eV": Unit("eV", "energy", "per particle, NOT per mole"),
    "log10(1/M)": Unit("log10(1/M)", "affinity", "higher = stronger binding"),
    # Affinities under the names that assays use. They cannot be converted to kcal/mol either: dG = -RT ln(10) * pKD
    # needs a temperature, so it is a formula and not a factor. `compatible` calls a score in kcal/mol and a pKD two
    # different quantities, and that is right.
    "pKD": Unit("pKD", "affinity", "-log10(K_D / 1 M), higher = stronger binding"),
    "pKi": Unit("pKi", "affinity", "-log10(K_i / 1 M), higher = stronger binding"),
    "pIC50": Unit(
        "pIC50",
        "affinity",
        "-log10(IC50 / 1 M). NOT interchangeable with pKD or pKi: an "
        "IC50 depends on substrate concentration and assay conditions",
    ),
    # Lengths and times, for simulations. An angstrom is written as 0.1 nm.
    "nm": Unit("nm", "length"),
    "0.1 nm": Unit("0.1 nm", "length", "an angstrom, spelled portably"),
    "ps": Unit("ps", "time"),
    "ns": Unit("ns", "time"),
}

#: What to multiply by to get from the first unit to the second. Only pairs that somebody has checked are here. One
#: kcal is 4.184 kJ by definition.
_FACTORS: dict[tuple[str, str], float] = {
    ("g/mol", "Da"): 1.0,
    ("Da", "g/mol"): 1.0,
    ("kcal/mol", "kJ/mol"): 4.184,
    ("kJ/mol", "kcal/mol"): 1.0 / 4.184,
    ("nm", "0.1 nm"): 10.0,
    ("0.1 nm", "nm"): 0.1,
    ("ns", "ps"): 1000.0,
    ("ps", "ns"): 0.001,
}


def convert(value: float, frm: str, to: str) -> float:
    """The `value`, given in the unit `frm`, in the unit `to`.

    Raises
    ------
    UnknownUnit
        If one of the two units is not in `UNITS`, if they measure different quantities, or if there is no factor.

    Examples
    --------
    >>> convert(1.0, "kcal/mol", "kJ/mol")
    4.184
    """
    if frm not in UNITS:
        raise UnknownUnit(f"unit {frm!r} is not declared in claimcheck.units")
    if to not in UNITS:
        raise UnknownUnit(f"unit {to!r} is not declared in claimcheck.units")
    if frm == to:
        return value
    if UNITS[frm].quantity != UNITS[to].quantity:
        raise UnknownUnit(
            f"{frm!r} is a {UNITS[frm].quantity} and {to!r} is a "
            f"{UNITS[to].quantity}; that is a change of quantity, not a "
            f"conversion, and this module will not do it silently"
        )
    try:
        return value * _FACTORS[(frm, to)]
    except KeyError:
        raise UnknownUnit(
            f"no checked factor for {frm!r} -> {to!r}. Add one with its source "
            f"rather than letting this return the input unchanged"
        ) from None


def compatible(a: str | None, b: str | None) -> tuple[bool, str]:
    """Whether it means anything to relate two columns with the units `a` and `b`, and a sentence that says why.

    A yes does not mean that `convert` can do it: two different quantities can be related too, but not converted.

    Examples
    --------
    >>> compatible("kcal/mol", "kJ/mol")
    (True, 'kcal/mol and kJ/mol are both molar energy, factor 4.184')
    >>> compatible("pKD", "pIC50")[0]
    False
    >>> compatible("kcal/mol", "nm")[0]
    True
    """
    if a is None or b is None:
        which = "x" if a is None else "y"
        return False, f"no unit declared for {which}"
    for u in (a, b):
        if u not in UNITS:
            return False, (
                f"unit {u!r} is not declared in claimcheck.units; add it there rather than assuming what it means"
            )
    if a == b:
        return True, f"both {a}"
    qa, qb = UNITS[a].quantity, UNITS[b].quantity
    if qa != qb:
        # Whether an energy goes up with a length is a normal question, so this is fine. The sentence says that they
        # are two quantities, so that nobody takes a slope between them for a conversion factor.
        return True, (
            f"{a} is a {qa} and {b} is a {qb} — different quantities, "
            f"so any slope between them carries units and is not a "
            f"conversion factor"
        )
    # The same quantity in two units needs a factor. pKD and pIC50 have none: they are both affinities, but an IC50
    # also depends on how the assay was done.
    if (a, b) not in _FACTORS:
        return False, (f"{a} and {b} are both {qa} but no checked factor relates them; add one to claimcheck.units")
    return True, f"{a} and {b} are both {qa}, factor {_FACTORS[(a, b)]:g}"
