"""Ten Simple Rules for Responsible Referencing [Penders 2018].

Bart Penders, *PLoS Computational Biology* 14(4):e1006036, 2018.
https://doi.org/10.1371/journal.pcbi.1006036 (PMC5896885).

Not a LiveCoMS article. It earns its place for the same reason the others do:
the lab verifies the literature behind a project by hand (a quote is checked as
a character-for-character substring of fetched full text; a reference confirmed
in a metadata record but unread is tagged `[record only]`), and a discipline
practised by hand is one that stops being practised the week nobody has time.
This module is that discipline, run every time the checklist runs. It encodes
the four of Penders' ten rules that are properties of files a project writes,
and leaves the six that are judgements about a draft to the person writing it.

WHAT IT MEASURES, AND THE CONVENTION IT MEASURES
------------------------------------------------
Every check below reads one artefact: `literature/quotes.jsonl`, one JSON object
per line, each a passage the project attributes to a source. A project that
quotes no literature has nothing here and the checks report `N/A`; a project
that quotes literature in prose but keeps no such ledger cannot be checked from
its files and the checks report `UNTESTABLE` — never a pass, because an unread
ledger and a perfect one look identical from outside.

Fields read (others ignored):
  id          a stable token for the quote
  source      the citation as written
  doi         the DOI, or "" (Rule 1 canon exception: set canon = true instead)
  provenance  one of PROVENANCE below
  quote       the verbatim passage, for a `verified` provenance
  fulltext    path (relative to project root) of the fetched text the quote is
              a substring of; required for `verified`
  paraphrase  optional: how the project restates the quote in its own prose,
              checked against the quote's own qualifying verbs (Rule 4)
  canon       optional bool: the claim is scientific canon, exempt from Rule 1

WHY A SUBSTRING AND NOT A SIMILARITY
------------------------------------
Rule 3 is "cite in accordance with content", and its failure mode here is not
a loose paraphrase but a quotation mark around words the paper does not contain:
a number changed, a hedge dropped, a residue renumbered. A substring test is the
one test that a quotation either passes exactly or fails, so it is the test a
quotation earns. Near-matches are reported with the longest run that did match,
so the edit is visible rather than scored.
"""

from __future__ import annotations

import json
import re
import unicodedata

from bestpractices import Check, Context, Paper, Result, PASS, FAIL, UNTESTABLE, NA

PAPER = Paper(
    slug="referencing",
    title="Ten simple rules for responsible referencing",
    authors="Bart Penders",
    url="https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1006036",
    doi="10.1371/journal.pcbi.1006036",
    year="2018",
    scope="How a project's citations earn the credibility they confer: a quoted "
          "passage is read and reproduced exactly (Rules 2, 3), a reference "
          "confirmed only in a metadata record is not quoted as if read (Rule 2), "
          "a qualifying verb is the paper's and not the writer's (Rule 4), and "
          "every non-canonical claim carries a resolvable identifier (Rule 1).",
)

LEDGER = "literature/quotes.jsonl"

#: The provenance tags the lab already writes by hand (docs/pooled_sd.md). The
#: distinction `verified` vs the rest is the whole of Rule 2: it records whether
#: the text was READ, not merely that the paper EXISTS.
PROVENANCE = {
    "verified",    # the quoted text was read in the fetched full text
    "record_only", # the bibliographic record was confirmed; the text was not read
    "not_read",    # cited for existence; content not consulted
    "not_found",   # looked for, not located
}

#: Rule 4: verbs that confer authority. A paraphrase may not upgrade the paper's
#: own hedge into one of these. The list is the paper's own example pair
#: ("suggest" vs "establish") widened to the verbs that recur in our reviews.
_ASSERTION_VERBS = re.compile(
    r"\b(establish(?:es|ed)?|prove[sd]?|proven|show[sn]?|showed|demonstrat\w+|"
    r"confirm[sed]*|conclude[sd]?)\b", re.I)
_HEDGE_VERBS = re.compile(
    r"\b(suggest[sed]*|propose[sd]?|indicate[sd]?|imply|implie[sd]|"
    r"consistent with|appear[sed]*|may|might)\b", re.I)


def _fold(text: str) -> str:
    """Normalise for a substring test the way a reader would: unify quotation
    marks, dashes and non-breaking spaces and collapse runs of whitespace, so a
    quote fails on a changed WORD and not on a smart apostrophe or a rewrapped
    line. Case and the characters themselves are left alone — Rule 3 is about
    content, and a changed number must still fail."""
    text = unicodedata.normalize("NFKC", text)
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"'),
                 ("–", "-"), ("—", "-"), (" ", " "), ("−", "-")):
        text = text.replace(a, b)
    return re.sub(r"\s+", " ", text).strip()


def _rows(ctx: Context) -> list[dict] | None:
    raw = ctx.read(LEDGER)
    if not raw.strip():
        return None
    rows = []
    for n, line in enumerate(raw.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            obj = {"id": f"{LEDGER}:{n}", "_malformed": str(exc)}
        rows.append(obj)
    return rows


def _attributed(ctx: Context):
    """The ledger, or a Result saying why it cannot be read. Shared by every
    check so they agree on N/A vs UNTESTABLE rather than each deciding."""
    rows = _rows(ctx)
    if rows is None:
        # No ledger. Does the project quote literature anywhere? If prose quotes
        # a source but no ledger records it, that is the untestable case, not
        # the inapplicable one.
        prose = "".join(p.read_text(errors="replace") for p in ctx.glob("docs/**/*.md"))
        if re.search(r"\bPMID\b|\bPMC\d|\bdoi\b|et al\.", prose, re.I):
            return Result(UNTESTABLE,
                          f"literature is quoted in docs/ but no {LEDGER} records "
                          "which passages were read; cannot check from files",
                          evidence="docs/**/*.md mention papers; " + LEDGER + " absent")
        return Result(NA, f"the project quotes no literature ({LEDGER} absent, "
                          "no citations in docs/)")
    return rows


def _rule2_text_was_read(ctx: Context) -> Result:
    rows = _attributed(ctx)
    if isinstance(rows, Result):
        return rows
    bad = [r.get("id", "?") for r in rows if r.get("provenance") not in PROVENANCE]
    if bad:
        return Result(FAIL, f"{len(bad)} quote(s) carry no provenance tag from "
                      f"{sorted(PROVENANCE)}: {', '.join(map(str, bad[:6]))}",
                      evidence=LEDGER)
    verified = sum(r.get("provenance") == "verified" for r in rows)
    return Result(PASS, f"all {len(rows)} attributed passages carry a provenance "
                  f"tag ({verified} read in full text)", evidence=LEDGER)


def _rule3_quote_is_substring(ctx: Context) -> Result:
    rows = _attributed(ctx)
    if isinstance(rows, Result):
        return rows
    verified = [r for r in rows if r.get("provenance") == "verified"]
    if not verified:
        return Result(UNTESTABLE, "no passage is tagged `verified`, so no "
                      "quotation is claimed to be exact; nothing to check against "
                      "full text", evidence=LEDGER)
    misses = []
    for r in verified:
        quote, path = r.get("quote", ""), r.get("fulltext", "")
        if not quote or not path:
            misses.append((r.get("id", "?"), "missing quote or fulltext path"))
            continue
        body = ctx.read(path)
        if not body:
            misses.append((r.get("id", "?"), f"full text {path!r} absent"))
            continue
        if _fold(quote) in _fold(body):
            continue
        # Report the longest matching run so the edit is visible.
        fq, fb = _fold(quote), _fold(body)
        run = next((fq[i:j] for L in range(len(fq), 10, -1)
                    for i in range(len(fq) - L + 1)
                    for j in (i + L,) if fq[i:j] in fb), "")
        misses.append((r.get("id", "?"),
                       f"not a substring; longest match {len(run)}/{len(fq)} chars"))
    if misses:
        shown = "; ".join(f"{i}: {why}" for i, why in misses[:5])
        return Result(FAIL, f"{len(misses)} of {len(verified)} `verified` quote(s) "
                      f"are not exact substrings of their cited text: {shown}",
                      evidence=LEDGER)
    return Result(PASS, f"all {len(verified)} `verified` quote(s) are exact "
                  "substrings of the fetched full text they cite", evidence=LEDGER)


def _rule2_unread_not_quoted(ctx: Context) -> Result:
    rows = _attributed(ctx)
    if isinstance(rows, Result):
        return rows
    offenders = [r.get("id", "?") for r in rows
                 if r.get("provenance") in {"record_only", "not_read", "not_found"}
                 and (r.get("quote") or "").strip()]
    if offenders:
        return Result(FAIL, f"{len(offenders)} source(s) carry a quoted passage "
                      "while tagged as not read (record_only/not_read/not_found); "
                      f"a record confirms a paper exists, not its words: "
                      f"{', '.join(map(str, offenders[:6]))}", evidence=LEDGER)
    return Result(PASS, "no passage is quoted from a source whose text was not "
                  "read", evidence=LEDGER)


def _rule4_qualifier_is_the_papers(ctx: Context) -> Result:
    rows = _attributed(ctx)
    if isinstance(rows, Result):
        return rows
    paraphrased = [r for r in rows if (r.get("paraphrase") or "").strip()
                   and (r.get("quote") or "").strip()]
    if not paraphrased:
        return Result(UNTESTABLE, "no quote carries a `paraphrase` field, so the "
                      "project's own wording cannot be compared with the paper's "
                      "(Rule 4 is checked only where the restatement is recorded)",
                      evidence=LEDGER)
    inflated = []
    for r in paraphrased:
        q, p = r.get("quote", ""), r.get("paraphrase", "")
        if (_ASSERTION_VERBS.search(p) and not _ASSERTION_VERBS.search(q)
                and _HEDGE_VERBS.search(q)):
            inflated.append(r.get("id", "?"))
    if inflated:
        return Result(FAIL, f"{len(inflated)} paraphrase(s) upgrade the paper's "
                      "hedge into an assertion (e.g. 'suggest' -> 'show'), which "
                      f"Rule 4 calls deception if intentional: "
                      f"{', '.join(map(str, inflated[:6]))}", evidence=LEDGER)
    return Result(PASS, f"no paraphrase inflates its source's qualifying verb "
                  f"across {len(paraphrased)} restatement(s)", evidence=LEDGER)


def _rule1_resolvable_identifier(ctx: Context) -> Result:
    rows = _attributed(ctx)
    if isinstance(rows, Result):
        return rows
    dangling = [r.get("id", "?") for r in rows
                if not (r.get("doi") or "").strip() and not r.get("canon")]
    if dangling:
        return Result(FAIL, f"{len(dangling)} cited source(s) carry neither a DOI "
                      "nor a `canon` flag, so a reader cannot reach them "
                      "(Rule 1's canon exception must be claimed, not assumed): "
                      f"{', '.join(map(str, dangling[:6]))}", evidence=LEDGER)
    return Result(PASS, "every cited source resolves by DOI or is declared canon",
                  evidence=LEDGER)


CHECKS = [
    Check(id="ref-01", severity="must", section="Rule 2",
          question="Does every attributed passage record whether its source was "
                   "read, not merely that it exists?",
          measures=LEDGER + " :: provenance",
          fn=_rule2_text_was_read),
    Check(id="ref-02", severity="must", section="Rule 3",
          question="Is every passage marked `verified` an exact substring of the "
                   "full text it cites?",
          measures=LEDGER + " :: quote vs fulltext",
          fn=_rule3_quote_is_substring),
    Check(id="ref-03", severity="must", section="Rule 2",
          question="Is any passage quoted from a source whose text was not read?",
          measures=LEDGER + " :: provenance vs quote",
          fn=_rule2_unread_not_quoted),
    Check(id="ref-04", severity="should", section="Rule 4",
          question="Does the project's own restatement keep the source's "
                   "qualifying verb rather than upgrading a hedge to an assertion?",
          measures=LEDGER + " :: paraphrase vs quote",
          fn=_rule4_qualifier_is_the_papers),
    Check(id="ref-05", severity="should", section="Rule 1",
          question="Does every non-canonical cited source carry a resolvable "
                   "identifier?",
          measures=LEDGER + " :: doi / canon",
          fn=_rule1_resolvable_identifier),
]
