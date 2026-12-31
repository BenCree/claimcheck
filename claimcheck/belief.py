"""What rests on what, and which results inherit a doubt.

    python -m claimcheck.belief <project-dir> [<out.json>] [--owner-root <dir>]

`claimcheck.relate` judges each claim on its own. But results rest on each other. A ranking by docking score rests on
the docked poses, and a docked pose stands in for the real one. If the poses turn out to be wrong, the ranking is in
doubt too, even where its own claim still holds. This module keeps a small map of such links and follows them.

You write the map in the `[belief]` table of `context.toml`. It has three parts:

- `nodes` are the things that can be right or wrong: a method, a quantity, a docked pose.
- `claims` are sentences about two nodes, such as "docked_pose approximates crystal_pose". Each has a status that says
  how well it is supported. With `tested_by`, the status follows from the verdict that `relate` computed.
- `rests_on` names, for each result, the nodes that it rests on.

Then you can ask it:

    from claimcheck.belief import BeliefGraph
    g = BeliefGraph.from_project(".")
    g.caveats_on("energies")    # which warnings belong beside a number from this result
    g.open_questions()          # which claims are still waiting for a test
    g.stale_if("docked_pose")   # what has to be computed again if this changes
    g.in_doubt("energy")        # which nodes can pass a doubt on to this one

The first two are not the same question. A claim that was tested and turned out false is no open question any more, but
every number that rests on it needs the warning. The last two are not the same either. If two methods share an
approximation, a change in one does not make the other out of date, but if the approximation is wrong, both are in
doubt. The tables in `claimcheck.vocabulary` say which holds for each status and for each kind of link.

The map knows only what somebody wrote down. It cannot warn about an assumption that is not in it.

This needs nothing but the standard library, and `tests/test_dependencies.py` holds it to that. People ask what is in
doubt when something is broken, and then an optional package may be what is missing. `claimcheck.graph` writes the same
map as RDF, for programs that read that.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

from claimcheck._io import atomic_write_text, command, read_context, read_json
from claimcheck.exceptions import BeliefError
from claimcheck.vocabulary import (
    BOTH_WAYS,
    CARRIES_CAVEAT,
    DOUBT_KINDS,
    NODE_KINDS,
    OPEN_QUESTION,
    PREDICATES,
    STATUSES,
    TO_OBJECT,
    TO_SUBJECT,
)

__all__ = [
    "BeliefError",
    "BeliefGraph",
    "Claim",
    "Node",
    "bearers",
    "check_claim",
    "render",
]


@dataclass(frozen=True)
class Node:
    """One thing that can be right or wrong, such as a method, a quantity or a docked pose."""

    id: str
    #: One of `claimcheck.vocabulary.NODE_KINDS`. It is there for the reader, no answer depends on it.
    kind: str
    label: str = ""


@dataclass(frozen=True)
class Claim:
    """One sentence about two nodes, such as "docked_pose approximates crystal_pose", and how well it is supported."""

    subject: str
    #: One of `claimcheck.vocabulary.PREDICATES`.
    predicate: str
    object: str
    #: One of `claimcheck.vocabulary.STATUSES`.
    status: str
    evidence: str = ""
    #: The relationship in `results/claims.json` whose verdict set the status, by its id or as `"x ~ y"`. Empty if a
    #: person wrote the status. If another project decides the claim, this is a relationship of that project.
    tested_by: str = ""
    #: The project that decides this claim, if it is another one. Several projects can rest on the same assumption, and
    #: when one of them settles it, the others read the answer there. The status and the evidence come from that
    #: project. The nodes still have to be declared here.
    defined_in: str = ""
    #: A fact nearby that is not evidence for this claim. "It is a hundred times faster" does not show that a method
    #: can replace the slow one, and written as evidence it would look as if it did. A note travels with the warning.
    note: str = ""

    @property
    def recomputed(self) -> bool:
        """Whether a verdict set the status, and not a person."""
        return bool(self.tested_by)

    @property
    def open_question(self) -> bool:
        """Whether somebody still has to test this."""
        return bool(STATUSES[self.status]["open_question"])

    @property
    def carries_caveat(self) -> bool:
        """Whether a warning belongs beside every number that rests on this."""
        return bool(STATUSES[self.status]["carries_caveat"])

    @property
    def stale_direction(self) -> str | None:
        """Which end a change in the other one makes out of date: "backward" the subject, "forward" the object.

        None means neither.
        """
        d = PREDICATES[self.predicate]["stale"]
        return None if d is None else str(d)

    @property
    def doubt_direction(self) -> str:
        """Which end inherits a doubt about this claim, as one of `claimcheck.vocabulary.DOUBT_KINDS`."""
        return str(PREDICATES[self.predicate]["doubt"])

    def __str__(self) -> str:
        return f"{self.subject} --{self.predicate}--> {self.object}"


def bearers(c: Claim) -> tuple[str, ...]:
    """The end of a claim whose numbers need its warning, or both ends.

    Say that a surrogate approximates a reference, and that this turns out false. That is bad news for the surrogate,
    and the reference is as good as before. So the warning goes to the end that depends on the other one. Where neither
    depends on the other, or both share an assumption, it goes to both.

    Examples
    --------
    >>> bearers(Claim("docked_pose", "approximates", "crystal_pose", "falsified"))
    ('docked_pose',)
    >>> bearers(Claim("gaff", "shares_approximation_with", "sage", "assumed"))
    ('gaff', 'sage')
    """
    d = c.doubt_direction
    if d == TO_SUBJECT:
        return (c.subject,)
    if d == TO_OBJECT:
        return (c.object,)
    return (c.subject, c.object)


def check_claim(c: Claim, nodes: set[str]) -> None:
    """Refuse a claim that cannot mean what it says.

    Parameters
    ----------
    c
        The claim, with its status filled in.
    nodes
        The ids of the declared nodes.

    Raises
    ------
    BeliefError
        The predicate or the status does not exist, a node is not declared, or the evidence does not fit the status.
    """
    if c.predicate not in PREDICATES:
        raise BeliefError(
            f"unknown predicate {c.predicate!r}; the vocabulary has {len(PREDICATES)}: {', '.join(sorted(PREDICATES))}"
        )
    if PREDICATES[c.predicate].get("doubt") not in DOUBT_KINDS:
        # Here the vocabulary has a hole, and the author of the claim did nothing wrong. A default would be an answer
        # that nobody chose. It is checked here and not at import, so that only projects that use the word are stopped.
        raise BeliefError(
            f"predicate {c.predicate!r} is in the vocabulary but its `doubt` "
            f"column is not one of {DOUBT_KINDS}, so there is no answer to "
            f"which end of it a caveat belongs beside. Classify it in "
            f"claimcheck/vocabulary.py, with the reason, and this claim will "
            f"load"
        )
    if c.status not in STATUSES:
        raise BeliefError(
            f"unknown status {c.status!r}; the vocabulary has {len(STATUSES)}: {', '.join(sorted(STATUSES))}"
        )
    # A misspelt node would be a new thing that nothing else is connected to, so no doubt would ever reach it.
    for role, nid in (("subject", c.subject), ("object", c.object)):
        if nid not in nodes:
            raise BeliefError(
                f"{role} {nid!r} of claim `{c}` is not a declared node. "
                f"Declare it under [[belief.nodes]], or fix the spelling"
            )
    # Some statuses need something to back them. "untested" says that nobody has looked, so it can have no evidence:
    # if there is some, somebody did look and forgot to change the status.
    ev = c.evidence.strip()
    if STATUSES[c.status]["evidence_required"] and not ev:
        raise BeliefError(f"claim `{c}` has status {c.status!r}, which requires evidence, and has none")
    if c.status == "untested" and ev:
        raise BeliefError(
            f"claim `{c}` is 'untested' and carries evidence — {ev[:60]!r}. "
            f"If somebody looked, say what they found; 'untested' means nobody "
            f"has"
        )


def _owner_dir(where: str, owner: str, siblings: Path | None, owner_roots: tuple[Path, ...] = ()) -> Path:
    """The folder of the project `owner`, which decides a claim for others.

    It is looked for beside this project and in the folders that `--owner-root` names. If two different folders have
    a project of that name, it is refused, because the order of the folders would decide the claim.
    """
    roots: list[Path] = []
    if siblings is not None:
        roots.append(siblings)
    roots.extend(owner_roots)
    if not roots:
        raise BeliefError(
            f"{where} is defined_in {owner!r}, but this graph was built from a "
            f"mapping with no directory to resolve it against. Load with "
            f"`BeliefGraph.from_project`, or pass `siblings=`"
        )
    # The key is the real path, so a folder that is reached in two ways, such as through a link, counts once.
    found: dict[Path, Path] = {}
    for r in roots:
        cand = Path(r) / owner
        if (cand / "context.toml").is_file():
            found.setdefault(cand.resolve(), cand)
    if len(found) > 1:
        shown = ", ".join(str(p) for p in sorted(found.values()))
        raise BeliefError(
            f"{where} is defined_in {owner!r}, which resolves to "
            f"{len(found)} different directories: {shown}. Which one decides "
            f"the claim would depend on the order the roots were given. Pass "
            f"only the root that owns it"
        )
    if found:
        return next(iter(found.values()))
    tried = ", ".join(str(Path(r) / owner / "context.toml") for r in roots)
    raise BeliefError(
        f"{where} is defined_in {owner!r}, and {tried} does not exist. Name a "
        f"sibling project directory, not a file or a path, or pass the "
        f"directory that holds the owner with `--owner-root`"
    )


def _from_owner(raw: dict, where: str, owner: str, siblings: Path | None, owner_roots: tuple[Path, ...] = ()) -> Claim:
    """One claim as the project that owns it decides it. This is what `defined_in` asks for.

    The owner is loaded like any other project, so a claim that its data settled arrives here settled.
    """
    owner_dir = _owner_dir(where, owner, siblings, owner_roots)
    # The owner has to decide all its claims itself. Then one name answers "who decides this", and two projects cannot
    # send us back and forth.
    doc = read_context(owner_dir).get("belief") or {}
    chained = [c for c in (doc.get("claims") or []) if c.get("defined_in")]
    if chained:
        raise BeliefError(
            f"{where} is defined_in {owner!r}, which itself uses `defined_in` "
            f"({len(chained)} claim(s)). Name the project that decides the claim itself"
        )

    # The owner has to make exactly this claim, and give one answer.
    key = (str(raw["subject"]), str(raw["predicate"]), str(raw["object"]))
    src = BeliefGraph.from_project(owner_dir)
    hits = [c for c in src.claims if (c.subject, c.predicate, c.object) == key]
    if not hits:
        raise BeliefError(
            f"{where} is defined_in {owner!r}, which asserts no claim "
            f"`{key[0]} --{key[1]}--> {key[2]}`. Importing a claim the owner "
            f"does not make would invent a status nobody wrote"
        )
    answers = sorted({(c.status, c.evidence) for c in hits})
    if len(answers) > 1:
        # Within one project two answers are allowed, see `BeliefGraph.contradictions`. From here nobody could say
        # which one counts.
        raise BeliefError(
            f"{where} is defined_in {owner!r}, which asserts "
            f"`{key[0]} --{key[1]}--> {key[2]}` with "
            f"{len(answers)} different answers: "
            f"{'; '.join(f'{s} ({e[:60]!r})' if e else s for s, e in answers)}. Resolve it there first"
        )
    got = hits[0]
    return Claim(
        subject=key[0],
        predicate=key[1],
        object=key[2],
        status=got.status,
        evidence=got.evidence,
        tested_by=got.tested_by,
        defined_in=owner,
        # The note is ours. Whether the claim holds is the owner's business, what it means for our numbers is not.
        note=str(raw.get("note", "") or ""),
    )


def _verdict_for(where: str, tested: str, recomputed: dict[str, dict] | None) -> dict:
    """The verdict of the relationship that `tested_by` names, by its id or as `"x ~ y"`.

    Two relationships can have the same pair of columns. Then only an id tells them apart, and the pair is refused.
    """
    if recomputed is None:
        raise BeliefError(
            f"{where} is tested by {tested!r}, but no recomputed verdicts "
            f"were supplied. Load with `BeliefGraph.from_project`, which "
            f"reads `results/claims.json`, or pass `recomputed=`"
        )
    if f"__ambiguous__{tested}" in recomputed:
        n = recomputed[f"__ambiguous__{tested}"]["__n"]
        raise BeliefError(
            f"{where} is tested by {tested!r}, and {n} relationships in "
            f"`results/claims.json` are over that pair of columns — most "
            f"often the same claim at two resampling units, which is worth "
            f"declaring and cannot be named this way. Give each an `id` in "
            f"`[[relationships]]` and put the id in `tested_by`"
        )
    r = recomputed.get(tested)
    if r is None:
        known = ", ".join(sorted(k for k in recomputed if not k.startswith("__ambiguous__"))) or "none"
        raise BeliefError(
            f"{where} is tested by {tested!r}, which names no relationship in `results/claims.json`. Known: {known}"
        )
    return r


@dataclass
class BeliefGraph:
    """The map of a project: its nodes, its claims, and which results rest on what.

    Load it with `BeliefGraph.from_project`.

    Examples
    --------
    A ranking rests on docking scores, the scores depend on the docked poses, and nobody has tested the poses. (The
    nodes are left out to keep this short.)

    >>> graph = BeliefGraph(
    ...     claims=[
    ...         Claim("docking_score", "depends_on", "docked_pose", "by_construction"),
    ...         Claim("docked_pose", "approximates", "crystal_pose", "assumed"),
    ...     ],
    ...     rests_on={"ranking.csv": ("docking_score",)},
    ... )
    >>> [(c["status"], c["claim"]) for c in graph.caveats_on("ranking.csv")]
    [('assumed', 'docked_pose --approximates--> crystal_pose')]
    >>> graph.stale_if("docked_pose")
    ['docking_score']
    """

    #: Each node under its id.
    nodes: dict[str, Node] = field(default_factory=dict)
    #: The claims, in the order in which they are declared.
    claims: list[Claim] = field(default_factory=list)
    #: For each result, the ids of the nodes that it rests on. A result can have any name that you will ask about
    #: later: the id of a dataset, the name of a rule, the path of a file. It often rests on several nodes, and every
    #: one of them brings its own doubts, so all of them have to be named.
    rests_on: dict[str, tuple[str, ...]] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        doc: dict,
        recomputed: dict[str, dict] | None = None,
        siblings: Path | None = None,
        owner_roots: tuple[Path, ...] = (),
    ) -> BeliefGraph:
        """Build the map from the `[belief]` table.

        Parameters
        ----------
        doc
            The table as Python reads it from TOML, with the keys `nodes`, `claims` and `rests_on`.
        recomputed
            The verdicts, each under the id of its relationship and under `"x ~ y"`. A claim with `tested_by` takes its
            status from here.
        siblings
            The folder in which this project lies. `defined_in` names another project in it.
        owner_roots
            More folders in which to look for the projects that `defined_in` names.

        Raises
        ------
        BeliefError
            Something in the table has no meaning, such as a node that is not declared.
        """
        g = cls()
        # The nodes come first, because everything else names them.
        for spec in doc.get("nodes") or []:
            nid = str(spec.get("id", "")).strip()
            if not nid:
                raise BeliefError(f"a [[belief.nodes]] block has no `id`: {spec}")
            kind = spec.get("kind")
            if kind not in NODE_KINDS:
                raise BeliefError(
                    f"node {nid!r}: unknown kind {kind!r}; the vocabulary has "
                    f"{len(NODE_KINDS)}: {', '.join(NODE_KINDS)}"
                )
            if nid in g.nodes:
                raise BeliefError(f"node {nid!r} is declared twice")
            g.nodes[nid] = Node(id=nid, kind=str(kind), label=str(spec.get("label", "")))

        # Two claims are the same one if these five things agree. They are named here, because a comparison of whole
        # claims would let a second copy through if it has another note.
        seen: dict[tuple, int] = {}
        for i, raw in enumerate(doc.get("claims") or []):
            c = cls._claim(raw, i, recomputed, siblings, owner_roots)
            check_claim(c, set(g.nodes))
            key = (c.subject, c.predicate, c.object, c.status, c.evidence)
            if key in seen:
                # Written twice, a claim counts twice in every total. The same sentence with another status is
                # allowed, and `contradictions` lists it.
                raise BeliefError(
                    f"claim `{c}` [{c.status}] is declared twice, at "
                    f"claims[{seen[key]}] and claims[{i}], identical including "
                    f"evidence. Delete one"
                )
            seen[key] = i
            g.claims.append(c)

        # Then the results. One node may be written without a list.
        for name, spec in (doc.get("rests_on") or {}).items():
            ids = [spec] if isinstance(spec, str) else list(spec)
            if not ids:
                # An empty list would look like "nothing is in doubt", although nobody said what the result rests on.
                raise BeliefError(f"rests_on[{name!r}] is empty. Name the node(s) it rests on, or delete the entry")
            for nid in ids:
                if nid not in g.nodes:
                    # A misspelt node breaks nothing. The doubt would never arrive, and the result would look better
                    # than it is.
                    raise BeliefError(f"rests_on[{name!r}] names {nid!r}, which is not a declared node")
            if len(set(ids)) != len(ids):
                raise BeliefError(f"rests_on[{name!r}] names the same node twice: {ids}")
            g.rests_on[str(name)] = tuple(str(i) for i in ids)
        return g

    @staticmethod
    def _claim(
        raw: dict,
        i: int,
        recomputed: dict[str, dict] | None,
        siblings: Path | None = None,
        owner_roots: tuple[Path, ...] = (),
    ) -> Claim:
        """One claim. Its status comes from the author, from a verdict (`tested_by`) or from another project."""
        where = f"claims[{i}]"
        for k in ("subject", "predicate", "object"):
            if not str(raw.get(k, "")).strip():
                raise BeliefError(f"{where} has no {k!r}: {raw}")
        # Another project decides this claim. An answer written here as well would be a second one, and whoever reads
        # the file would believe it.
        owner = str(raw.get("defined_in", "") or "").strip()
        if owner:
            for k in ("status", "evidence", "tested_by"):
                if k in raw:
                    raise BeliefError(
                        f"{where} declares both `defined_in` and {k!r}. The "
                        f"owning project decides this claim; a second answer "
                        f"beside it is one a reader will believe. Delete the "
                        f"`{k}` line, or drop `defined_in` and own it here"
                    )
            return _from_owner(raw, where, owner, siblings, owner_roots)
        tested = str(raw.get("tested_by", "") or "").strip()
        # No verdict decides it, so the author has to say what they believe.
        if not tested:
            if "status" not in raw:
                raise BeliefError(
                    f"{where} has no `status` and no `tested_by`. Either say "
                    f"what you believe, or name the relationship that settles "
                    f"it"
                )
            return Claim(
                subject=str(raw["subject"]),
                predicate=str(raw["predicate"]),
                object=str(raw["object"]),
                status=str(raw["status"]),
                evidence=str(raw.get("evidence", "") or ""),
                note=str(raw.get("note", "") or ""),
            )
        # A verdict decides it. Here too, a status or evidence written by hand would be a second answer. A note is
        # allowed, because no computation can supply it or contradict it.
        if "status" in raw:
            raise BeliefError(
                f"{where} declares both `tested_by` and `status`. The verdict "
                f"recomputed from the data sets the status; a hand-written one "
                f"beside it is a second answer that will be read. Delete the "
                f"`status` line"
            )
        if "evidence" in raw:
            raise BeliefError(
                f"{where} declares both `tested_by` and `evidence`. The "
                f"evidence for a recomputed claim is the recomputation — it is "
                f"filled in from `results/claims.json`"
            )
        r = _verdict_for(where, tested, recomputed)
        status = str(r["status"])
        if status not in STATUSES:
            raise BeliefError(
                f"{where}: the recomputed verdict carries status {status!r}, which is not in the vocabulary"
            )
        # The verdict `unverifiable` arrives as "untested", which has no evidence. The reason that `relate` gives is
        # about the check and not about the claim.
        evidence = str(r.get("why", "")) if STATUSES[status]["evidence_required"] else ""
        return Claim(
            subject=str(raw["subject"]),
            predicate=str(raw["predicate"]),
            object=str(raw["object"]),
            status=status,
            evidence=evidence,
            tested_by=tested,
            note=str(raw.get("note", "") or ""),
        )

    @classmethod
    def from_project(cls, root: Path | str, owner_roots: tuple[Path, ...] = ()) -> BeliefGraph:
        """Read the map of a project, with the statuses that its verdicts give.

        Parameters
        ----------
        root
            The folder with `context.toml` and `results/claims.json`. The verdicts are read only if a claim needs them.
        owner_roots
            More folders in which to look for the projects that `defined_in` names. The one above `root` is always
            searched.

        Raises
        ------
        BeliefError
            There is no `[belief]` table, or something in it has no meaning.
        """
        root = Path(root)
        ctx = read_context(root)
        doc = ctx.get("belief")
        if not doc:
            raise BeliefError(
                f"{root / 'context.toml'} declares no [belief] table. docs/REFERENCE.md shows how to write one"
            )
        # `resolve` comes before `parent`, because the parent of "." is "." again, and the Snakemake rule loads the
        # project as ".".
        return cls.from_dict(
            doc, recomputed=cls._recomputed(root, doc), siblings=root.resolve().parent, owner_roots=tuple(owner_roots)
        )

    @staticmethod
    def _recomputed(root: Path, doc: dict) -> dict[str, dict] | None:
        """The verdicts in `results/claims.json`, by id and by `"x ~ y"`, or None if no claim needs them."""
        # A claim that another project decides never looks at the verdicts of this one, so it does not need the file.
        if not any(c.get("tested_by") and not c.get("defined_in") for c in (doc.get("claims") or [])):
            return None
        path = root / "results" / "claims.json"
        if not path.is_file():
            # A project can declare its claims before it has data, and `relate` cannot run then either.
            raise BeliefError(
                f"claims use `tested_by`, so their status comes from {path}, which does not exist. "
                f"Run `python -m claimcheck.relate` first, once the data are there"
            )
        return BeliefGraph._index(read_json(path))

    @staticmethod
    def _index(doc: dict) -> dict[str, dict]:
        """The verdicts under the id of their relationship, and under `"x ~ y"` where only one has that pair."""
        out: dict[str, dict] = {}
        ambiguous: dict[str, int] = {}
        for r in doc["relationships"]:
            rid = str(r.get("id", "") or "")
            if rid:
                if rid in out:
                    raise BeliefError(f"two relationships share the id {rid!r}. An id exists to name one of them")
                out[rid] = r
            # If two relationships share a pair, the pair is taken out again. Taking the first one would be a choice
            # that nobody made.
            key = f"{r['x']} ~ {r['y']}"
            if key in out or key in ambiguous:
                out.pop(key, None)
                ambiguous[key] = ambiguous.get(key, 1) + 1
            else:
                out[key] = r
        for key, n in ambiguous.items():
            # This is not an error yet: a project may have the pair twice and name both by id. `_verdict_for`
            # refuses it when a claim asks for the pair.
            out[f"__ambiguous__{key}"] = {"__n": n}
        return out

    @staticmethod
    def _reach(nid: str, succ: dict[str, set[str]]) -> set[str]:
        """Everything that can be reached from `nid`, step by step along `succ`, but never `nid` itself.

        Circles come to an end, because each step keeps only what was not seen before.
        """
        empty: set[str] = set()
        seen: set[str] = set()
        frontier = {nid}
        while frontier:
            nxt: set[str] = set()
            for f in frontier:
                nxt |= succ.get(f, empty)
            frontier = nxt - seen - {nid}
            seen |= frontier
        return seen

    def _staleness_index(self) -> dict[str, set[str]]:
        """For each node, the nodes one step away that are out of date when it changes.

        It is made anew every time, because claims can be added to the map after it was loaded.
        """
        succ: dict[str, set[str]] = {}
        for c in self.claims:
            d = c.stale_direction
            if d == "backward":
                succ.setdefault(c.object, set()).add(c.subject)
            elif d == "forward":
                succ.setdefault(c.subject, set()).add(c.object)
        return succ

    def stale_if(self, nid: str) -> list[str]:
        """The nodes that have to be computed again when `nid` changes.

        This follows the links in the direction of a change, as many steps as there are. `in_doubt` asks the other
        question.
        """
        return sorted(self._reach(nid, self._staleness_index()))

    def stale_table(self) -> list[tuple[str, str]]:
        """Every pair of a node that changes and a node that is out of date then.

        One index serves all nodes. `stale_if` for each of them would make it again every time.
        """
        succ = self._staleness_index()
        return sorted((n, s) for n in self.nodes for s in self._reach(n, succ))

    def open_questions(self) -> list[dict]:
        """The claims that are still waiting for a test.

        A claim that turned out false is not here: it was tested, and the answer is known.

        Returns
        -------
        list of dict
            One for each claim, in the order in which they are declared. Read the `note` before you plan a run: it can
            say that the question has no answer in this project, for example because a method cannot handle any of the
            molecules.
        """
        return [
            {
                "claim": str(c),
                "status": c.status,
                "subject": c.subject,
                "predicate": c.predicate,
                "object": c.object,
                "predicate_means": PREDICATES[c.predicate]["meaning"],
                "why_open": STATUSES[c.status]["meaning"],
                "evidence": c.evidence,
                "note": c.note,
                "recomputed_from": c.tested_by,
                "defined_in": c.defined_in,
            }
            for c in self.claims
            if c.open_question
        ]

    def _doubt_index(self) -> tuple[dict[str, set[str]], dict[str, set[str]]]:
        """What each node rests on, and what it shares an assumption with, one step away.

        These are two maps because they are followed differently. If a rests on b and b on c, then a rests on c. But if
        a and b share one assumption, and b and c share another, then a and c have nothing in common.
        """
        rests: dict[str, set[str]] = {}
        peers: dict[str, set[str]] = {}
        for c in self.claims:
            d = c.doubt_direction
            if d == TO_SUBJECT:
                rests.setdefault(c.subject, set()).add(c.object)
            elif d == TO_OBJECT:
                rests.setdefault(c.object, set()).add(c.subject)
            elif d == BOTH_WAYS:
                peers.setdefault(c.subject, set()).add(c.object)
                peers.setdefault(c.object, set()).add(c.subject)
        return rests, peers

    @classmethod
    def _doubt_reach(cls, nid: str, rests: dict[str, set[str]], peers: dict[str, set[str]]) -> set[str]:
        """Every node whose doubt lands on `nid`.

        First comes everything that it rests on, as many steps as there are. Then, once, whatever shares an assumption
        with `nid` or with one of those. What such a partner rests on is left out, because only the one assumption is
        shared.
        """
        empty: set[str] = set()
        base = {nid} | cls._reach(nid, rests)
        return (base | {p for n in base for p in peers.get(n, empty)}) - {nid}

    def supports_edges(self) -> list[tuple[str, str]]:
        """The pairs `(a, b)` where b rests directly on a, for programs that follow the steps themselves.

        A shared approximation is not among them. Such a program would follow it from partner to partner, and a doubt
        does not travel that far.
        """
        rests, _ = self._doubt_index()
        return sorted((a, b) for b, deps in rests.items() for a in deps)

    def in_doubt(self, nid: str) -> list[str]:
        """The nodes that `nid` rests on, and those that share an approximation with it or with one of them.

        This is not `stale_if` read backwards: a shared approximation counts here, and it makes nothing out of date.
        """
        return sorted(self._doubt_reach(nid, *self._doubt_index()))

    def knows(self, name: str) -> bool:
        """Whether the map says what this result rests on.

        `caveats_on` answers with an empty list in two cases: nothing is in doubt, or the name is not in the map. Ask
        this first, so that a misspelt name does not look like a good result.
        """
        return name in self.rests_on

    def caveats_on(self, name: str) -> list[dict]:
        """The warnings that belong beside every number in one result.

        A claim that turned out false is among them, although `open_questions` leaves it out. If "the surrogate
        approximates the reference" is false, the results from the surrogate get the warning, and those from the
        reference do not (see `bearers`).

        Parameters
        ----------
        name
            The result, as `rests_on` calls it.

        Returns
        -------
        list of dict
            One for each claim, sorted by status and then by claim. `rests_on` holds the nodes through which it got
            here, and `why` says what its status means. The list is empty if nothing is in doubt, and also if the name
            is not in the map, see `knows`.
        """
        return self._caveats_on(name, self._doubt_index())

    def _caveats_on(self, name: str, doubt: tuple[dict[str, set[str]], dict[str, set[str]]]) -> list[dict]:
        """The same as `caveats_on`. The maps of `_doubt_index` are given, so that all results can share them."""
        roots = self.rests_on.get(name)
        if roots is None:
            return []
        if isinstance(roots, str):
            # `from_dict` always stores a tuple. Somebody who fills `rests_on` by hand can put a text there, and
            # Python would go through it letter by letter. Nothing would match, and the result would look clean.
            raise BeliefError(
                f"rests_on[{name!r}] is the string {roots!r}, not a sequence "
                f"of node ids. A string iterates as characters, so no caveat "
                f"can ever match and this artefact would report clean. Use a "
                f"tuple: ({roots!r},)"
            )
        # What each node reaches is kept apart, so that the warning can say through which of them it came.
        reach = {r: {r} | self._doubt_reach(r, *doubt) for r in roots}
        out = []
        for c in self.claims:
            if not c.carries_caveat:
                continue
            via = sorted(r for r, seen in reach.items() if any(b in seen for b in bearers(c)))
            if not via:
                continue
            out.append(
                {
                    "artefact": name,
                    "rests_on": via,
                    "claim": str(c),
                    # The parts of the claim too, so that nobody has to take the sentence apart.
                    "subject": c.subject,
                    "predicate": c.predicate,
                    "object": c.object,
                    "status": c.status,
                    # Why anybody believes it.
                    "evidence": c.evidence,
                    # A fact nearby that is not evidence. It has a key of its own, so that nobody mixes them up.
                    "note": c.note,
                    "recomputed_from": c.tested_by,
                    "open_question": c.open_question,
                    "why": str(STATUSES[c.status]["meaning"]),
                }
            )
        return sorted(out, key=lambda d: (d["status"], d["claim"]))

    def all_caveats(self) -> list[dict]:
        """The warnings of every result, one result after the other."""
        doubt = self._doubt_index()
        return [d for name in sorted(self.rests_on) for d in self._caveats_on(name, doubt)]

    def contradictions(self) -> list[tuple[str, str, str, list[str]]]:
        """The claims that stand there under more than one status, as `(subject, predicate, object, statuses)`.

        That is allowed: a claim can be measured once and turn out false later, and both are worth keeping. The map
        does not say which of them counts now.
        """
        by_triple: dict[tuple[str, str, str], set[str]] = {}
        for c in self.claims:
            by_triple.setdefault((c.subject, c.predicate, c.object), set()).add(c.status)
        return [(s, p, o, sorted(st)) for (s, p, o), st in sorted(by_triple.items()) if len(st) > 1]

    def summary(self) -> dict:
        """How many nodes, claims, results, warnings and open questions there are, and how large the vocabulary is."""
        by_status: dict[str, int] = {}
        for c in self.claims:
            by_status[c.status] = by_status.get(c.status, 0) + 1
        caveats = self.all_caveats()
        return {
            "nodes": len(self.nodes),
            "claims": len(self.claims),
            "artefacts": len(self.rests_on),
            "recomputed": sum(1 for c in self.claims if c.recomputed),
            "by_status": dict(sorted(by_status.items())),
            "stale_pairs": len(self.stale_table()),
            "open_questions": len(self.open_questions()),
            # How many different claims warn somewhere. The line below counts every arrival: one claim can reach
            # several results.
            "caveats": len({d["claim"] for d in caveats}),
            "caveat_deliveries": len(caveats),
            # If nothing is declared to rest on anything, no warning can arrive. The zero above would look like good
            # news, so this says how many there are.
            "caveats_undeliverable": (sum(1 for c in self.claims if c.carries_caveat) if not self.rests_on else 0),
            "contradictory_triples": len(self.contradictions()),
            "vocabulary": {
                "predicates": len(PREDICATES),
                "statuses": len(STATUSES),
                "node_kinds": len(NODE_KINDS),
                "open_question_statuses": list(OPEN_QUESTION),
                "caveat_statuses": list(CARRIES_CAVEAT),
            },
        }

    def report(self) -> dict:
        """Everything that the map can answer, as one mapping that can be written as JSON."""
        return {
            "summary": self.summary(),
            "nodes": [{"id": n.id, "kind": n.kind, "label": n.label} for n in self.nodes.values()],
            "claims": [
                {
                    "claim": str(c),
                    "subject": c.subject,
                    "predicate": c.predicate,
                    "object": c.object,
                    "status": c.status,
                    "evidence": c.evidence,
                    "note": c.note,
                    "recomputed_from": c.tested_by,
                }
                for c in self.claims
            ],
            "rests_on": {k: list(v) for k, v in sorted(self.rests_on.items())},
            "open_questions": self.open_questions(),
            "caveats": self.all_caveats(),
            "contradictions": [
                {"subject": s, "predicate": p, "object": o, "statuses": st} for s, p, o, st in self.contradictions()
            ],
        }


def render(root: Path | str) -> str:
    """The text of `results/belief.json` for the project in the folder `root`."""
    g = BeliefGraph.from_project(root)
    return json.dumps(g.report(), indent=2) + "\n"


@command
def main(argv: list[str] | None = None) -> int:
    """Write `results/belief.json`, and print the warnings of every result and the open questions."""
    ap = argparse.ArgumentParser(prog="python -m claimcheck.belief", description=main.__doc__)
    ap.add_argument("root", type=Path, nargs="?", default=Path.cwd(), help="the folder of the project (default: here)")
    ap.add_argument(
        "out", type=Path, nargs="?", help="the file to write (default: results/belief.json in the project)"
    )
    ap.add_argument(
        "--owner-root",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="a folder with more projects, for claims with `defined_in` (can be repeated)",
    )
    a = ap.parse_intermixed_args(argv)
    out = a.out or a.root / "results/belief.json"
    g = BeliefGraph.from_project(a.root, owner_roots=tuple(a.owner_root))
    atomic_write_text(out, json.dumps(g.report(), indent=2) + "\n")
    for name in sorted(g.rests_on):
        rows = g.caveats_on(name)
        head = f"  {name} (rests on {', '.join(g.rests_on[name])})"
        print(f"{head}: {len(rows)} caveat(s)" if rows else f"{head}: nothing in doubt")
        for d in rows:
            print(f"      [{d['status']}] {d['claim']}")
            print(f"                {d['why']}")
            if d["recomputed_from"]:
                print(f"                recomputed from {d['recomputed_from']}")
            # Labelled, because a note reads like evidence and is none.
            if d["note"]:
                print(f"                note (not evidence): {d['note']}")
    for q in g.open_questions():
        print(f"  OPEN  [{q['status']}] {q['claim']}")
    s = g.summary()
    print(
        f"  {s['claims']} claim(s) over {s['nodes']} node(s), "
        f"{s['caveat_deliveries']} delivery(ies), "
        f"{s['open_questions']} open question(s) -> {out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
