"""Why was a run started, and what would have counted as success? The log of jobs, in a form that others can read.

Snakemake records what ran, and `claimcheck.grading` reads that. Three things are missing there: why somebody started
the run, what would have counted as success (said before the run, or it could not turn out wrong), and the verdict. If
a job went to a cluster without Snakemake, there is no record at all.

So a project can keep a log of its jobs, with one JSON object on each line, and name it under `[jobs]` in
`context.toml`. This module reads the log, and refuses it if an entry says more than it can show. Otherwise it writes
the log in PROV-O, the vocabulary of the W3C for who made what, and when:

    the job                        prov:Activity
    why it was started             dct:description
    who ran it                     prov:wasAssociatedWith
    what would count as success    prov:Plan, with the expected files under dct:requires
    the files that it wrote        prov:generated
    the verdict                    cc:verdict, one of the three words of `claimcheck.relate`
    a later job that replaces it   dct:isReplacedBy

Expected files belong to the plan, because `prov:generated` says that a file exists. A failed job would otherwise
publish files that are not on any disk.

Nothing here starts a job or asks a scheduler about one. The fields of an entry are listed under `[jobs]` in
`docs/REFERENCE.md`.

    python -m claimcheck.jobs my_project              # print the log as PROV-O; needs the extra `graph`
    python -m claimcheck.jobs my_project jobs.ttl     # write it to a file
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

from claimcheck._io import read_context
from claimcheck.emit import project_name
from claimcheck.exceptions import JobError
from claimcheck.namespace import BASE, NS, escaped, of_project
from claimcheck.relate import AGREES, STATUS

# rdflib comes with the extra `graph`. Reading a log works without it, so the functions that need it import it.
if TYPE_CHECKING:
    from rdflib import Graph, Literal, URIRef

__all__ = ["VERDICTS", "Job", "JobError", "JobLog", "build", "check_job", "render"]

#: The three verdicts of `claimcheck.relate`, and the word that each becomes in the graph of beliefs.
VERDICTS: dict[str, str] = dict(STATUS)

#: What no entry can go without, and what to do if it is missing.
_REQUIRED = {
    "id": "Give it a name that no other job has",
    "question": "Write down what the run was meant to find out",
}


@dataclass(frozen=True)
class Job:
    """One job: its question, what would count as success, and the verdict.

    Examples
    --------
    >>> job = Job("17", "does the pose hold?", expected=("a.csv", "b.csv"), verdict="refuted", generated=("a.csv",))
    >>> job.status
    'falsified'
    >>> job.missing
    ('b.csv',)
    """

    id: str
    question: str
    #: The files that the run was meant to write, as declared before it started.
    expected: tuple[str, ...] = ()
    #: The command that tells whether it was a success. With no command and no expected file, nothing can fail.
    check: str = ""
    #: One of `VERDICTS`, or empty if nobody has judged the job yet.
    verdict: str = ""
    #: The files that were found afterwards. Only these are published as written by the job.
    generated: tuple[str, ...] = ()
    #: When it ran, as text, and who ran it, such as the name of a cluster.
    started: str = ""
    ended: str = ""
    agent: str = ""
    #: The id of a later job that took its place.
    superseded_by: str = ""
    #: Remarks about the run. They are not a verdict.
    note: str = ""

    @property
    def adjudicable(self) -> bool:
        """Whether something was declared that could have gone wrong.

        A job without that has not failed, so it must not be counted with those that did.
        """
        return bool(self.expected or self.check)

    @property
    def status(self) -> str:
        """What the verdict makes of a claim: measured, falsified or untested. Empty without a verdict."""
        return VERDICTS.get(self.verdict, "")

    @property
    def missing(self) -> tuple[str, ...]:
        """The expected files that were not found afterwards."""
        return tuple(p for p in self.expected if p not in set(self.generated))


def check_job(j: Job) -> None:
    """Refuse an entry that says more than it can show.

    Raises
    ------
    JobError
        If the job has no id or no question, if its verdict is not one of `VERDICTS`, if it has a verdict although
        nothing could have failed, if it passed although expected files are missing, or if files were found and there
        is no verdict.
    """
    for k, advice in _REQUIRED.items():
        if not str(getattr(j, k, "")).strip():
            raise JobError(f"job {j.id or '<no id>'!r} has no {k!r}. {advice}")
    if j.verdict and j.verdict not in VERDICTS:
        raise JobError(
            f"job {j.id!r} carries verdict {j.verdict!r}; the vocabulary has "
            f"{len(VERDICTS)}: {', '.join(sorted(VERDICTS))}"
        )
    if j.verdict and not j.adjudicable:
        raise JobError(
            f"job {j.id!r} carries verdict {j.verdict!r} and declares neither "
            f"`expected` outputs nor a `check`, so no check on it could have "
            f"failed. Say what would have counted as success, or record no verdict"
        )
    if j.verdict == AGREES and j.missing:
        raise JobError(
            f"job {j.id!r} passed, and {len(j.missing)} of its "
            f"{len(j.expected)} declared outputs are not among the confirmed "
            f"ones: {', '.join(j.missing[:3])}. Add them to `generated` if they are there, or correct the verdict"
        )
    if j.generated and not j.verdict:
        # Somebody looked at the files, so they must have concluded something.
        raise JobError(
            f"job {j.id!r} confirms {len(j.generated)} output(s) present and records no verdict. Add a `verdict`"
        )


@dataclass
class JobLog:
    """All jobs of a project, in the order of the log.

    Examples
    --------
    >>> log = JobLog.from_lines(['{"id": "17", "question": "does the pose hold?"}'])
    >>> log.summary()["nothing_declared_to_check"]
    1
    """

    jobs: list[Job] = field(default_factory=list)
    #: Who ran the jobs that do not say it themselves.
    agent: str = ""
    #: The name of the log, as `context.toml` gives it.
    source: str = ""

    @classmethod
    def from_project(cls, root: Path | str) -> JobLog:
        """Read the log that `context.toml` names under `[jobs]`.

        Raises
        ------
        JobError
            If no log is declared, if the file is not there, or if one of its entries is refused. An empty answer would
            read as "nothing was run".
        """
        root = Path(root)
        ctx = read_context(root)
        spec = ctx.get("jobs")
        if not spec:
            raise JobError(
                f"{root / 'context.toml'} declares no [jobs] table. docs/REFERENCE.md shows how to write one"
            )
        rel = str(spec.get("records", "")).strip()
        if not rel:
            raise JobError("[jobs] declares no `records` file")
        path = root / rel
        if not path.is_file():
            raise JobError(f"[jobs] names {rel!r}, which does not exist at {path}. A missing log is not an empty one")
        return cls.from_lines(path.read_text().splitlines(), agent=str(spec.get("agent", "")), source=rel)

    @classmethod
    def from_lines(cls, lines: list[str], agent: str = "", source: str = "") -> JobLog:
        """Read a log from its lines, each with one JSON object. Blank lines do not count.

        Raises
        ------
        JobError
            If a line is not a JSON object, if `expected` or `generated` is not a list, if `check_job` refuses the
            entry, or if two entries have the same id.
        """
        log = cls(agent=agent, source=source)
        seen: dict[str, int] = {}
        for i, line in enumerate(lines, 1):
            if not line.strip():
                continue
            # If the program that writes the log is stopped, the last line can be cut off. That is the latest job, and
            # probably the one that people ask about, so do not skip it.
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as e:
                raise JobError(
                    f"{source or 'the job log'} line {i} is not JSON ({e}). A "
                    f"log written by an interrupted run ends this way, and the "
                    f"last line is the job you are most likely asking about"
                ) from e
            if not isinstance(raw, dict):
                raise JobError(
                    f"{source or 'the job log'} line {i} is not a JSON object with an `id` and a `question`"
                )
            # A key with a null in it says as much as no key.
            raw = {key: value for key, value in raw.items() if value is not None}
            for key in ("expected", "generated"):
                if not isinstance(raw.get(key) or [], list):
                    raise JobError(f"{source or 'the job log'} line {i}: `{key}` has to be a list of files")
            j = Job(
                id=str(raw.get("id", "")).strip(),
                question=str(raw.get("question", "")).strip(),
                expected=tuple(raw.get("expected") or ()),
                check=str(raw.get("check", "") or ""),
                verdict=str(raw.get("verdict", "") or ""),
                generated=tuple(raw.get("generated") or ()),
                started=str(raw.get("started", "") or ""),
                ended=str(raw.get("ended", "") or ""),
                agent=str(raw.get("agent", "") or agent),
                superseded_by=str(raw.get("superseded_by", "") or ""),
                note=str(raw.get("note", "") or ""),
            )
            check_job(j)
            # Two entries with one id can contradict each other, and nothing here can say which is right.
            if j.id in seen:
                raise JobError(
                    f"job {j.id!r} appears at line {seen[j.id]} and line {i}. "
                    f"Two records under one id cannot both be published, and "
                    f"picking the later one silently would hide a "
                    f"contradiction between them"
                )
            seen[j.id] = i
            log.jobs.append(j)
        return log

    def by_verdict(self) -> dict[str, list[Job]]:
        """The jobs under each verdict. Those without one are under "unadjudicated"."""
        out: dict[str, list[Job]] = {}
        for j in self.jobs:
            out.setdefault(j.verdict or "unadjudicated", []).append(j)
        return out

    def undeclared(self) -> list[Job]:
        """The jobs for which nobody said what would count as success. That is a gap in the log and not a failure."""
        return [j for j in self.jobs if not j.adjudicable]

    def summary(self) -> dict:
        """How many jobs there are of each kind, ready to be written as JSON."""
        by = self.by_verdict()
        return {
            "jobs": len(self.jobs),
            "by_verdict": {k: len(v) for k, v in sorted(by.items())},
            "adjudicable": sum(1 for j in self.jobs if j.adjudicable),
            # Kept apart from the failures, because nobody said what would count as one.
            "nothing_declared_to_check": len(self.undeclared()),
            "superseded": sum(1 for j in self.jobs if j.superseded_by),
            "questions_recorded": sum(1 for j in self.jobs if j.question),
            "verdict_statuses": dict(sorted(VERDICTS.items())),
        }

    def report(self) -> dict:
        """The summary, and all fields of every job, ready to be written as JSON."""
        return {
            "summary": self.summary(),
            "source": self.source,
            "jobs": [
                {
                    "id": j.id,
                    "question": j.question,
                    "expected": list(j.expected),
                    "check": j.check,
                    "verdict": j.verdict,
                    "status": j.status,
                    "generated": list(j.generated),
                    "missing": list(j.missing),
                    "adjudicable": j.adjudicable,
                    "started": j.started,
                    "ended": j.ended,
                    "agent": j.agent,
                    "superseded_by": j.superseded_by,
                    "note": j.note,
                }
                for j in self.jobs
            ],
        }


# ---- As PROV-O ----


def _time(value: str) -> Literal:
    """A time with its type, or plain text if it is not a time in the form of ISO 8601 with dashes in the date.

    rdflib can write a time with a type in another form: a date alone becomes midnight of that day.
    """
    from rdflib import Literal
    from rdflib.namespace import XSD

    try:
        datetime.fromisoformat(value)
    except ValueError:
        return Literal(value)
    has_dashes = value[4] == "-" and value[7] == "-"
    return Literal(value, datatype=XSD.dateTime) if has_dashes else Literal(value)


def _add_criterion(g: Graph, act: URIRef, j: Job, agent: URIRef | None) -> None:
    """Add what would count as success: a plan, and the association that links it to the job `act` and its agent."""
    from rdflib import Literal, URIRef
    from rdflib.namespace import DCTERMS, PROV, RDF, RDFS

    plan = URIRef(f"{act}/criterion")
    g.add((plan, RDF.type, PROV.Plan))
    g.add((plan, RDFS.label, Literal(f"acceptance criterion for {j.id}")))
    if j.check:
        g.add((plan, DCTERMS.description, Literal(j.check)))
    for path in j.expected:
        # Under dct:requires, because this is what the run was meant to write. It says nothing about the disk.
        g.add((plan, DCTERMS.requires, Literal(path)))
    assoc = URIRef(f"{act}/association")
    g.add((assoc, RDF.type, PROV.Association))
    g.add((assoc, PROV.hadPlan, plan))
    if agent is not None:
        g.add((assoc, PROV.agent, agent))
    g.add((act, PROV.qualifiedAssociation, assoc))


def build(root: Path | str) -> Graph:
    """The log of a project as a graph in PROV-O.

    Parameters
    ----------
    root
        The folder of the project.

    Returns
    -------
    rdflib.Graph
        The graph. The extra `graph` installs rdflib.

    Raises
    ------
    JobError
        If the log is missing, or if one of its entries is refused.
    ProjectError
        If the project has no name.
    """
    from rdflib import Graph, Literal, Namespace, URIRef
    from rdflib.namespace import DCTERMS, PROV, RDF, RDFS

    CC = Namespace(NS)
    log = JobLog.from_project(root)
    # Two projects can both have a job 1 and a `results/x.csv`, so the name of the project is part of their addresses.
    own = of_project(project_name(read_context(root)))

    g = Graph()
    for pfx, ns in (("prov", PROV), ("dct", DCTERMS), ("cc", CC)):
        g.bind(pfx, ns)

    agents: dict[str, URIRef] = {}
    for j in log.jobs:
        # The job itself, with its question where a catalogue looks for a description.
        act = URIRef(f"{own}job/{escaped(j.id)}")
        g.add((act, RDF.type, PROV.Activity))
        g.add((act, RDFS.label, Literal(j.id)))
        g.add((act, DCTERMS.description, Literal(j.question)))
        if j.started:
            g.add((act, PROV.startedAtTime, _time(j.started)))
        if j.ended:
            g.add((act, PROV.endedAtTime, _time(j.ended)))
        if j.note:
            g.add((act, RDFS.comment, Literal(j.note)))

        # Who ran it. Jobs of the same agent share one node, also those of other projects.
        agent = agents.get(j.agent)
        if j.agent:
            if agent is None:
                agent = agents[j.agent] = URIRef(f"{BASE}agent/{escaped(j.agent)}")
                g.add((agent, RDF.type, PROV.SoftwareAgent))
                g.add((agent, RDFS.label, Literal(j.agent)))
            g.add((act, PROV.wasAssociatedWith, agent))

        # What would count as success, if anybody said so. A job without a verdict needs this too: it says what the
        # job is for.
        if j.adjudicable:
            _add_criterion(g, act, j, agent)

        # Only the files that were found afterwards are published as written by the job.
        for path in j.generated:
            ent = URIRef(f"{own}entity/{escaped(path)}")
            g.add((ent, RDF.type, PROV.Entity))
            g.add((ent, RDFS.label, Literal(path)))
            g.add((ent, PROV.wasGeneratedBy, act))
            g.add((act, PROV.generated, ent))

        # What came out, and the job that took its place.
        if j.verdict:
            g.add((act, CC.verdict, Literal(j.verdict)))
            g.add((act, CC.status, Literal(j.status)))
        if j.superseded_by:
            g.add((act, DCTERMS.isReplacedBy, URIRef(f"{own}job/{escaped(j.superseded_by)}")))
    return g


def render(root: Path | str) -> str:
    """The graph as text in Turtle. `claimcheck.emit` calls the `render` of every format."""
    return str(build(root).serialize(format="turtle"))


def main(argv: list[str] | None = None) -> int:
    """The same as `python -m claimcheck.emit jobs`."""
    from claimcheck.emit import main as emit_main

    a = argv if argv is not None else sys.argv[1:]
    return emit_main(["jobs", *a])


if __name__ == "__main__":
    raise SystemExit(main())
