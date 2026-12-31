"""Two rules of the EVI vocabulary, written out so that a refutation can travel through the graph.

    python -m claimcheck.emit evi <project-dir> [<out.ttl>]
    python -m claimcheck.evi [<out.ttl>]

`claimcheck.graph` writes facts as triples (subject, predicate, object). It says what rests on what with two verbs of
EVI, the Evidence Graph Ontology: `evi:supports` and `evi:directlyChallenges`. A reasoner, which is a program that
draws conclusions from such facts, follows them with two rules:

    evi:supports              a  owl:TransitiveProperty .
    evi:indirectlyChallenges  owl:propertyChainAxiom ( evi:directlyChallenges evi:supports ) .

In words: if a supports b and b supports c, then a supports c. And whatever challenges a also challenges everything
that a supports.

The rules are EVI's and not ours. The graph imports EVI, so a reasoner that follows imports has them already. This file
is for one that does not, for example without a network, and for people who want to see the rules. `EVI_VERSION` says
which version they were read from. If EVI changes them, this file has to follow.

They are not part of the graph itself. The second rule needs a list, and in RDF a list is made of nodes without names.
Such a node gets a new label in every run, and then two graphs of one project cannot be compared triple by triple.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from claimcheck._io import atomic_write_text, command
from claimcheck.emit import needs

with needs("graph", __name__):
    from rdflib import BNode, Graph, Literal, Namespace, URIRef
    from rdflib.collection import Collection
    from rdflib.namespace import OWL, RDF, RDFS

__all__ = ["CHAIN", "EVI", "EVI_ONTOLOGY", "EVI_VERSION", "TRANSITIVE", "axioms", "render"]

#: The vocabulary, and the version that the two rules were read from.
EVI = Namespace("https://w3id.org/EVI#")
EVI_ONTOLOGY = URIRef("https://w3id.org/EVI")
EVI_VERSION = "1.6"

#: The verbs of the second rule. Their order matters: something challenges a, and then a supports b.
CHAIN: tuple[URIRef, ...] = (EVI.directlyChallenges, EVI.supports)

#: The verb that goes on from step to step. Without this rule a refutation would stop after one step.
TRANSITIVE: URIRef = EVI.supports


def axioms() -> Graph:
    """The two rules as a graph, with a comment that says whose they are."""
    g = Graph()
    g.bind("evi", EVI)
    g.bind("owl", OWL)

    # If a supports b and b supports c, then a supports c.
    g.add((TRANSITIVE, RDF.type, OWL.ObjectProperty))
    g.add((TRANSITIVE, RDF.type, OWL.TransitiveProperty))

    # Whatever challenges a also challenges everything that a supports.
    g.add((EVI.indirectlyChallenges, RDF.type, OWL.ObjectProperty))
    lst = BNode()
    Collection(g, lst, list(CHAIN))
    g.add((EVI.indirectlyChallenges, OWL.propertyChainAxiom, lst))

    g.add(
        (
            EVI_ONTOLOGY,
            RDFS.comment,
            Literal(
                f"Two axioms of EVI {EVI_VERSION} restated verbatim so that a graph "
                f"emitted by claimcheck propagates a refutation under a reasoner that "
                f"does not resolve {EVI_ONTOLOGY}. Nothing here is claimcheck's own; "
                f"see claimcheck/evi.py."
            ),
        )
    )
    return g


def render(root: Path | str) -> str:
    """The two rules as text. They are the same for every project, so `root` is not used.

    It is there because `claimcheck.emit` calls every format with the folder of a project.
    """
    del root
    return axioms().serialize(format="turtle")


@command
def main(argv: list[str] | None = None) -> int:
    """Write the rules to a file, or print them if no file is named."""
    ap = argparse.ArgumentParser(prog="python -m claimcheck.evi", description=main.__doc__)
    ap.add_argument("out", type=Path, nargs="?", help="the file to write (default: print them)")
    a = ap.parse_args(argv)
    text = render(Path.cwd())
    if a.out:
        atomic_write_text(a.out, text)
        print(f"  {a.out}  —  EVI {EVI_VERSION}, {len(axioms())} triples")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
