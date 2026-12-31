"""The words that a `[belief]` table may use: 7 statuses, 13 predicates and 7 kinds of node.

A belief is a sentence such as `docked_pose approximates crystal_pose`, with a status that says how well it is
supported. `claimcheck.belief` refuses every word that is not in these lists, so a typo is an error and not a new word.

Each predicate answers two questions, and they are not the same question:

- `stale`: one end changes. Does the other end have to be computed again?
- `doubt`: the sentence is refuted, or nobody has tested it. Whose numbers need a warning?

For twelve of the thirteen the two answers agree. The exception is `shares_approximation_with`. If two methods make the
same assumption and one of them changes, the other does not have to be computed again. But if the assumption is wrong,
it is wrong for both.

`None` in the first column and `NOWHERE` in the second are answers too. That is why this is a table and not an
ontology, where a rule that is missing says nothing at all.
"""

from __future__ import annotations

__all__ = [
    "BOTH_WAYS",
    "CARRIES_CAVEAT",
    "DISAGREE",
    "DOUBT_KINDS",
    "EVIDENCE_REQUIRED",
    "NODE_KINDS",
    "NOWHERE",
    "OPEN_QUESTION",
    "PREDICATES",
    "PROPAGATES_STALENESS",
    "STATUSES",
    "TO_OBJECT",
    "TO_SUBJECT",
]

# --------------------------------------------------------------------- doubt

# These say which end of a sentence gets the warning when the sentence is in doubt, and whether a doubt about one end
# counts for the other end too.
#
# If one end rests on the other, only that end gets the warning. When `surrogate approximates reference` is refuted,
# that is bad news about the surrogate. The reference is fine, and so is everything else that was compared with it.
TO_SUBJECT = "to_subject"  #: the subject rests on the object, so it gets the warning and the object's doubts
TO_OBJECT = "to_object"  #: the object rests on the subject, so it gets the warning and the subject's doubts
BOTH_WAYS = "both_ways"  #: both ends get the warning, and each gets the doubts about the other
NOWHERE = "nowhere"  #: both ends get the warning, and it goes no further

#: All of them. `belief.check_claim` refuses a predicate with anything else in this column, so whoever adds a predicate
#: has to decide.
DOUBT_KINDS: tuple[str, ...] = (TO_SUBJECT, TO_OBJECT, BOTH_WAYS, NOWHERE)


# ---------------------------------------------------------------- statuses

#: How well a sentence is supported.
#:
#:   evidence_required   it is refused if it comes without evidence
#:   open_question       somebody still has to do an experiment
#:   carries_caveat      every number that rests on it needs a warning
#:
#: The last two differ for one status. After `falsified` there is nothing left to do, because the answer is known. But
#: whoever reads a number that rests on a refuted method has to hear about it.
STATUSES: dict[str, dict] = {
    "measured": dict(
        evidence_required=True,
        open_question=False,
        carries_caveat=False,
        meaning="we measured it here, and the evidence says where",
    ),
    "published": dict(
        evidence_required=True,
        open_question=False,
        carries_caveat=False,
        meaning="someone else measured it; the evidence is a citation",
    ),
    "by_construction": dict(
        evidence_required=False,
        open_question=False,
        carries_caveat=False,
        meaning="true by how the thing is built — a definition, NOT evidence. "
        "It requires none, raises no open question and carries no "
        "caveat: counting an analytic statement as support would "
        "inflate every confidence downstream of it.",
    ),
    "assumed": dict(
        evidence_required=False,
        open_question=True,
        carries_caveat=True,
        meaning="taken as true, never tested",
    ),
    "contested": dict(
        evidence_required=True,
        open_question=True,
        carries_caveat=True,
        meaning="evidence exists on both sides",
    ),
    "falsified": dict(
        evidence_required=True,
        open_question=False,
        carries_caveat=True,
        meaning="tested and found to be false",
    ),
    "untested": dict(
        evidence_required=False,
        open_question=True,
        carries_caveat=True,
        # A claim also gets this status if its verdict is `unverifiable`.
        meaning="not tested, or the test could not tell",
    ),
}

# These three are taken from the table, so they always fit it.

#: The statuses that leave an experiment to do.
OPEN_QUESTION: tuple[str, ...] = tuple(k for k, v in STATUSES.items() if v["open_question"])

#: The statuses that put a warning beside every number that rests on them.
CARRIES_CAVEAT: tuple[str, ...] = tuple(k for k, v in STATUSES.items() if v["carries_caveat"])

#: The statuses that need evidence.
EVIDENCE_REQUIRED: tuple[str, ...] = tuple(k for k, v in STATUSES.items() if v["evidence_required"])


# --------------------------------------------------------------- node kinds

#: What a node can be. The kind is shown on the page and in the graph. It makes no difference to what has to be
#: computed again, or to where a warning goes.
NODE_KINDS: tuple[str, ...] = (
    "method",  #: something that computes a number
    "reference",  #: something a method is judged against
    "parameter",  #: a chosen value the numbers depend on
    "condition",  #: a state of the world the numbers assume
    "quantity",  #: a physical quantity, however it is obtained
    "representation",  #: a way of encoding the object of study
    "strategy",  #: a plan for spending a budget
)


# --------------------------------------------------------------- predicates

#: The predicates. The note above each one gives the reason for its `doubt`.
#:
#:   stale     "backward": when the object changes, the subject has to be computed again
#:             "forward": when the subject changes, the object has to be computed again
#:             None: a change on one side is nothing to the other
#:   doubt     one of `DOUBT_KINDS`
#:   meaning   the predicate in words, as the list of open questions shows it
PREDICATES: dict[str, dict] = {
    # A bad approximation says something about the stand-in, and nothing about the physics that it stands in for.
    "approximates": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject is a cheaper or rougher stand-in for object's physics",
    ),
    # The question is whether the cheap method will do. The expensive one is not in question.
    "is_cheaper_surrogate_for": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject is run instead of object to save time",
    ),
    # The subject learned from the object's numbers. If those are doubtful, so is everything it learned.
    "is_distilled_from": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject learns object's labels and cannot exceed it",
    ),
    # The subject is computed from the object, so a doubt about the object is a doubt about the subject.
    "depends_on": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject's value changes if object changes",
    ),
    # The only one that points the other way. The object means nothing unless the subject holds, so the object needs
    # the warning.
    "is_precondition_of": dict(
        stale="forward",
        doubt=TO_OBJECT,
        meaning="object is meaningless unless subject holds first",
    ),
    # The subject is what is being tested, and the object is the yardstick.
    "is_validated_against": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject's correctness is judged by comparing it to object",
    ),
    # If the rescue fails, that says something about the rescuer, and nothing about the method it was meant to correct.
    "rescues_ranking_errors_of": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject recovers items object ranks wrongly",
    ),
    # Again the subject is what is being tested, and the object is the yardstick.
    "preserves_ordering_of": dict(
        stale="backward",
        doubt=TO_SUBJECT,
        meaning="subject reproduces object's ordering",
    ),
    # Neither is computed from the other, but if the assumption is wrong, both are wrong. This goes one step and no
    # further: `a` and `b` can share one assumption and `b` and `c` another, and then `a` and `c` share nothing.
    "shares_approximation_with": dict(
        stale=None,
        doubt=BOTH_WAYS,
        meaning="both make the same assumption, so agreement between them is NOT independent evidence",
    ),
    # Doubts about the old method are often the reason for the new one, so the new one does not take them over. And a
    # better method does not make the old numbers wrong. The W3C standard PROV-CONSTRAINTS has no rule that would pass
    # them on either.
    "supersedes": dict(
        stale=None,
        doubt=NOWHERE,
        meaning="subject replaces object. Records that a replacement happened; "
        "it does not by itself make anything out of date.",
    ),
    # The subject is void if the object holds, and nothing here says whether it does. A warning that is passed on could
    # be wrong.
    "is_invalidated_by": dict(
        stale=None,
        doubt=NOWHERE,
        meaning="subject's conclusions are void when object holds",
    ),
    # This says which of two errors is larger. Neither end rests on the other.
    "dominates_error_of": dict(
        stale=None,
        doubt=NOWHERE,
        meaning="subject contributes more error than object",
    ),
    # This compares how much two things change a ranking. Neither end rests on the other here either.
    "displaces_ranking_more_than": dict(
        stale=None,
        doubt=NOWHERE,
        meaning="subject reorders the shortlist more than object",
    ),
}

#: The predicates that make something stale, also taken from the table.
PROPAGATES_STALENESS: tuple[str, ...] = tuple(k for k, v in PREDICATES.items() if v["stale"] is not None)


def _columns_agree(v: dict) -> bool:
    """Whether `stale` and `doubt` of a predicate name the same end, or neither names one."""
    return (
        (v["doubt"] == TO_SUBJECT and v["stale"] == "backward")
        or (v["doubt"] == TO_OBJECT and v["stale"] == "forward")
        or (v["doubt"] == NOWHERE and v["stale"] is None)
    )


#: The predicates where the two columns differ. There is one, and because of it the table needs both columns.
DISAGREE: tuple[str, ...] = tuple(k for k, v in PREDICATES.items() if not _columns_agree(v))
