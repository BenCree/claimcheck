"""Answer the questions that the verdicts of the model answer leave open. This gives away the answer of tutorial 1.

Here claimcheck asks about each claim that was refuted or could not be decided, and about each assumption that no
claim tests. The questions are in results/proposals.json, and the answers go there too. The Snakefile one folder up
runs this.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from claimcheck import propose as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _fmt(by_id: dict[str, dict], cid: str) -> str:
    """What the data gave for one claim, with its 95% interval, as text, or "adjudicated" if it has no number."""
    r = by_id.get(cid) or {}
    est = r.get("estimate")
    lo, hi = r.get("ci_lo"), r.get("ci_hi")
    if isinstance(est, (int, float)) and isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
        return f"{est:.3f} [{lo:.3f}, {hi:.3f}]"
    if isinstance(est, (int, float)):
        return f"{est:.3f}"
    return "adjudicated"


def _build_answers(by_id: dict[str, dict]) -> dict[str, tuple[str, str]]:
    """The answer to each question and what the experiment costs. Only the numbers are read from the results."""
    d1 = _fmt(by_id, "D01_die_01_fair_felt")
    d4 = _fmt(by_id, "D04_die_04_fair_felt")
    b1 = _fmt(by_id, "B1_die_04_minus_die_01_mean_diff")
    b2 = _fmt(by_id, "B2_die_04_six_rate_fraction")
    b2b = _fmt(by_id, "B2b_die_04_six_rate_binomial_count")
    d7f = _fmt(by_id, "D07_die_07_fair_felt")
    p2 = _fmt(by_id, "P2_die_07_glass_minus_felt")
    ctl = _fmt(by_id, "CTL1_fair_die_01_vs_03_CONTROL")
    ci1 = _fmt(by_id, "CI1_die_04_pilot_10_sessions")
    ci2 = _fmt(by_id, "CI2_die_04_powered_60_sessions")
    ci4 = _fmt(by_id, "CI4_eight_of_eight_clopper_pearson")

    return {
        "Q_REFUTED_D04_die_04_fair_felt": (
            f"die_04 is loaded on felt (mean {d4}). New rolls confirm it: the excess over "
            f"fair die_01 in B1 ({b1}) and the six-rate in B2b ({b2b}). B2 ({b2}) is the six-rate of the same rolls.",
            "1 s CPU (60 sessions x 10 rolls)",
        ),
        "Q_REFUTED_P1_die_07_mixed_surfaces_pool_check": (
            "pool_check refuted pooling across felt and glass because protocol='surface' has "
            "2 distinct values, and because some sessions scatter much more than others. "
            f"Ran P2 on is_glass, revealing glass-minus-felt shift {p2}.",
            "1 s CPU (surface='both', 30 sessions/surface)",
        ),
        "Q_REFUTED_P2_die_07_glass_minus_felt": (
            f"die_07 looks fair on felt in D07 ({d7f}), which are other rolls, and is strongly loaded on glass "
            f"(glass minus felt = {p2}). Certify die_07 as surface-dependent biased.",
            "0 s (resolved by P2)",
        ),
        "Q_REFUTED_B1_die_04_minus_die_01_mean_diff": (
            f"Paired mean_diff on is_first_die ({b1}) cancels shared per-session table tilt "
            f"and isolates die_04's bias cleanly above zero (fair control CTL1 = {ctl}).",
            "0 s (resolved by B1)",
        ),
        "Q_REFUTED_B2_die_04_six_rate_fraction": (
            f"Session-clustered six-rate {b2} excludes 1/6 (0.167), so die_04 is weighted toward face 6. "
            "B2b tests that on new rolls.",
            "0 s (resolved by B2)",
        ),
        "Q_REFUTED_B2b_die_04_six_rate_binomial_count": (
            f"Exact Clopper-Pearson six-rate across 180 single-roll sessions is {b2b}, "
            "excluding 1/6 with exact two-sided binomial p against p_null = 0.166667.",
            "0 s (resolved by B2b)",
        ),
        "Q_UNVERIFIABLE_CI1_die_04_pilot_10_sessions": (
            f"Default 10-session pilot (100 rolls) gives {ci1}, straddling 3.60; scaling up "
            f"to 60 sessions in CI2 ({ci2}) or pairing with die_01 in B1 ({b1}) resolves it.",
            "1 s CPU (60 sessions or paired roll)",
        ),
        "Q_UNVERIFIABLE_CI4_eight_of_eight_clopper_pearson": (
            f"Exact Clopper-Pearson on 8/8 is {ci4}, honestly refusing [0.75, 1.0] where "
            "percentile bootstrap collapses to [1.0, 1.0]. Collect >=13/13 sessions to resolve.",
            "1 s CPU (>=13 sessions)",
        ),
        "Q_BELIEF_1_ten_dice_set_depends_on_table_tilt_calibration": (
            "The tilt drops out in two ways. Sessions lean in opposite pairs, so it cancels in the mean of 60 "
            f"sessions: die_01 has {d1} in D01 (agrees with 3.5). Dice rolled together share it, so it cancels in "
            f"their difference: CTL1 gives {ctl} (agrees with 0.0).",
            "0 s (verified by D01 and CTL1)",
        ),
    }


def main() -> None:
    """Write the answers down and build the dashboard again."""
    claims_doc = json.loads((ROOT / "results" / "claims.json").read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in claims_doc.get("relationships", [])}
    answers = _build_answers(by_id)

    doc = P.refresh_questions(ROOT)
    for q in doc["questions"]:
        qid = q["id"]
        if qid in answers:
            exp, cost = answers[qid]
        else:
            # A question that is not in the list above gets the experiment that claimcheck suggests.
            sugg = q.get("suggested_experiment", "verified by follow-up claim")
            exp = f"Addressed in the worked solution: {sugg}"
            cost = "1 s CPU"
        P.record_answer(
            ROOT,
            qid,
            exp,
            expected_cost=cost,
            answered_by="model_answer",
            rebuild_dashboard=False,
        )
    from claimcheck import dashboard as D

    D.build(ROOT)


if __name__ == "__main__":
    main()
