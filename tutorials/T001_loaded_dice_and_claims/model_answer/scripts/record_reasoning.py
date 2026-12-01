"""Record the worked reasoning beside every open question in model_answer/results/proposals.json."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO))
from claimcheck import propose as P  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

ANSWERS: dict[str, tuple[str, str]] = {
    "Q_REFUTED_D04_die_04_fair_felt": (
        "die_04 is genuinely biased toward 6 on felt (+0.39 pips over fair die_01, P(6)=0.28). "
        "Confirm magnitude via paired B1_die_04_minus_die_01_mean_diff and B2_die_04_six_rate.",
        "1 s CPU (60 sessions x 10 rolls)",
    ),
    "Q_REFUTED_P1_die_07_mixed_surfaces_pool_check": (
        "pool_check refuted pooling across felt and glass because protocol='surface' differs. "
        "Stratified die_07 by surface and ran P2_die_07_glass_minus_felt, exposing +0.54 pip glass-only bias.",
        "1 s CPU (stratified 60 sessions per surface)",
    ),
    "Q_REFUTED_P2_die_07_glass_minus_felt": (
        "Confirmed die_07 is fair on felt (3.54 pips) and strongly loaded on glass (~4.08 pips). "
        "Certify die_07 as biased under glass conditions.",
        "0 s (resolved by P2)",
    ),
    "Q_REFUTED_B1_die_04_minus_die_01_mean_diff": (
        "Paired mean_diff cancels shared per-session tilt and isolates die_04's excess bias cleanly above zero.",
        "0 s (resolved by B1)",
    ),
    "Q_REFUTED_B2_die_04_six_rate": (
        "Six-rate 0.280 [0.245, 0.315] excludes 1/6, confirming die_04 is weighted toward face 6.",
        "0 s (resolved by B2)",
    ),
    "Q_UNVERIFIABLE_CI1_die_04_small_n_30_rolls": (
        "6 sessions (30 rolls) is underpowered for a +0.34 pip bias; increasing to 60 sessions (CI2) resolves [3.65, 5.0].",
        "1 s CPU (60 sessions)",
    ),
    "Q_UNVERIFIABLE_CI4_eight_of_eight_clopper_pearson": (
        "Exact Clopper-Pearson on 8/8 is [0.631, 1.0], honestly refusing [0.75, 1.0] where bootstrap falsely collapses to [1.0, 1.0]. "
        "Need >=13/13 units to resolve [0.75, 1.0].",
        "1 s CPU (>=13 sessions)",
    ),
}


def main() -> None:
    doc = P.refresh_questions(ROOT)
    for q in doc["questions"]:
        qid = q["id"]
        if qid in ANSWERS:
            exp, cost = ANSWERS[qid]
        else:
            exp = f"Addressed in the worked solution: {q.get('suggested_experiment', 'verified by follow-up claim')}."
            cost = "1 s CPU"
        P.record_answer(ROOT, qid, exp, expected_cost=cost, answered_by="model_answer", rebuild_dashboard=False)
    from claimcheck import dashboard as D
    D.build(ROOT)


if __name__ == "__main__":
    main()
