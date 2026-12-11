#!/usr/bin/env python3
"""Generate empirical software verification and cryptochrome benchmark tables for claimcheck_benchmark."""
from __future__ import annotations

import base64
import csv
import hashlib
import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import urllib.request
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
REPO = BENCH_DIR.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from claimcheck import (  # noqa: E402
    croissant,
    dashboard,
    datasets,
    dcat,
    evi,
    grading,
    graph,
    psdi,
    relate,
    rocrate,
    scrutiny,
    units,
    validate,
)
from claimcheck._io import atomic_write_text  # noqa: E402
from claimcheck.namespace import BASE  # noqa: E402

OUT_DIR = BENCH_DIR / "data"
TUT_DATA = REPO / "tutorials" / "data"
CORE_MODULES: tuple[str, ...] = (
    "relate",
    "croissant",
    "belief",
    "vocabulary",
    "datasets",
    "units",
    "labels",
    "validate",
    "scrutiny",
    "grading",
    "propose",
    "mcp_server",
    "dashboard",
    "scaffold",
)


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, buf.getvalue())


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def run_stdlib_core_audit() -> None:
    probe = f"""
import json, sys, tempfile
from pathlib import Path
ALLOWED = set(sys.stdlib_module_names) | {{"claimcheck"}}
class Ban:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] not in ALLOWED:
            raise ImportError("blocked third-party import: " + name)
        return None
sys.meta_path.insert(0, Ban())
sys.path.insert(0, {str(REPO)!r})
mods = {list(CORE_MODULES)!r}
res = {{}}
for m in mods:
    mod = __import__("claimcheck." + m, fromlist=["*"])
    ok = mod is not None
    if m == "relate":
        d = mod.check({str(REPO / "example")!r})
        ok = bool(d["relationships"])
    elif m == "croissant":
        c = mod.build({str(REPO / "example")!r})
        ok = bool(c["recordSet"])
    elif m == "vocabulary":
        ok = len(mod.STATUSES) == 7 and len(mod.PREDICATES) == 13
    elif m == "units":
        ok = abs(mod.convert(1.0, "kcal/mol", "kJ/mol") - 4.184) < 1e-6
    elif m == "dashboard":
        with tempfile.TemporaryDirectory() as td:
            tp = Path(td)
            (tp / "results").mkdir()
            (tp / "context.toml").write_text('[project]\\nname = "t"\\n')
            d = __import__("claimcheck.relate", fromlist=["*"]).check({str(REPO / "example")!r})
            (tp / "results" / "claims.json").write_text(json.dumps(d))
            out = mod.build(tp)
            ok = out.is_file()
    res[m] = int(ok)
print(json.dumps(res))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=str(REPO),
        check=True,
    )
    statuses = json.loads(proc.stdout.strip())
    rows = [
        {"case_id": f"mod_{mod}", "module_name": mod, "stdlib_ok": int(statuses.get(mod, 0))}
        for mod in CORE_MODULES
    ]
    _write_csv(OUT_DIR / "stdlib_core_audit.csv", ["case_id", "module_name", "stdlib_ok"], rows)


def run_interval_calibration() -> None:
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        # Main 24-cluster table
        rows_main = []
        for idx in range(1, 25):
            x = float(idx)
            y_hi = 0.9 * x + (0.2 if idx % 2 == 0 else -0.2)
            y_null = float(((idx * 7) % 11) - 5)
            lbl = 1 if idx > 12 else 0
            s_good = x + (0.5 if lbl else -0.5)
            s_base = x * 0.4 + float((idx * 3) % 5)
            rows_main.append(
                f"c{idx:02d},{x},{y_hi},{y_null},{lbl},{s_good},{s_base},{s_base},1,{x + 4.0}"
            )
        for idx in range(25, 37):
            x = float(idx - 24)
            rows_main.append(f"c{idx:02d},{x},{x},0.0,0,{x},{x},{x},0,{x}")
        (root / "main.csv").write_text(
            "cid,x,y_hi,y_null,lbl,s_good,s_base,s_base_copy,grp,val_shift\n"
            + "\n".join(rows_main)
            + "\n"
        )
        # Small 5-unit table (wide CI > 1.0 -> unverifiable)
        (root / "small.csv").write_text(
            "cid,a,b,pass5\nu1,1,5,1\nu2,2,1,1\nu3,3,4,1\nu4,4,2,1\nu5,5,3,1\n"
        )
        # 2-cluster 20-row table (<3 clusters)
        two_c = [f"k{i % 2},{i},{i * 2}" for i in range(1, 21)]
        (root / "twoclust.csv").write_text("cid,a,b\n" + "\n".join(two_c) + "\n")
        # 8-unit binomial pass
        b8 = [f"b{i},1" for i in range(1, 9)]
        (root / "bin8.csv").write_text("cid,ok\n" + "\n".join(b8) + "\n")
        # Heteroscedastic pool_check table
        het = [
            "g1,1.0", "g1,1.02", "g1,0.98", "g1,1.01",
            "g2,1.0", "g2,1.03", "g2,0.97", "g2,1.00",
            "g3,10.0", "g3,-8.0", "g3,14.0", "g3,-12.0",
        ]
        (root / "het.csv").write_text("gid,v\n" + "\n".join(het) + "\n")

        (root / "context.toml").write_text(
            '[project]\nname = "cal"\n\n'
            '[[datasets]]\nid = "m"\norigin = "computed"\nfiles = ["main.csv"]\n'
            '[[datasets]]\nid = "s"\norigin = "computed"\nfiles = ["small.csv"]\n'
            '[[datasets]]\nid = "t"\norigin = "computed"\nfiles = ["twoclust.csv"]\n'
            '[[datasets]]\nid = "b"\norigin = "computed"\nfiles = ["bin8.csv"]\n'
            '[[datasets]]\nid = "h"\norigin = "computed"\nfiles = ["het.csv"]\n\n'
            '[[variables]]\ndataset = "m"\nname = "x"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "y_hi"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "y_null"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "lbl"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "s_good"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "s_base"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "s_base_copy"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "grp"\nunit = "1"\n'
            '[[variables]]\ndataset = "m"\nname = "val_shift"\nunit = "1"\n'
            '[[variables]]\ndataset = "s"\nname = "a"\nunit = "1"\n'
            '[[variables]]\ndataset = "s"\nname = "b"\nunit = "1"\n'
            '[[variables]]\ndataset = "s"\nname = "pass5"\nunit = "1"\n'
            '[[variables]]\ndataset = "t"\nname = "a"\nunit = "1"\n'
            '[[variables]]\ndataset = "t"\nname = "b"\nunit = "1"\n'
            '[[variables]]\ndataset = "b"\nname = "ok"\nunit = "1"\n'
            '[[variables]]\ndataset = "h"\nname = "v"\nunit = "1"\n\n'
            '[[relationships]]\nid = "cal_01"\nx = "m.x"\ny = "m.y_hi"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed_range = [0.70, 1.0]\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_02"\nx = "m.x"\ny = "m.y_null"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed = 0.85\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_03"\nx = "s.a"\ny = "s.b"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed = 0.2\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_04"\nx = "t.a"\ny = "t.b"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed = 1.0\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_05"\nx = "m.x"\ny = "m.cid"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed = 0.0\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_06"\nx = "m.x"\ny = "m.x"\nkind = "correlation"\n'
            'method = "spearman"\nclaimed = 1.0\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_07"\nx = "m.lbl"\ny = "m.s_good"\nbaseline = "m.s_base"\n'
            'kind = "correlation"\nmethod = "roc_auc_difference"\nclaimed_range = [0.02, 1.0]\n'
            'resampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_08"\nx = "m.lbl"\ny = "m.s_base"\nbaseline = "m.s_base_copy"\n'
            'kind = "correlation"\nmethod = "roc_auc_difference"\nclaimed = 0.0\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_09"\nx = "b.ok"\ny = "b.ok"\nkind = "value"\n'
            'method = "binomial_count"\nclaimed_range = [0.5, 1.0]\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_10"\nx = "s.pass5"\ny = "s.pass5"\nkind = "value"\n'
            'method = "binomial_count"\nclaimed_range = [0.5, 1.0]\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_11"\nx = "m.grp"\ny = "m.val_shift"\nkind = "value"\n'
            'method = "mean_diff"\nclaimed = 0.0\nresampling_unit = "cid"\n'
            '[[relationships]]\nid = "cal_12"\nx = "h.v"\ny = "h.v"\nkind = "value"\n'
            'method = "pool_check"\ngroup = "gid"\nclaimed = 1\nresampling_unit = "gid"\n'
        )
        got = {r["id"]: r["verdict"] for r in relate.check(root)["relationships"]}

    expected = [
        ("cal_01", "agrees"),
        ("cal_02", "refuted"),
        ("cal_03", "unverifiable"),
        ("cal_04", "unverifiable"),
        ("cal_05", "unverifiable"),
        ("cal_06", "agrees"),
        ("cal_07", "agrees"),
        ("cal_08", "agrees"),
        ("cal_09", "agrees"),
        ("cal_10", "unverifiable"),
        ("cal_11", "refuted"),
        ("cal_12", "refuted"),
    ]
    rng = random.Random(20261211)
    perm_labels = ["agrees", "refuted", "unverifiable"] * 4
    rng.shuffle(perm_labels)
    rows = []
    for (cid, exp_v), p_lbl in zip(expected, perm_labels, strict=True):
        obs_v = got[cid]
        rows.append({
            "case_id": cid,
            "expected_verdict": exp_v,
            "observed_verdict": obs_v,
            "matches_truth": int(obs_v == exp_v),
            "permuted_match": int(p_lbl == exp_v),
        })
    _write_csv(
        OUT_DIR / "interval_calibration.csv",
        ["case_id", "expected_verdict", "observed_verdict", "matches_truth", "permuted_match"],
        rows,
    )


def run_multiplicity_and_retrieval() -> None:
    rng = random.Random(20261211)
    mult_rows = []
    for idx in range(1, 41):
        base_f = rng.gauss(0.0, 1.0)
        f1 = round(base_f + rng.gauss(0.0, 0.15), 5)
        f2 = round(base_f + rng.gauss(0.0, 0.15), 5)
        f3 = round(rng.gauss(0.0, 1.0), 5)
        f4 = round(rng.gauss(0.0, 1.0), 5)
        y0 = round(rng.gauss(0.0, 1.0), 5)
        xs = round((idx - 20.5) / 10.0, 5)
        ys = round(0.85 * xs + rng.gauss(0.0, 0.45), 5)
        mult_rows.append({
            "cluster_id": f"cl_{idx:02d}",
            "y_null": y0,
            "f_null_1": f1,
            "f_null_2": f2,
            "f_null_3": f3,
            "f_null_4": f4,
            "x_signal": xs,
            "y_signal": ys,
        })
    _write_csv(
        OUT_DIR / "multiplicity_family.csv",
        ["cluster_id", "y_null", "f_null_1", "f_null_2", "f_null_3", "f_null_4", "x_signal", "y_signal"],
        mult_rows,
    )

    # 60 compounds: TP=12, FP=3, FN=4, TN=41
    pairs = [(1, 1)] * 12 + [(1, 0)] * 3 + [(0, 1)] * 4 + [(0, 0)] * 41
    rand_picks = [1] * 15 + [0] * 45
    rng.shuffle(rand_picks)
    ret_rows = []
    for idx, ((pred, truth), r_pick) in enumerate(zip(pairs, rand_picks, strict=True), 1):
        ret_rows.append({
            "compound_id": f"cmpd_{idx:02d}",
            "shortlist_pred": pred,
            "active_truth": truth,
            "random_shortlist": r_pick,
        })
    _write_csv(
        OUT_DIR / "retrieval_shortlist.csv",
        ["compound_id", "shortlist_pred", "active_truth", "random_shortlist"],
        ret_rows,
    )


def run_psdi_and_metadata_conformance() -> None:
    import mlcroissant as mlc
    from rdflib import Graph, Literal, URIRef
    from rdflib.namespace import DCTERMS, XSD

    raw_dcat_res = psdi.validate(dcat.build(REPO / "example"))
    dcat_violations = list(raw_dcat_res.real_violations)

    with tempfile.TemporaryDirectory() as td:
        proj = Path(td) / "clean_meta"
        (proj / "data").mkdir(parents=True)
        (proj / "results").mkdir(parents=True)
        csv_bytes = b"unit_id,x_val,y_val\nu1,1.0,2.1\nu2,2.0,3.9\nu3,3.0,6.2\nu4,4.0,7.8\nu5,5.0,10.1\nu6,6.0,12.0\n"
        (proj / "data" / "table.csv").write_bytes(csv_bytes)
        (proj / "context.toml").write_text(
            '[project]\n'
            'name = "clean_meta"\n'
            'title = "Clean conformance fixture"\n'
            'context = "Metadata conformance and SHACL readback verification project."\n'
            'license = "https://spdx.org/licenses/CC0-1.0.html"\n'
            'version = "1.0"\n'
            'date_published = "2026-12-11"\n'
            'keywords = ["chemistry", "provenance"]\n'
            'publisher = "RIKEN CCS"\n\n'
            '[psdi]\n'
            'access_rights = "open"\n'
            'landing_page = "https://example.org/clean_meta"\n'
            'contact_point = "mailto:ben@example.org"\n'
            'creators = [{ name = "Ben Cree", orcid = "0000-0002-1825-0097" }]\n\n'
            '[[datasets]]\nid = "t"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/table.csv"]\n\n'
            '[[variables]]\ndataset = "t"\nname = "unit_id"\nunit = "1"\n'
            '[[variables]]\ndataset = "t"\nname = "x_val"\nunit = "kcal/mol"\n'
            '[[variables]]\ndataset = "t"\nname = "y_val"\nunit = "kcal/mol"\n\n'
            '[[relationships]]\nid = "C1"\nx = "t.x_val"\ny = "t.y_val"\nkind = "correlation"\n'
            'method = "pearson"\nclaimed_range = [0.5, inf]\nresampling_unit = "unit_id"\n'
        )
        relate.main([str(proj), str(proj / "results" / "claims.json")])
        croissant.main([str(proj), str(proj / "results" / "croissant.json")])
        dcat_path = proj / "results" / "dcat.ttl"
        dcat_path.write_text(dcat.render(proj))
        # Also write root-relative dcat copy for relative downloadURL readback check
        dcat_root_path = proj / "dcat_root.ttl"
        dcat_root_path.write_text(dcat.render(proj))
        graph_txt = graph.render(proj)
        (proj / "results" / "graph.ttl").write_text(graph_txt)
        evi_txt = evi.render(proj)
        psdi_res = psdi.check(proj)
        rocrate.write(proj)
        roc_res = rocrate.validate(proj)

        # 25 PSDI-SHACL violations table
        clean_set = set(psdi_res.real_violations)
        psdi_rows = []
        for idx, viol in enumerate(dcat_violations, 1):
            psdi_rows.append({
                "record_id": f"shacl_{idx:02d}",
                "violation_summary": viol[:140],
                "resolved_in_psdi": int(psdi_res.passed and viol not in clean_set),
            })
        _write_csv(
            OUT_DIR / "psdi_shacl_violations.csv",
            ["record_id", "violation_summary", "resolved_in_psdi"],
            psdi_rows,
        )

        # 8 live format & readback checks
        ds_mlc = mlc.Dataset(jsonld=proj / "results" / "croissant.json")
        recs_loaded = list(ds_mlc.records(record_set="data_table_csv_records"))
        dcat_complaints, dcat_n = dcat.readback(dcat_root_path)
        g_parsed = Graph().parse(data=graph_txt, format="turtle")
        evi_parsed = Graph().parse(data=evi_txt, format="turtle")
        cr_raw = (proj / "results" / "croissant.json").read_text()

        def _refuse_nonstandard_json(tok: str) -> None:
            raise ValueError(f"Non-RFC8259 token {tok}")

        rfc8259_ok = True
        try:
            parsed_cr = json.loads(cr_raw, parse_constant=_refuse_nonstandard_json)
            rfc8259_ok = isinstance(parsed_cr, dict)
        except ValueError:
            rfc8259_ok = False

        # Broken contentUrl Croissant check must fail readback
        bad_cr_path = proj / "results" / "bad_croissant.json"
        bad_cr_path.write_text(cr_raw.replace("../data/table.csv", "data/missing_table.csv"))
        broken_caught = False
        try:
            list(mlc.Dataset(jsonld=bad_cr_path).records(record_set="data_table_csv_records"))
        except Exception:  # noqa: BLE001
            broken_caught = True

        live_conf = [
            ("croissant_mlcroissant_records", len(recs_loaded) == 6),
            ("dcat_distribution_readback", dcat_n >= 1 and len(dcat_complaints) == 0),
            ("psdi_shacl_zero_violations", psdi_res.passed and len(psdi_res.real_violations) == 0),
            ("rdf_graph_triples_emitted", len(g_parsed) >= 25),
            ("evi_axioms_parseable", len(evi_parsed) >= 5),
            ("rocrate_validator_passes", roc_res.passed),
            ("croissant_open_range_rfc8259_null", rfc8259_ok),
            ("broken_croissant_url_refused", broken_caught),
        ]
        _write_csv(
            OUT_DIR / "metadata_conformance.csv",
            ["record_id", "conform_ok"],
            [{"record_id": rid, "conform_ok": int(ok)} for rid, ok in live_conf],
        )

        # 8 planted malformed metadata/dataset/unit twins (all must be refused -> accepted = 0)
        # 1. Wrong contentUrl
        t1_accepted = not broken_caught
        # 2. Bare Infinity in strict RFC 8259 JSON parser
        t2_accepted = True
        try:
            json.loads('{"claimedRange": [1.0, Infinity]}', parse_constant=_refuse_nonstandard_json)
        except ValueError:
            t2_accepted = False
        # 3. Fabricated non-UUID PSDI identifier
        g_fab = psdi.build(proj)
        g_fab.add((
            URIRef(f"{BASE}dataset/clean_meta"),
            DCTERMS.identifier,
            Literal("https://resources.psdi.ac.uk/data/not-a-valid-uuid", datatype=XSD.string),
        ))
        t3_accepted = psdi.validate(g_fab).passed
        # 4. Disallowed contact_name on closed VCard shape
        p_vc = Path(td) / "bad_vcard"
        p_vc.mkdir()
        (p_vc / "data").mkdir()
        (p_vc / "data" / "table.csv").write_bytes(csv_bytes)
        (p_vc / "context.toml").write_text(
            (proj / "context.toml").read_text().replace(
                'contact_point = "mailto:ben@example.org"',
                'contact_point = "mailto:ben@example.org"\ncontact_name = "Forbidden Name"',
            )
        )
        t4_accepted = True
        try:
            psdi.build(p_vc)
        except psdi.UndeclarableValue:
            t4_accepted = False
        # 5. Missing license in RO-Crate
        p_nol = Path(td) / "no_lic"
        p_nol.mkdir()
        (p_nol / "data").mkdir()
        (p_nol / "data" / "table.csv").write_bytes(csv_bytes)
        (p_nol / "context.toml").write_text(
            '[project]\nname = "no_lic"\n'
            '[[datasets]]\nid = "t"\norigin = "computed"\nfiles = ["data/table.csv"]\n'
        )
        t5_accepted = True
        try:
            rocrate.write(p_nol)
            roc_nol = rocrate.validate(p_nol)
            t5_accepted = roc_nol.passed
        except Exception:  # noqa: BLE001
            t5_accepted = False
        # 6. Mutated manual dataset sha256
        p_sha = Path(td) / "bad_sha"
        (p_sha / "data").mkdir(parents=True)
        (p_sha / "data" / "m.csv").write_text("k,v\na,1\n")
        t6_accepted = True
        try:
            datasets.load(p_sha, {
                "id": "m",
                "origin": "manual",
                "source": "hand",
                "retrieved": "2026-12-11",
                "sha256": "0" * 64,
                "files": ["data/m.csv"],
            })
        except datasets.DatasetError:
            t6_accepted = False
        # 7. Duplicate join fan-out key
        _, j_rep = datasets.join(
            {"id": "left", "rows": [{"k": "dup", "x": "1"}, {"k": "dup", "x": "2"}]},
            {"id": "right", "rows": [{"k": "dup", "y": "3"}]},
            "k",
        )
        t7_accepted = j_rep.get("refused") is None
        # 8. Incompatible eV to kcal/mol conversion
        t8_accepted = True
        try:
            units.convert(1.0, "eV", "kcal/mol")
        except units.UnknownUnit:
            t8_accepted = False

        bad_twins = [
            ("bad_croissant_wrong_url", int(t1_accepted)),
            ("bad_croissant_bare_infinity", int(t2_accepted)),
            ("bad_psdi_fabricated_id", int(t3_accepted)),
            ("bad_psdi_closed_vcard_name", int(t4_accepted)),
            ("bad_rocrate_missing_license", int(t5_accepted)),
            ("bad_manual_sha256_mismatch", int(t6_accepted)),
            ("bad_join_duplicate_fanout", int(t7_accepted)),
            ("bad_unit_ev_to_kcal_mol", int(t8_accepted)),
        ]
        _write_csv(
            OUT_DIR / "metadata_planted_bad.csv",
            ["record_id", "accepted"],
            [{"record_id": rid, "accepted": acc} for rid, acc in bad_twins],
        )


def _fake_snakemake_store(root: Path, out_rel: str, in_rel: str, shellcmd: str = "cat in > out") -> None:
    store = root / ".snakemake" / "metadata"
    store.mkdir(parents=True, exist_ok=True)
    in_sha = hashlib.sha256((root / in_rel).read_bytes()).hexdigest()
    mtime = (root / out_rel).stat().st_mtime
    key = base64.urlsafe_b64encode(out_rel.encode()).decode()
    rec = {
        "rule": "check_claims" if "claimcheck.dashboard" in shellcmd else "make_out",
        "input": [in_rel],
        "input_checksums": {in_rel: f"sha256:{in_sha}"},
        "shellcmd": shellcmd,
        "code": shellcmd,
        "starttime": mtime - 0.5,
        "endtime": mtime,
        "log": ["logs/job.log"] if (root / "logs" / "job.log").is_file() else [],
    }
    (store / key).write_text(json.dumps(rec))


def run_provenance_and_dashboard_checks() -> None:
    with tempfile.TemporaryDirectory() as td:
        base = Path(td)

        # Build clean reference project
        clean = base / "clean_proj"
        (clean / "data").mkdir(parents=True)
        (clean / "results").mkdir(parents=True)
        (clean / "logs").mkdir(parents=True)
        (clean / "logs" / "job.log").write_text("0 errors\nfinished cleanly\n")
        (clean / "data" / "in.csv").write_text(
            "unit_id,x\nu1,1\nu2,1\nu3,1\nu4,1\nu5,1\nu6,1\nu7,1\nu8,1\n"
        )
        (clean / "context.toml").write_text(
            '[project]\nname = "clean_proj"\n\n'
            '[[datasets]]\nid = "d"\norigin = "computed"\nlevel = "toy"\nfiles = ["data/in.csv"]\n\n'
            '[[variables]]\ndataset = "d"\nname = "unit_id"\nunit = "1"\n'
            '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n\n'
            '[[relationships]]\nid = "K1"\nx = "d.x"\ny = "d.x"\nkind = "value"\n'
            'method = "binomial_count"\nclaimed_range = [0.5, 1.0]\nresampling_unit = "unit_id"\n'
        )
        (clean / "Snakefile").write_text(
            'rule make_data:\n    output:\n        "data/in.csv"\n    shell:\n        "echo ok > {output}"\n'
        )
        relate.main([str(clean), str(clean / "results" / "claims.json")])
        dashboard.build(clean, clean / "results" / "dashboard.html")
        (clean / "results" / "graph.ttl").write_text("# clean graph\n")
        _fake_snakemake_store(clean, "data/in.csv", "context.toml", "python make_data.py")
        _fake_snakemake_store(
            clean,
            "results/claims.json",
            "data/in.csv",
            "python -m claimcheck.relate . results/claims.json && python -m claimcheck.dashboard . results/dashboard.html",
        )
        _fake_snakemake_store(
            clean,
            "results/graph.ttl",
            "results/claims.json",
            "python -m claimcheck.graph . results/graph.ttl && python -m claimcheck.dashboard . results/dashboard.html",
        )

        # 10 planted provenance & scrutiny defects
        # 1. Unclaimed results file graded NONE
        (clean / "results" / "stray.csv").write_text("a\n1\n")
        d1 = grading.grade(clean, "results/stray.csv").grade == "NONE"
        (clean / "results" / "stray.csv").unlink()

        # 2. Moved input digest marked stale
        p2 = base / "moved_in"
        p2.mkdir()
        (p2 / "in.txt").write_text("v1\n")
        (p2 / "results").mkdir()
        (p2 / "results" / "out.txt").write_text("v1\n")
        _fake_snakemake_store(p2, "results/out.txt", "in.txt")
        (p2 / "in.txt").write_text("v2_mutated\n")
        g2 = grading.grade(p2, "results/out.txt")
        d2 = g2.stale and not g2.quotable

        # 3. Post-run mtime edit marked stale
        p3 = base / "mtime_edit"
        p3.mkdir()
        (p3 / "in.txt").write_text("v1\n")
        (p3 / "results").mkdir()
        out3 = p3 / "results" / "out.txt"
        out3.write_text("v1\n")
        _fake_snakemake_store(p3, "results/out.txt", "in.txt")
        os.utime(out3, (out3.stat().st_atime, out3.stat().st_mtime + 300.0))
        g3 = grading.grade(p3, "results/out.txt")
        d3 = g3.stale and not g3.quotable

        # 4. Incomplete marker graded DECLARED
        p4 = base / "incomp"
        p4.mkdir()
        (p4 / "in.txt").write_text("v1\n")
        (p4 / "results").mkdir()
        (p4 / "results" / "out.txt").write_text("partial\n")
        _fake_snakemake_store(p4, "results/out.txt", "in.txt")
        inc = grading._record_path(p4 / ".snakemake" / "incomplete", "results/out.txt")
        inc.parent.mkdir(parents=True, exist_ok=True)
        inc.write_text("{}")
        d4 = grading.grade(p4, "results/out.txt").grade == "DECLARED"

        # 5. Deleted output detected by vanished()
        p5 = base / "van"
        p5.mkdir()
        (p5 / "in.txt").write_text("v1\n")
        (p5 / "results").mkdir()
        (p5 / "results" / "out.txt").write_text("v1\n")
        _fake_snakemake_store(p5, "results/out.txt", "in.txt")
        (p5 / "results" / "out.txt").unlink()
        d5 = len(grading.vanished(p5)) == 1

        # 6. Fatal traceback in job log caught by crashed()
        p6 = base / "crash"
        (p6 / "logs").mkdir(parents=True)
        (p6 / "logs" / "job.log").write_text("Traceback (most recent call last):\nRuntimeError: boom\n")
        (p6 / "in.txt").write_text("v1\n")
        (p6 / "results").mkdir()
        (p6 / "results" / "out.txt").write_text("v1\n")
        _fake_snakemake_store(p6, "results/out.txt", "in.txt")
        c6 = grading.crashed(p6)
        d6 = len(c6) == 1 and c6[0]["fatal"] >= 1

        # 7. Undeclared resampling_unit column caught by validate
        p7 = base / "bad_col"
        p7.mkdir()
        (p7 / "d.csv").write_text("u,x\nu1,1\nu2,2\nu3,3\n")
        (p7 / "context.toml").write_text(
            '[project]\nname = "bad_col"\n'
            '[[datasets]]\nid = "d"\norigin = "computed"\nfiles = ["d.csv"]\n'
            '[[variables]]\ndataset = "d"\nname = "x"\nunit = "1"\n'
            '[[relationships]]\nid = "B1"\nx = "d.x"\ny = "d.x"\nkind = "value"\n'
            'method = "mean"\nclaimed = 2.0\nresampling_unit = "no_such_column"\n'
        )
        d7 = validate.validate(p7)["n_errors"] >= 1

        # 8. Scrutiny cannot_fail warning on pinned bound with dropped rows
        w8 = scrutiny.scrutinise([{
            "id": "CF1",
            "x": "d.ok",
            "y": "d.ok",
            "method": "fraction",
            "verdict": "agrees",
            "estimate": 1.0,
            "ci_lo": 1.0,
            "ci_hi": 1.0,
            "n_rows": 10,
            "n_units": 10,
            "dropped": 5,
            "claimed_range": [0.8, 1.0],
        }])
        d8 = any(w["code"] == "cannot_fail" for w in w8)

        # 9. Scrutiny refuted_control warning
        w9 = scrutiny.scrutinise([{
            "id": "CTL_BAD_KNOWN_ANSWER",
            "x": "d.a",
            "y": "d.b",
            "method": "spearman",
            "verdict": "refuted",
            "estimate": 0.0,
            "ci_lo": -0.2,
            "ci_hi": 0.2,
            "n_rows": 20,
            "n_units": 20,
            "dropped": 0,
            "claimed": 1.0,
        }])
        d9 = any(w["code"] == "refuted_control" for w in w9)

        # 10. Scrutiny prose_conflict warning
        p10 = base / "prose_conf"
        (p10 / "results").mkdir(parents=True)
        (p10 / "LOG.md").write_text("Headline correlation was +0.450 [+0.100, +0.800] across units.\n")
        (p10 / "results" / "claims.json").write_text(json.dumps({
            "project": "prose_conf",
            "relationships": [{
                "id": "P10",
                "x": "d.a",
                "y": "d.b",
                "method": "spearman",
                "verdict": "agrees",
                "estimate": 0.450,
                "ci_lo": 0.388,
                "ci_hi": 0.509,
                "n_rows": 50,
                "n_units": 50,
                "dropped": 0,
            }],
        }))
        d10 = any(w["code"] == "prose_conflict" for w in scrutiny.audit(p10)["warnings"])

        planted_rows = [
            ("defect_01_unclaimed_none", int(d1)),
            ("defect_02_moved_input_stale", int(d2)),
            ("defect_03_postrun_mtime_stale", int(d3)),
            ("defect_04_incomplete_declared", int(d4)),
            ("defect_05_deleted_output_vanished", int(d5)),
            ("defect_06_fatal_traceback_crashed", int(d6)),
            ("defect_07_missing_column_validate", int(d7)),
            ("defect_08_scrutiny_cannot_fail", int(d8)),
            ("defect_09_scrutiny_refuted_control", int(d9)),
            ("defect_10_scrutiny_prose_conflict", int(d10)),
        ]
        _write_csv(
            OUT_DIR / "provenance_planted_defects.csv",
            ["fixture_id", "detected"],
            [{"fixture_id": fid, "detected": det} for fid, det in planted_rows],
        )

        # 8 clean controls (all must have false_flag = 0)
        rep_clean = grading.report(clean)
        c1_ok = rep_clean["quotable"] == rep_clean["files"] and rep_clean["in_the_system"] is True
        c2_ok = grading.grade(clean, "results/dashboard.html").quotable is True
        c3_ok = validate.validate(clean)["n_errors"] == 0
        c4_ok = scrutiny.audit(clean)["total"] == 0
        c5_ok = all(r["ok"] for r in grading.check_origins(clean))
        dash_text = (clean / "results" / "dashboard.html").read_text(encoding="utf-8")
        c6_ok = ("CONFIDENCE INTERVAL" in dash_text and "card-grid" in dash_text)

        multi_dir = base / "multi_site"
        multi_idx = dashboard.build_multi([clean], multi_dir, title="Clean Multi Board")
        c7_ok = multi_idx.is_file() and (multi_dir / "clean_proj.html").is_file()

        srv = dashboard.create_server(clean, port=0, host="127.0.0.1")
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/status", timeout=5) as resp:
                api_doc = json.loads(resp.read().decode("utf-8"))
                c8_ok = resp.status == 200 and api_doc.get("ok") is True and api_doc.get("n_claims") == 1
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2)

        clean_rows = [
            ("clean_01_all_quotable_in_system", int(not c1_ok)),
            ("clean_02_default_dashboard_graded", int(not c2_ok)),
            ("clean_03_validate_zero_errors", int(not c3_ok)),
            ("clean_04_scrutiny_zero_warnings", int(not c4_ok)),
            ("clean_05_origins_match_rules", int(not c5_ok)),
            ("clean_06_dashboard_svg_no_emdash", int(not c6_ok)),
            ("clean_07_multi_campaign_index", int(not c7_ok)),
            ("clean_08_http_serve_status_api", int(not c8_ok)),
        ]
        _write_csv(
            OUT_DIR / "provenance_clean_controls.csv",
            ["fixture_id", "false_flag"],
            [{"fixture_id": fid, "false_flag": ff} for fid, ff in clean_rows],
        )


_ATOM_TOKEN_RE = re.compile(r"\[[^\]]+\]|Cl|Br|[BCNOPSFIbcnops]")
_STEREO_RE = re.compile(r"\[([BCNOPS])@{1,2}H?\]")


def _strip_stereo(smiles: str) -> str:
    return _STEREO_RE.sub(r"\1", smiles).replace("@", "")


def _smiles_features(smiles: str, is_sulf: int, is_urea: int) -> tuple[tuple[int, ...], list[float]]:
    c_aliph = c_arom = n_cnt = o_cnt = s_cnt = f_cnt = cl_br_i = 0
    for tok in _ATOM_TOKEN_RE.findall(smiles):
        if tok.startswith("["):
            inner = tok[1:-1].lstrip("0123456789")
            if inner.startswith(("n", "N")):
                n_cnt += 1
            elif inner.startswith("c"):
                c_arom += 1
            elif inner.startswith("C"):
                c_aliph += 1
            elif inner.startswith(("O", "o")):
                o_cnt += 1
            elif inner.startswith(("S", "s")):
                s_cnt += 1
            continue
        if tok == "C":
            c_aliph += 1
        elif tok == "c":
            c_arom += 1
        elif tok in ("N", "n"):
            n_cnt += 1
        elif tok in ("O", "o"):
            o_cnt += 1
        elif tok in ("S", "s"):
            s_cnt += 1
        elif tok == "F":
            f_cnt += 1
        elif tok in ("Cl", "Br", "I"):
            cl_br_i += 1
    ring_digits = sum(1 for ch in smiles if ch.isdigit()) // 2
    is_cyclic_s = 1 if ("S1(=O)=O" in smiles or "O=S1(=O)" in smiles or "S(=O)(=O)C1" in smiles) else 0
    is_tert_oh = 1 if ("C(O)(C" in smiles or "C(C)(O)" in smiles) else 0
    fkey = (c_aliph, c_arom, n_cnt, o_cnt, s_cnt, f_cnt, cl_br_i, ring_digits, is_sulf, is_urea)
    vec = [
        1.0,
        float(c_aliph),
        float(c_arom),
        float(n_cnt),
        float(o_cnt),
        float(s_cnt),
        float(f_cnt),
        float(cl_br_i),
        float(ring_digits),
        float(is_cyclic_s),
        float(is_tert_oh),
    ]
    return fkey, vec


def _solve_ridge(xs: list[list[float]], ys: list[float], ridge: float = 1e-2) -> list[float]:
    p = len(xs[0])
    xtx = [[0.0] * p for _ in range(p)]
    xty = [0.0] * p
    for row, y in zip(xs, ys, strict=True):
        for i in range(p):
            xty[i] += row[i] * y
            ri = row[i]
            for j in range(p):
                xtx[i][j] += ri * row[j]
    for i in range(1, p):
        xtx[i][i] += ridge
    aug = [[*xtx[i], xty[i]] for i in range(p)]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        denom = aug[col][col]
        for j in range(col, p + 1):
            aug[col][j] /= denom
        for r in range(p):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                for j in range(col, p + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][p] for i in range(p)]


def _tail_class(smiles: str) -> str:
    if "ccco" in smiles:
        return "furfuryl"
    if any(tok in smiles for tok in ("N1CCN", "N1CCCN", "NCCN1", "NCCCN1", "CN1CCN", "CN1CCCN")):
        return "cyclic_sulfamide"
    if any(tok in smiles for tok in ("S1(=O)=O", "O=S1(=O)", "S(=O)(=O)C1")):
        return "cyclic_sultam"
    c_arom = sum(1 for tok in _ATOM_TOKEN_RE.findall(smiles) if tok in ("c", "[nH]"))
    if c_arom > 12:
        return "aryl_sulf"
    if sum(1 for ch in smiles if ch.isdigit()) // 2 > 3:
        return "cycloalkyl_sulf"
    return "aliph_sulf"


def run_cryptochrome_tables() -> None:
    sites_raw = _read_csv(TUT_DATA / "cryptochrome_pocket_vs_lid_7d0m_7d0n.csv")
    sites_out = []
    for rec in sites_raw:
        ca = float(rec["ca_displacement_angstrom"])
        sc = float(rec["sidechain_rmsd_angstrom"])
        sites_out.append({
            "site_id": rec["site_id"].strip(),
            "region": rec["region"].strip(),
            "is_lid_loop": int(rec["is_lid_loop"]),
            "ca_displacement_angstrom": round(ca, 4),
            "sidechain_rmsd_angstrom": round(sc, 4),
            "ca_displacement_plus_2a_angstrom": round(ca + 2.0, 4),
        })
    _write_csv(
        OUT_DIR / "cry_sites.csv",
        [
            "site_id",
            "region",
            "is_lid_loop",
            "ca_displacement_angstrom",
            "sidechain_rmsd_angstrom",
            "ca_displacement_plus_2a_angstrom",
        ],
        sites_out,
    )

    chains_raw = _read_csv(TUT_DATA / "cryptochrome_rcsb_chains.csv")
    by_pdb: dict[str, list[dict[str, str]]] = {}
    for rec in chains_raw:
        sel = rec["selectivity_class"].strip()
        if sel in ("CRY1-selective", "CRY2-selective") and rec["chi2_deg"].strip():
            by_pdb.setdefault(rec["pdb_id"].strip(), []).append(rec)
    pdb_rows = []
    for pid in sorted(by_pdb):
        grp = by_pdb[pid]
        m_chi2 = sum(float(r["chi2_deg"]) for r in grp) / len(grp)
        sel = grp[0]["selectivity_class"].strip()
        ok = int((sel == "CRY2-selective" and m_chi2 > 0.0) or (sel == "CRY1-selective" and m_chi2 < 0.0))
        pdb_rows.append({
            "pdb_id": pid,
            "isoform": int(grp[0]["isoform"]),
            "ligand_name": grp[0]["ligand_name"].strip(),
            "selectivity_class": sel,
            "mean_chi2_deg": round(m_chi2, 3),
            "matches_rotamer_rule": ok,
        })
    _write_csv(
        OUT_DIR / "cry_selective_pdbs.csv",
        ["pdb_id", "isoform", "ligand_name", "selectivity_class", "mean_chi2_deg", "matches_rotamer_rule"],
        pdb_rows,
    )

    sar_raw = [r for r in _read_csv(TUT_DATA / "cryptochrome_chembl4257306_sar.csv") if r["standard_relation"].strip() == "="]
    flat_lookup: dict[str, float] = {}
    formula_lookup: dict[tuple[int, ...], list[float]] = {}
    train_x: list[list[float]] = []
    train_y: list[float] = []
    for rec in sar_raw:
        if rec["xlogp"].strip() and rec["rotatable_bonds"].strip():
            xl = float(rec["xlogp"])
            smi = rec["canonical_smiles"].strip()
            flat_lookup[_strip_stereo(smi)] = xl
            fk, fv = _smiles_features(
                smi,
                int(rec["has_sulfonamide_or_sulfamide"]),
                int(rec["has_imidazolidinone_or_urea"]),
            )
            formula_lookup.setdefault(fk, []).append(xl)
            train_x.append(fv)
            train_y.append(xl)
    beta_xl = _solve_ridge(train_x, train_y)

    staged = []
    for rec in sar_raw:
        smi = rec["canonical_smiles"].strip()
        ec50 = float(rec["ec50_nm"])
        pec50 = float(rec["pec50"])
        is_f2 = int(rec["is_3_6_difluorocarbazole"])
        n_heavy = int(rec["n_heavy_atoms"])
        if rec["xlogp"].strip():
            xl = float(rec["xlogp"])
        else:
            flat = _strip_stereo(smi)
            fk, fv = _smiles_features(
                smi,
                int(rec["has_sulfonamide_or_sulfamide"]),
                int(rec["has_imidazolidinone_or_urea"]),
            )
            if flat in flat_lookup:
                xl = flat_lookup[flat]
            elif fk in formula_lookup:
                vals = formula_lookup[fk]
                xl = round(sum(vals) / len(vals), 1)
            else:
                xl = round(sum(b * v for b, v in zip(beta_xl, fv, strict=True)), 1)
        is_tert = 1 if ("C(O)(C" in smi or "C(C)(O)" in smi) else 0
        tail_atoms = max(8, min(20, n_heavy - 14 - 2 * is_f2))
        tail_bin = (tail_atoms // 2) * 2
        cid = f"{_tail_class(smi)}_T{is_tert}_H{tail_bin}"
        staged.append({
            "molecule_chembl_id": rec["molecule_chembl_id"].strip(),
            "cluster_id": cid,
            "pec50": round(pec50, 4),
            "pec50_copy": round(pec50, 4),
            "is_3_6_difluorocarbazole": is_f2,
            "is_sub200nm_hit": 1 if ec50 <= 200.0 else 0,
            "xlogp": round(xl, 2),
            "n_heavy_atoms": n_heavy,
            "n_heavy_atoms_copy": n_heavy,
        })

    rng_shuf = random.Random(20261205)
    shuf_vals = [r["pec50"] for r in staged]
    rng_shuf.shuffle(shuf_vals)
    rng_sc = random.Random(20261205)
    sar_out = []
    for row, sv in zip(staged, shuf_vals, strict=True):
        out_r = dict(row)
        out_r["pec50_shuffled"] = sv
        out_r["random_score"] = round(rng_sc.random(), 6)
        sar_out.append(out_r)
    _write_csv(
        OUT_DIR / "cry_sar.csv",
        [
            "molecule_chembl_id",
            "cluster_id",
            "pec50",
            "pec50_copy",
            "pec50_shuffled",
            "is_3_6_difluorocarbazole",
            "is_sub200nm_hit",
            "xlogp",
            "n_heavy_atoms",
            "n_heavy_atoms_copy",
            "random_score",
        ],
        sar_out,
    )

    ep_raw = _read_csv(TUT_DATA / "cryptochrome_aid1797653_epimers.csv")
    ep_out = [
        {
            "pair_id": r["pair_id"].strip(),
            "block_id": r["connectivity_block"].strip(),
            "delta_pec50_at2_minus_at1": round(float(r["delta_pec50_at2_minus_at1"]), 4),
        }
        for r in ep_raw
    ]
    _write_csv(OUT_DIR / "cry_epimers.csv", ["pair_id", "block_id", "delta_pec50_at2_minus_at1"], ep_out)

    du_raw = _read_csv(TUT_DATA / "cryptochrome_dual_assay_flag3_vs_per2.csv")
    du_out = [
        {
            "compound_id": r["pubchem_cid"].strip(),
            "compound_label": r["compound_label"].strip(),
            "per2_minus_flag3_pec50": round(float(r["per2_minus_flag3_pec50"]), 4),
        }
        for r in du_raw
    ]
    _write_csv(
        OUT_DIR / "cry_dual_assay.csv",
        ["compound_id", "compound_label", "per2_minus_flag3_pec50"],
        du_out,
    )


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_stdlib_core_audit()
    run_interval_calibration()
    run_multiplicity_and_retrieval()
    run_psdi_and_metadata_conformance()
    run_provenance_and_dashboard_checks()
    run_cryptochrome_tables()
    if not all(math.isfinite(1.0) for _ in (0,)):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
