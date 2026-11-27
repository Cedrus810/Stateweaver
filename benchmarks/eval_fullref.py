"""Score a beam replay against a full-state reference (paper-1 protocol docs/2026-11-06-paper1-validation-protocol.zh-CN.md
§6): per step, the selected lineage against the reference's lowest solution with the energy difference kept signed,
recall of the reference solutions within a window by the ACTIVE lineages, and the SCF cost from the replay's ledger.

Inputs: the reference directory of ref_full2_20261111.py (<ref_prefix>_<k:03d>.npz: every solution within 3 mHa, tight
energies and orbitals) and the replay's --save-frames directory (<prefix>_<k:03d>_beam.npz from bench_beam.save_branches:
every ACTIVE lineage) plus its <out>.rows.jsonl for the ledger.

Per step:
  lowest      sigma_min(selected, reference lowest); de_mha = E_selected - E_ref_min, signed (bench_beam.judge_step clips
              it at 0); miss / warn as bench_beam (same state, or within accept_de, or DEGENERATE within deg_band; warn
              above WARN_DE_MHA);
  below_ref   the lowest ACTIVE lineage lies more than WARN_DE_MHA below the reference lowest: the reference missed a
              solution (protocol §3: send the geometry back to the reference search);
  recall(W)   reference solutions within W of the reference lowest that an ACTIVE lineage matches (sigma_min >=
              same_state_sv and |dE| <= accept_de), counted two ways: any (a lineage may match several solutions) and
              one-to-one (an optimal assignment, one lineage per solution).
Over the run (protocol §6, added 2026-11-24): recovery delay of every miss episode; with --rows (bench_beam's
<out>.rows.jsonl, trace and shadow log) also silent switches (selected sigma_min < same_state_sv to the previous
step's selected with no switch event and no alarm on the selected lineage), the unresolved-step fraction (pending
expired / advance not converged / refresh unknown) and shadow rescues (shadow admitted as lineage L, L selected later).

usage: python benchmarks/eval_fullref.py --system fe2_hexaaqua --ref-dir R --ref-prefix l1_s21 --frames-dir F
       --prefix l1_s21 [--rows run.rows.jsonl] [--windows-mha 2 1] --out score.json
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from bench_beam import WARN_DE_MHA
from sroqm.frame import Frame
from sroqm.overlap import occupied_overlap
from sroqm.testsystems import build
from sroqm.tolerances import Tolerances


def load_frames(path, template, energies_key="energies"):
    z = np.load(path)
    mol = template.set_geom_(z["coords"], unit="Bohr", inplace=False)
    frames = [Frame.from_orbitals(mol, c, o, e) for c, o, e in zip(z["mo_coeff"], z["mo_occ"], z[energies_key])]
    return frames, z


def score_step(branches, selected, degenerate, refs, tol: Tolerances, windows_mha=(2.0, 1.0)) -> dict:
    """branches: ACTIVE lineage frames; selected: the selected one (one of branches); refs: reference solutions,
    lowest first. Energies in Hartree; the result's in mHa."""
    e0 = refs[0].energy
    sv = occupied_overlap(selected, refs[0]).min_sv
    de = 1e3 * (selected.energy - e0)
    if sv >= tol.same_state_sv:
        reason = "same-state"
    elif de <= 1e3 * tol.accept_de:
        reason = "energy"
    elif degenerate and de <= 1e3 * tol.deg_band:
        reason = "degenerate"
    else:
        reason = "miss"
    below = 1e3 * (min(f.energy for f in branches) - e0)
    out = dict(sigma_min=sv, de_mha=de, reason=reason, passed=reason != "miss",
               warn=reason in ("energy", "same-state") and de > WARN_DE_MHA,
               lowest_branch_de_mha=below, below_ref=below < -WARN_DE_MHA, n_branches=len(branches), n_ref=len(refs))
    match = np.array([[occupied_overlap(b, r).min_sv >= tol.same_state_sv and abs(b.energy - r.energy) <= tol.accept_de
                       for r in refs] for b in branches], dtype=bool).reshape(len(branches), len(refs))
    for w in windows_mha:
        cols = [j for j, r in enumerate(refs) if 1e3 * (r.energy - e0) <= w]
        sub = match[:, cols]
        any_ = int(sub.any(axis=0).sum())
        rows, cs = linear_sum_assignment(-sub.astype(float)) if sub.size else ((), ())
        one = int(sum(sub[r, c] for r, c in zip(rows, cs)))
        out[f"recall_{w:g}mha"] = dict(n_ref=len(cols), any=any_, one_to_one=one)
    return out


def recovery_delays(steps) -> list[dict]:
    """Miss episodes (protocol §6 recovery delay): consecutive scored steps that fail; delay = steps from the first
    miss to the first passing step after it, None when the run ends before that."""
    out, start = [], None
    for s in steps:
        if "passed" not in s:
            continue
        if not s["passed"] and start is None:
            start = s["step"]
        elif s["passed"] and start is not None:
            out.append(dict(start=start, recovered_at=s["step"], delay=s["step"] - start))
            start = None
    if start is not None:
        out.append(dict(start=start, recovered_at=None, delay=None))
    return out


def selected_alarms(row, selected) -> list[str]:
    """The selected lineage's alarms when it was advanced this step (trace["advance"])."""
    return [a for t in (row["trace"].get("advance") or ()) if t["id"] == selected for a in t["alarms"]]


def is_silent_switch(sv_prev, row, selected, tol: Tolerances) -> bool:
    """Protocol §6: the selected lineage left the previous step's selected state (sigma_min < same_state_sv across the
    two geometries) with no switch event and no alarm on the selected lineage."""
    flagged = any(kind == "switch" for kind, _ in row["events"]) or bool(selected_alarms(row, selected))
    return sv_prev < tol.same_state_sv and not flagged


def shadow_rescues(rows, selected_by_step) -> list[dict]:
    """Protocol §6 (C2): shadows admitted as a lineage (admission verdict spawn:<id> / revive:<id> in the shadow log)
    and the steps at or after the admission at which that lineage was the selected one."""
    out = []
    for r in rows:
        for e in ((r["trace"].get("shadow") or {}).get("log") or ()):
            if e.get("event") == "admission" and str(e["verdict"]).split(":")[0] in ("spawn", "revive"):
                lid = int(e["verdict"].split(":")[1])
                sel = [k for k, s in sorted(selected_by_step.items()) if k >= r["step"] and s == lid]
                out.append(dict(shadow=e["id"], step=r["step"], lineage=lid, selected_steps=sel))
    return out


def unresolved(row) -> dict:
    """Protocol §6 unresolved: a pending candidate expired, a lineage advance not converged, or a refresh candidate
    left unknown at this step."""
    t = row["trace"]
    flags = dict(pending_expired=int((t.get("pending") or {}).get("expired", 0)),
                 advance_nc=sum(not a["converged"] for a in (t.get("advance") or ())),
                 refresh_unknown=int((t.get("refresh") or {}).get("unknown", 0)))
    flags["any"] = any(flags.values())
    return flags


def ledger_cost(rows_path) -> dict:
    """Total SCF tasks / cycles by source tag (screen suffixes :s1 / :s2 folded in) and step-time percentiles."""
    by, secs = {}, []
    for line in open(rows_path):
        r = json.loads(line)
        secs.append(r["seconds"])
        for t in r["trace"].get("tasks", ()):
            tag = re.sub(r":s[12]$", "", t["tag"])
            n, c = by.get(tag, (0, 0))
            by[tag] = (n + 1, c + t["cycles"])
    s = np.array(secs)
    return dict(steps=len(secs), tasks=sum(n for n, _ in by.values()), cycles=sum(c for _, c in by.values()),
                by_tag={k: dict(tasks=n, cycles=c) for k, (n, c) in sorted(by.items())},
                seconds_total=float(s.sum()), seconds_p50=float(np.percentile(s, 50)),
                seconds_p95=float(np.percentile(s, 95)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    for a in ("--system", "--ref-dir", "--ref-prefix", "--frames-dir", "--prefix", "--out"):
        ap.add_argument(a, required=True)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--windows-mha", type=float, nargs="+", default=[2.0, 1.0])
    args = ap.parse_args(argv)
    tol, template = Tolerances(), build(args.system, "def2-svp")
    rows = {r["step"]: r for r in map(json.loads, open(args.rows))} if args.rows else {}
    steps, selected_by_step, prev = [], {}, None
    for bp in sorted(Path(args.frames_dir).glob(f"{args.prefix}_[0-9][0-9][0-9]_beam.npz")):
        k = int(bp.name[len(args.prefix) + 1:len(args.prefix) + 4])
        branches, zb = load_frames(bp, template)
        sid = int(zb["selected"])
        sel = branches[list(zb["ids"]).index(sid)]
        selected_by_step[k] = sid
        extra = dict(selected=sid)
        if prev is not None and prev[0] == k - 1:
            extra["sv_prev_selected"] = occupied_overlap(prev[1], sel).min_sv
            if k in rows:
                extra["silent_switch"] = is_silent_switch(extra["sv_prev_selected"], rows[k], sid, tol)
        if k in rows:
            extra["unresolved"] = unresolved(rows[k])
        prev = (k, sel)
        rp = Path(args.ref_dir) / f"{args.ref_prefix}_{k:03d}.npz"
        if not rp.exists():
            steps.append(dict(step=k, ref="missing", **extra))
            continue
        refs, zr = load_frames(rp, template)
        if not np.allclose(zb["coords"], zr["coords"]):
            raise ValueError(f"step {k}: replay and reference geometries differ")
        steps.append(dict(step=k, status=str(zb["status"]), **extra,
                          **score_step(branches, sel, str(zb["status"]) == "DEGENERATE", refs, tol, args.windows_mha)))
    scored = [s for s in steps if "reason" in s]
    summary = dict(steps=len(steps), scored=len(scored), ref_missing=len(steps) - len(scored),
                   miss=[s["step"] for s in scored if not s["passed"]], warn=[s["step"] for s in scored if s["warn"]],
                   below_ref=[s["step"] for s in scored if s["below_ref"]],
                   de_mha_min=min((s["de_mha"] for s in scored), default=None),
                   de_mha_max=max((s["de_mha"] for s in scored), default=None))
    for w in args.windows_mha:
        key = f"recall_{w:g}mha"
        n = sum(s[key]["n_ref"] for s in scored)
        summary[key] = dict(n_ref=n, any=sum(s[key]["any"] for s in scored),
                            one_to_one=sum(s[key]["one_to_one"] for s in scored))
    summary["recovery"] = recovery_delays(steps)
    if rows:
        flagged = [s for s in steps if "unresolved" in s]
        summary["silent_switch"] = [s["step"] for s in steps if s.get("silent_switch")]
        summary["unresolved"] = dict(steps=len(flagged), any=sum(s["unresolved"]["any"] for s in flagged),
                                     **{f: sum(bool(s["unresolved"][f]) for s in flagged)
                                        for f in ("pending_expired", "advance_nc", "refresh_unknown")})
        rescues = shadow_rescues([rows[k] for k in sorted(rows)], selected_by_step)
        summary["shadow_rescues"] = dict(promoted=len(rescues), selected=sum(bool(r["selected_steps"]) for r in rescues),
                                         detail=rescues)
    out = dict(summary=summary, cost=ledger_cost(args.rows) if args.rows else None, steps=steps)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print("SUMMARY", json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
