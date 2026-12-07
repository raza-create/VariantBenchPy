#!/usr/bin/env python3
"""c18_revision_analyses.py -- the five analyses added in the revision.

  A. Clinical consequence: ClinGen-calibrated PP3/BP4 evidence for REVEL and AlphaMissense,
     agreement between the two, and per-gene calibration of the genome-wide thresholds.
  B. Equal-gene AUROC: sensitivity to small genes (minimum gene size) and precision weighting.
  C. Weighting diagnostic: leave-one-out gene means and a size-corrected between-gene variance share.
  D. Leader stability within each evaluation unit (descriptive; from the design grid).
  E. Training-set overlap in the twelve-predictor panel: VARITY training variants (identified by the
     leave-one-out score in dbNSFP) and ClinVar-derived training variants (excluded by date).

Input : for_claude_clinvar.parquet (exported by the frozen pipeline; contains dbNSFP-derived scores,
        so never commit it or any output that lists per-variant scores).
Output: tables/TableS15_pp3_bp4_evidence.xlsx, TableS16_equal_gene_sensitivity.xlsx,
        TableS17_weighting_loo.xlsx, TableS18_training_overlap.xlsx and c18_output.txt (all summaries only).

THRESHOLDS: the PP3/BP4 score intervals below MUST be checked against the original publications
(REVEL: Pejaver et al. 2022, Am J Hum Genet, Table 2; AlphaMissense: Bergquist et al. 2025, Genet Med)
before any number from part A is used. Edit THRESHOLDS if a value differs, and rerun.

Run:  python3 c18_revision_analyses.py --clinvar for_claude_clinvar.parquet --out tables
"""
import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ap = argparse.ArgumentParser()
ap.add_argument("--clinvar", default="for_claude_clinvar.parquet")
ap.add_argument("--out", default="tables")
ap.add_argument("--boot", type=int, default=500)
ap.add_argument("--seed", type=int, default=20261204)
args = ap.parse_args()
OUT = pathlib.Path(args.out); OUT.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------------------------
# PP3/BP4 thresholds (score intervals; >= for PP3, <= for BP4). VERIFY AGAINST THE PAPERS.
# Strength codes: +1 PP3_Supporting, +2 PP3_Moderate, +3 PP3_Strong;
#                 -1 BP4_Supporting, -2 BP4_Moderate, -3 BP4_Strong, -4 BP4_Very_strong.
THRESHOLDS = {
    "REVEL": {"pp3": {1: 0.644, 2: 0.773, 3: 0.932},
              "bp4": {1: 0.290, 2: 0.183, 3: 0.016, 4: 0.003},
              "source": "Pejaver et al. 2022, AJHG 109:2163, Table 2"},
    "AlphaMissense": {"pp3": {1: 0.792, 2: 0.906, 3: 0.990},
                      "bp4": {1: 0.169, 2: 0.099},
                      "source": "Bergquist et al. 2025, Genet Med (ClinGen calibration of additional tools)"},
}
# Likelihood ratios that define each strength in the Bayesian ACMG/AMP framework (Tavtigian et al. 2018)
LR_REQ = {1: 2.08, 2: 4.33, 3: 18.7, 4: 350.0}
NAMES = {3: "PP3_Strong", 2: "PP3_Moderate", 1: "PP3_Supporting", 0: "none",
         -1: "BP4_Supporting", -2: "BP4_Moderate", -3: "BP4_Strong", -4: "BP4_Very_strong"}

P5 = ["AlphaMissense", "REVEL", "CADD", "SIFT", "PolyPhen-2"]
EX = ["ClinPred", "MetaRNN", "BayesDel", "VARITY_R", "MutPred2", "PrimateAI", "ESM1b"]
P12 = P5 + EX
# publication dates used as landmarks (online/issue dates as cited in the manuscript)
LANDMARK_ALL12 = pd.Timestamp("2023-09-22")

log_lines = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s); log_lines.append(s)


def auroc(y, s):
    y = np.asarray(y); s = np.asarray(s, float)
    n1 = int(y.sum()); n0 = y.size - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def per_gene_auroc(df, preds, gcol="primary_gene_10A"):
    """Per-gene AUROC (average ranks within gene) with class counts, for genes with both classes."""
    rows = {}
    d = df[[gcol, "label"] + preds].copy()
    cnt = d.groupby(gcol)["label"].agg(n="size", npos="sum")
    cnt["nneg"] = cnt["n"] - cnt["npos"]
    for p in preds:
        r = d.groupby(gcol)[p].rank(method="average")
        srp = r.where(d["label"] == 1, 0.0).groupby(d[gcol]).sum()
        rows[p] = (srp - cnt["npos"] * (cnt["npos"] + 1) / 2) / (cnt["npos"] * cnt["nneg"])
    out = pd.concat([cnt, pd.DataFrame(rows)], axis=1)
    return out[(out["npos"] > 0) & (out["nneg"] > 0)]


C = pd.read_parquet(args.clinvar)
g_col = "primary_gene_10A"
L5 = C[C[P5].notna().all(axis=1)].reset_index(drop=True)
L12 = C[C[P12].notna().all(axis=1)].reset_index(drop=True)
log(f"five-predictor layer: {len(L5):,} variants, {L5[g_col].nunique():,} genes")
log(f"twelve-predictor layer: {len(L12):,} variants, {L12[g_col].nunique():,} genes")
assert len(L5) == 187155 and len(L12) == 175148, "layers differ from the frozen analysis"
rng = np.random.default_rng(args.seed)

# =============================================================================================
# A. Clinical consequence
# =============================================================================================
log("\n=== A. PP3/BP4 evidence (five-predictor layer)")


def evidence(s, th):
    e = np.zeros(len(s), int)
    for k in sorted(th["pp3"]):
        e[s >= th["pp3"][k]] = k
    for k in sorted(th["bp4"]):
        e[s <= th["bp4"][k]] = -k
    return e


for p, th in THRESHOLDS.items():
    log(f"  {p}: PP3 {th['pp3']}  BP4 {th['bp4']}  ({th['source']})")
E = pd.DataFrame({p: evidence(L5[p].to_numpy(float), THRESHOLDS[p]) for p in THRESHOLDS})
y5 = L5["label"].to_numpy()
A_rows = []
for p in THRESHOLDS:
    e = E[p].to_numpy()
    for k in sorted(set(e)):
        m = e == k
        A_rows.append({"predictor": p, "evidence": NAMES[k], "code": k, "variants": int(m.sum()),
                       "P/LP": int((m & (y5 == 1)).sum()), "B/LB": int((m & (y5 == 0)).sum())})
A_dist = pd.DataFrame(A_rows)
# pooled likelihood ratios of each criterion (score at or beyond the threshold of that strength)
lr_rows = []
for p, th in THRESHOLDS.items():
    s = L5[p].to_numpy(float)
    for k, t in th["pp3"].items():
        m = s >= t; tpr = (m & (y5 == 1)).sum() / (y5 == 1).sum(); fpr = (m & (y5 == 0)).sum() / (y5 == 0).sum()
        lr_rows.append({"predictor": p, "criterion": NAMES[k], "threshold": t, "P/LP_meeting_%": 100 * tpr,
                        "B/LB_meeting_%": 100 * fpr, "LR": tpr / fpr if fpr > 0 else np.inf, "LR_required": LR_REQ[k]})
    for k, t in th["bp4"].items():
        m = s <= t; fnr = (m & (y5 == 1)).sum() / (y5 == 1).sum(); tnr = (m & (y5 == 0)).sum() / (y5 == 0).sum()
        lr_rows.append({"predictor": p, "criterion": NAMES[-k], "threshold": t, "P/LP_meeting_%": 100 * fnr,
                        "B/LB_meeting_%": 100 * tnr, "LR": tnr / fnr if fnr > 0 else np.inf, "LR_required": LR_REQ[k]})
A_lr = pd.DataFrame(lr_rows)
log("  pooled likelihood ratios in this benchmark (benign criteria: LR = B/LB share / P/LP share):")
log(A_lr.round(3).to_string(index=False))

# agreement between the two predictors
ea, er = E["AlphaMissense"].to_numpy(), E["REVEL"].to_numpy()
diff_strength = ea != er
opposite = (np.sign(ea) * np.sign(er)) < 0
one_none = (ea == 0) ^ (er == 0)
A_agree = {
    "variants": len(ea),
    "same evidence": int((~diff_strength).sum()),
    "different evidence": int(diff_strength.sum()),
    "opposite direction (PP3 vs BP4)": int(opposite.sum()),
    "evidence from one predictor only": int(one_none.sum()),
    "same direction, different strength": int((diff_strength & ~opposite & ~one_none).sum()),
}
for k, v in A_agree.items():
    log(f"  {k}: {v:,} ({100 * v / len(ea):.1f}%)")
ct = pd.crosstab(pd.Series(er, name="REVEL").map(NAMES), pd.Series(ea, name="AlphaMissense").map(NAMES))
order = [NAMES[k] for k in (3, 2, 1, 0, -1, -2, -3, -4) if NAMES[k] in set(ct.index) | set(ct.columns)]
ct = ct.reindex(index=[o for o in order if o in ct.index], columns=[o for o in order if o in ct.columns], fill_value=0)

# correctness of evidence direction (misleading = PP3 on B/LB, BP4 on P/LP)
corr_rows = []
for p in THRESHOLDS:
    e = E[p].to_numpy()
    corr_rows.append({
        "predictor": p,
        "P/LP with PP3 (any) %": 100 * ((e > 0) & (y5 == 1)).sum() / (y5 == 1).sum(),
        "P/LP with PP3_Moderate or stronger %": 100 * ((e >= 2) & (y5 == 1)).sum() / (y5 == 1).sum(),
        "B/LB with BP4 (any) %": 100 * ((e < 0) & (y5 == 0)).sum() / (y5 == 0).sum(),
        "B/LB with PP3 (misleading) n": int(((e > 0) & (y5 == 0)).sum()),
        "B/LB with PP3_Strong (misleading) n": int(((e >= 3) & (y5 == 0)).sum()),
        "P/LP with BP4 (misleading) n": int(((e < 0) & (y5 == 1)).sum()),
        "no evidence n": int((e == 0).sum()),
    })
A_corr = pd.DataFrame(corr_rows)
log(A_corr.round(2).to_string(index=False))
# among discordant-direction variants, which predictor pointed the right way
od = opposite
right_am = od & (((ea > 0) & (y5 == 1)) | ((ea < 0) & (y5 == 0)))
right_rv = od & (((er > 0) & (y5 == 1)) | ((er < 0) & (y5 == 0)))
log(f"  opposite-direction variants: AlphaMissense right in {int(right_am.sum()):,}, REVEL right in {int(right_rv.sum()):,}")
A_agree["opposite: AlphaMissense direction agrees with label"] = int(right_am.sum())
A_agree["opposite: REVEL direction agrees with label"] = int(right_rv.sum())

# per-gene calibration of the genome-wide PP3_Strong and BP4_Supporting thresholds
MIN_CLASS = 10
gl = L5.groupby(g_col)["label"].agg(n="size", npos="sum"); gl["nneg"] = gl["n"] - gl["npos"]
elig = gl.index[(gl["npos"] >= MIN_CLASS) & (gl["nneg"] >= MIN_CLASS)]
log(f"  genes with >= {MIN_CLASS} P/LP and >= {MIN_CLASS} B/LB variants: {len(elig):,}")
gc_rows = []
gene_rows = []
G5 = L5[L5[g_col].isin(elig)]
for p, th in THRESHOLDS.items():
    for crit, k in (("PP3_Strong", 3), ("PP3_Supporting", 1), ("BP4_Supporting", 1)):
        t = th["pp3"][k] if crit.startswith("PP3") else th["bp4"][k]
        meet = (G5[p] >= t) if crit.startswith("PP3") else (G5[p] <= t)
        a = meet[G5.label == 1].groupby(G5[g_col]).sum().reindex(elig, fill_value=0)   # P/LP meeting
        c = meet[G5.label == 0].groupby(G5[g_col]).sum().reindex(elig, fill_value=0)   # B/LB meeting
        n1, n0 = gl.loc[elig, "npos"], gl.loc[elig, "nneg"]
        if crit.startswith("PP3"):
            num, nnum, den, nden = a, n1, c, n0      # LR+ = P(meet|P)/P(meet|B)
        else:
            num, nnum, den, nden = c, n0, a, n1      # benign LR = P(meet|B)/P(meet|P)
        # Haldane-corrected log LR and Katz 95% CI
        lr = ((num + 0.5) / (nnum + 1)) / ((den + 0.5) / (nden + 1))
        se = np.sqrt(1 / (num + 0.5) - 1 / (nnum + 1) + 1 / (den + 0.5) - 1 / (nden + 1))
        hi = np.exp(np.log(lr) + 1.96 * se)
        req = LR_REQ[k]
        wrong_dir = (hi < 1)                          # criterion points the wrong way in this gene
        below_sup = (hi < LR_REQ[1])                  # not even supporting strength
        below_req = (hi < req)                        # demonstrably weaker than the strength it confers
        fpr = den / nden if crit.startswith("PP3") else num / nnum
        if crit == "PP3_Strong":
            gene_rows.extend({"predictor": p, "gene": gg, "P/LP": int(nnum[gg]), "B/LB": int(nden[gg]),
                              "P/LP meeting PP3_Strong": int(num[gg]), "B/LB meeting PP3_Strong": int(den[gg]),
                              "LR (Haldane)": float(lr[gg]), "upper 95% bound": float(hi[gg])}
                             for gg in below_req[below_req].index)
        gc_rows.append({"predictor": p, "criterion": crit, "threshold": t, "genes": len(elig),
                        "genes, upper 95% bound of LR below required": int(below_req.sum()),
                        "genes, upper bound below 2.08 (not even supporting)": int(below_sup.sum()),
                        "genes, upper bound below 1 (wrong direction)": int(wrong_dir.sum()),
                        "genes where >=10% of B/LB meet PP3_Strong": int((fpr >= 0.10).sum()) if crit == "PP3_Strong" else np.nan,
                        "genes where >=25% of B/LB meet PP3_Strong": int((fpr >= 0.25).sum()) if crit == "PP3_Strong" else np.nan,
                        "B/LB meeting PP3_Strong in these genes": int(den.sum()) if crit == "PP3_Strong" else np.nan,
                        "of which in the 10 genes with most": int(den.sort_values(ascending=False).head(10).sum()) if crit == "PP3_Strong" else np.nan,
                        "pooled LR in these genes": (num.sum() / nnum.sum()) / (den.sum() / nden.sum()) if den.sum() > 0 else np.inf})
A_gene = pd.DataFrame(gc_rows)
log(A_gene.to_string(index=False))

with pd.ExcelWriter(OUT / "TableS15_pp3_bp4_evidence.xlsx") as xw:
    pd.DataFrame({"note": [
        "Five-predictor layer (187,155 ClinVar missense variants). Evidence assigned with the ClinGen-calibrated score intervals listed in sheet 'thresholds'.",
        "LR, likelihood ratio: for PP3 criteria, share of P/LP meeting the criterion / share of B/LB meeting it; for BP4 criteria the inverse.",
        "Required LR by strength (Tavtigian et al. 2018): supporting 2.08, moderate 4.33, strong 18.7, very strong 350.",
        f"Per-gene analysis: genes with at least {MIN_CLASS} P/LP and {MIN_CLASS} B/LB variants; Haldane-corrected LR with Katz 95% CI.",
        "ClinVar labels can themselves use computational evidence, and the thresholds were calibrated partly on ClinVar variants; these are not independent validations."]}).to_excel(xw, "README", index=False)
    pd.DataFrame([{"predictor": p, "criterion": NAMES[k if d == "pp3" else -k], "threshold": v, "source": th["source"]}
                  for p, th in THRESHOLDS.items() for d in ("pp3", "bp4") for k, v in th[d].items()]).to_excel(xw, "thresholds", index=False)
    A_dist.to_excel(xw, "evidence_distribution", index=False)
    A_lr.to_excel(xw, "pooled_LR", index=False)
    ct.to_excel(xw, "REVEL_x_AlphaMissense")
    pd.DataFrame(list(A_agree.items()), columns=["quantity", "variants"]).to_excel(xw, "agreement", index=False)
    A_corr.to_excel(xw, "direction_by_label", index=False)
    A_gene.to_excel(xw, "per_gene_calibration", index=False)
    pd.DataFrame(gene_rows).to_excel(xw, "genes_PP3_Strong_below_strong", index=False)

# =============================================================================================
# B. Equal-gene AUROC: minimum gene size and precision weighting
# =============================================================================================
log("\n=== B. Equal-gene AUROC sensitivity")


def eg_variants(PG, preds):
    n, n1, n0 = PG["n"], PG["npos"], PG["nneg"]
    w_prec = 12 * n1 * n0 / (n + 1)           # inverse of the null variance of the per-gene AUROC
    specs = [("all genes with both classes (reference)", np.ones(len(PG), bool), None),
             (">=5 variants", (n >= 5).to_numpy(), None),
             (">=10 variants", (n >= 10).to_numpy(), None),
             (">=20 variants", (n >= 20).to_numpy(), None),
             (">=2 per class", ((n1 >= 2) & (n0 >= 2)).to_numpy(), None),
             (">=5 per class", ((n1 >= 5) & (n0 >= 5)).to_numpy(), None),
             ("precision-weighted (1/null variance)", np.ones(len(PG), bool), w_prec.to_numpy()),
             ("pair-weighted (= within-gene AUROC)", np.ones(len(PG), bool), (n1 * n0).to_numpy())]
    return specs


def eg_table(L, preds, pairs, nboot):
    PG = per_gene_auroc(L, preds)
    X = PG[preds].to_numpy(float)
    specs = eg_variants(PG, preds)
    idx = np.arange(len(PG))
    # gene-clustered bootstrap over ALL genes of the layer (genes without both classes contribute nothing)
    all_genes = L[g_col].unique(); pos = pd.Series(np.arange(len(all_genes)), index=all_genes)
    gi = pos.reindex(PG.index).to_numpy()
    boots = {name: [] for name, _, _ in specs}
    for b in range(nboot):
        cts = np.bincount(rng.integers(0, len(all_genes), len(all_genes)), minlength=len(all_genes))[gi]
        for name, m, w in specs:
            ww = cts * m * (1.0 if w is None else w)
            boots[name].append((ww @ X) / ww.sum())
    rows = []
    for name, m, w in specs:
        ww = m * (1.0 if w is None else w)
        v = (ww @ X) / ww.sum()
        B = np.array(boots[name])
        r = pd.Series(v, index=preds).rank(ascending=False, method="min").astype(int)
        lead = pd.Series(B.argmax(axis=1)).map(dict(enumerate(preds))).value_counts(normalize=True)
        row = {"design": name, "genes": int(m.sum()), "leader": preds[int(np.argmax(v))],
               "P(leader first)": float(lead.get(preds[int(np.argmax(v))], 0.0))}
        for p in preds:
            row[p] = v[preds.index(p)]; row[f"rank {p}"] = int(r[p])
        for a, b_ in pairs:
            d = B[:, preds.index(a)] - B[:, preds.index(b_)]
            row[f"{a} - {b_}"] = v[preds.index(a)] - v[preds.index(b_)]
            row[f"{a} - {b_} 95% CI"] = f"{np.percentile(d, 2.5):+.4f} to {np.percentile(d, 97.5):+.4f}"
        rows.append(row)
    return pd.DataFrame(rows), PG


B5, PG5 = eg_table(L5, P5, [("AlphaMissense", "REVEL")], args.boot)
log(B5[["design", "genes", "leader", "P(leader first)", "AlphaMissense", "REVEL", "AlphaMissense - REVEL",
        "AlphaMissense - REVEL 95% CI"] + [f"rank {p}" for p in P5]].round(4).to_string(index=False))
B12, PG12 = eg_table(L12, P12, [("ClinPred", "MetaRNN"), ("AlphaMissense", "REVEL")], args.boot)
log(B12[["design", "genes", "leader", "P(leader first)", "ClinPred", "MetaRNN", "ClinPred - MetaRNN",
         "ClinPred - MetaRNN 95% CI"]].round(4).to_string(index=False))
sizes = PG5["n"]
log(f"  five-predictor eligible genes: {len(PG5):,}; with 2-4 variants: {int((sizes < 5).sum()):,}; "
    f"with exactly one P/LP and one B/LB: {int(((PG5.npos == 1) & (PG5.nneg == 1)).sum()):,}")
with pd.ExcelWriter(OUT / "TableS16_equal_gene_sensitivity.xlsx") as xw:
    pd.DataFrame({"note": [
        "Equal-gene AUROC (unweighted mean of per-gene AUROCs) under minimum gene sizes, and weighted means.",
        "Precision weight: 12*nP*nN/(n+1), the inverse of the variance of a per-gene AUROC under the null; pair weight nP*nN reproduces the within-gene AUROC of the decomposition.",
        f"Intervals and P(leader first): gene-clustered bootstrap, {args.boot} replicates, seed {args.seed}."]}).to_excel(xw, "README", index=False)
    B5.to_excel(xw, "five_predictors", index=False)
    B12.to_excel(xw, "twelve_predictors", index=False)

# =============================================================================================
# C. Weighting diagnostic with leave-one-out gene means; size-corrected variance share
# =============================================================================================
log("\n=== C. Weighting diagnostic, leave-one-out gene means")
gk = L5[g_col].to_numpy()
codes, inv = np.unique(gk, return_inverse=True)
ng = np.bincount(inv)
C_rows = []
curves = {}
for p in ["AlphaMissense", "REVEL"]:
    s = L5[p].to_numpy(float); z = (s - s.mean()) / s.std()
    S = np.bincount(inv, weights=z); m_in = (S / ng)[inv]
    n_v = ng[inv]
    m_loo = np.where(n_v > 1, (S[inv] - z) / np.maximum(n_v - 1, 1), 0.0)   # singletons: global mean (0)
    r_in, r_loo = z - m_in, z - m_loo
    # one-way ANOVA variance components (unbalanced; Searle's n0) -> intraclass correlation
    k = len(ng); N = len(z)
    ssb = (ng * (S / ng) ** 2).sum() - N * z.mean() ** 2; ssw = ((z - m_in) ** 2).sum()
    msb, msw = ssb / (k - 1), ssw / (N - k)
    n0 = (N - (ng ** 2).sum() / N) / (k - 1)
    icc = (msb - msw) / (msb + (n0 - 1) * msw)
    multi = n_v > 1
    share_multi = np.var(m_in[multi]) / np.var(z[multi])
    row = {"predictor": p, "between-gene variance share (raw, all genes)": np.var(m_in) / np.var(z),
           "raw share, genes with >=2 variants": share_multi,
           "intraclass correlation (size-corrected)": icc,
           "gene mean only, in-sample": auroc(y5, m_in), "gene mean only, leave-one-out": auroc(y5, m_loo),
           "deviation only, in-sample": auroc(y5, r_in), "deviation only, leave-one-out": auroc(y5, r_loo)}
    ws = np.round(np.arange(0.5, 2.0001, 0.05), 2)
    cur = np.array([auroc(y5, np.round(m_loo + w * r_loo, 9)) for w in ws])
    curves[p] = pd.Series(cur, index=ws)
    row["LOO best w"] = float(ws[cur.argmax()]); row["LOO pooled AUROC at best w"] = float(cur.max())
    row["pooled AUROC at w=1"] = float(cur[list(ws).index(1.0)])
    C_rows.append(row)
C_tab = pd.DataFrame(C_rows)
log(C_tab.T.to_string())
with pd.ExcelWriter(OUT / "TableS17_weighting_loo.xlsx") as xw:
    pd.DataFrame({"note": [
        "Five-predictor layer. z: standardized score. In-sample gene mean includes the variant; leave-one-out (LOO) gene mean excludes it (singleton genes: global mean).",
        "Intraclass correlation: one-way random-effects ANOVA estimate, which corrects the between-gene share for the number of variants per gene.",
        "Weighting curve with LOO means: pooled AUROC of m_loo + w*(z - m_loo); w = 1 reproduces the original pooled AUROC. The best w is chosen with the labels (illustration only)."]}).to_excel(xw, "README", index=False)
    C_tab.to_excel(xw, "summary", index=False)
    pd.DataFrame(curves).rename_axis("w").to_excel(xw, "loo_curves")

# =============================================================================================
# D. Leader stability within each evaluation unit (from the design grid, Table S3)
# =============================================================================================
log("\n=== D. leader within each unit: see Table S3 (REVEL 9/9 pooled; AlphaMissense 6/9 equal-gene, "
    "REVEL 3/9 equal-gene with differences <= 0.0011) -- reported from the frozen grid, not recomputed here")

# =============================================================================================
# E. Training-set overlap, twelve-predictor layer
# =============================================================================================
log("\n=== E. Training-set overlap (twelve-predictor layer)")
y12 = L12["label"].to_numpy()
varity_train = (L12["VARITY_R"] != L12["VARITY_R_LOO"]).to_numpy()
post = (L12["first_in_clinvar"] > LANDMARK_ALL12).to_numpy()
log(f"  VARITY training variants (VARITY_R differs from VARITY_R_LOO): {int(varity_train.sum()):,} "
    f"({100 * varity_train.mean():.1f}%); first in ClinVar after {LANDMARK_ALL12.date()}: {int(post.sum()):,}")


def both_units(L, preds, label):
    y = L["label"].to_numpy()
    pooled = {p: auroc(y, L[p].to_numpy(float)) for p in preds}
    PG = per_gene_auroc(L, preds)
    eg = PG[preds].mean().to_dict()
    rp = pd.Series(pooled).rank(ascending=False, method="min").astype(int)
    re_ = pd.Series(eg).rank(ascending=False, method="min").astype(int)
    rows = []
    for p in preds:
        rows.append({"subset": label, "variants": len(L), "genes": L[g_col].nunique(), "P/LP %": 100 * y.mean(),
                     "genes with both classes": len(PG), "predictor": p, "pooled AUROC": pooled[p],
                     "pooled rank": int(rp[p]), "equal-gene AUROC": eg[p], "equal-gene rank": int(re_[p])})
    return pd.DataFrame(rows)


VL = L12.copy(); VL["VARITY_LOO"] = VL["VARITY_R_LOO"]
P12_loo = [p if p != "VARITY_R" else "VARITY_LOO" for p in P12]
subsets = [("twelve-predictor layer", L12, P12),
           ("VARITY leave-one-out scores", VL, P12_loo),
           ("excluding VARITY training variants", L12[~varity_train], P12),
           (f"first in ClinVar after {LANDMARK_ALL12.date()}", L12[post], P12),
           ("after 2023-09-22 and not VARITY training", L12[post & ~varity_train], P12)]
E_tab = pd.concat([both_units(d.reset_index(drop=True), pp, lab) for lab, d, pp in subsets], ignore_index=True)
for lab, d, pp in subsets:
    t = E_tab[E_tab.subset == lab]
    lp = t.loc[t["pooled rank"] == 1, "predictor"].tolist(); le = t.loc[t["equal-gene rank"] == 1, "predictor"].tolist()
    log(f"  {lab}: n={len(d):,}; pooled leader {lp} ({t['pooled AUROC'].max():.4f}); equal-gene leader {le} ({t['equal-gene AUROC'].max():.4f})")
    log("     " + "; ".join(f"{r.predictor} {r['pooled AUROC']:.4f}/{r['equal-gene AUROC']:.4f}" for _, r in t.sort_values("pooled rank").iterrows()))
with pd.ExcelWriter(OUT / "TableS18_training_overlap.xlsx") as xw:
    pd.DataFrame({"note": [
        "Twelve-predictor layer (175,148 variants). VARITY training variants are those whose VARITY_R score in dbNSFP differs from VARITY_R_LOO (the leave-one-out score distributed for training variants).",
        f"Variants first recorded in ClinVar after {LANDMARK_ALL12.date()} entered ClinVar after all twelve predictors were published, so they cannot be in any ClinVar-derived training set; they can still be in non-ClinVar training data (for example HGMD, used by REVEL).",
        "Training sets of ClinPred, MetaRNN and REVEL were not available in this analysis; run exclude_training_variants.py with those lists when obtained."]}).to_excel(xw, "README", index=False)
    E_tab.to_excel(xw, "both_units", index=False)

(OUT / "c18_output.txt").write_text("\n".join(log_lines) + "\n")
print(f"\nwritten: {OUT}/TableS15-S18 and c18_output.txt")
