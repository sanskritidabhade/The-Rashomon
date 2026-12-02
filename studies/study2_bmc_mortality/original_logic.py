"""Study 2 (Guo et al. 2025, BMC Public Health) - authors' preprocessing, transcribed.

The authors shared 31 Jupyter notebooks (github.com/star445192445/Process-NHANES-raw-data,
commit ca00a22). We read every notebook and copied its logic into this one script,
keeping their rules exactly, including the odd ones (marked "AUTHOR QUIRK").
Only three kinds of changes were made:
  1. Hard-coded Windows paths (E:/work/Paper/NHANES/...) -> local paths.
  2. Chained in-place edits like df['x'].replace(..., inplace=True) are written as
     df['x'] = df['x'].replace(...). This is what the authors' code did in pandas 1.x;
     in pandas 3.0 the chained form silently does nothing (see obstacle log).
  3. Intermediate Excel files are kept in memory instead of being written and read back.

Usage: python original_logic.py <raw_nhanes_dir> <mortality_csv_dir> <out_dir>
Output: <out_dir>/0708data.csv, 0910data.csv, 0708-0910data.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RAW, MORT, OUT = (Path(p) for p in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)


def xpt(name):
    return pd.read_sas(RAW / name)


# ---------- one notebook per function ----------

def blood_pressure(s):
    q = xpt(f"BPQ_{s}.XPT")[["SEQN", "BPQ020"]].copy()
    q["BPQ020"] = q["BPQ020"].replace([7, 9], np.nan)
    e = xpt(f"BPX_{s}.XPT")[["SEQN", "BPXSY1", "BPXSY2", "BPXSY3", "BPXDI1", "BPXDI2", "BPXDI3"]].copy()
    e["systolic blood"] = e[["BPXSY1", "BPXSY2", "BPXSY3"]].mean(axis=1)
    e["diastoloc blood"] = e[["BPXDI1", "BPXDI2", "BPXDI3"]].mean(axis=1)
    df = pd.merge(q, e, on="SEQN", how="outer")

    def judge(x):
        if x["BPQ020"] == 1:
            return 1
        if pd.isna(x["BPQ020"]):
            if pd.isna(x["systolic blood"]) | pd.isna(x["diastoloc blood"]):
                return np.nan
            return 1 if (x["systolic blood"] > 140) | (x["diastoloc blood"] > 90) else 0
        return 1 if (x["systolic blood"] > 140) | (x["diastoloc blood"] > 90) else 0

    df["hypertension_level"] = df.apply(judge, axis=1)
    return df


def body_measure(s):
    return xpt(f"BMX_{s}.XPT")[["SEQN", "BMXBMI"]]


def cholesterol(s):
    hdl = xpt(f"HDL_{s}.XPT")[["SEQN", "LBDHDDSI"]]
    tc = xpt(f"TCHOL_{s}.XPT")[["SEQN", "LBDTCSI"]]
    df = pd.merge(hdl, tc, on="SEQN", how="outer")
    if s == "E":  # only the 2007-08 notebook reads triglycerides (not used in the final features)
        df = pd.merge(df, xpt(f"TRIGLY_{s}.XPT")[["SEQN", "LBDTRSI"]], on="SEQN", how="outer")
    df["non_HDL"] = df["LBDTCSI"] - df["LBDHDDSI"]
    return df


def crp(s):
    return xpt(f"CRP_{s}.XPT")[["SEQN", "LBXCRP"]]


def demographic(s):
    df = xpt(f"DEMO_{s}.XPT")[["SEQN", "RIDAGEYR", "RIAGENDR", "RIDRETH1", "DMDEDUC2", "INDFMPIR"]].copy()
    df["DMDEDUC2"] = df["DMDEDUC2"].replace([7, 9], np.nan)
    return df


def diabetes(s):
    d = xpt(f"DIQ_{s}.XPT")[["SEQN", "DIQ010"]].copy()
    d["DIQ010"] = d["DIQ010"].replace([7, 9], np.nan)
    o = xpt(f"OGTT_{s}.XPT")[["SEQN", "LBDGLTSI"]]
    g = xpt(f"GLU_{s}.XPT")[["SEQN", "LBDGLUSI"]]
    df = pd.merge(d, pd.merge(g, o, on="SEQN", how="outer"), on="SEQN", how="outer")

    def rules(x, judge):
        # AUTHOR QUIRK: conditions use "or", so one normal value (e.g. OGTT < 7.8)
        # gives "no diabetes" even if the other value is high; this also overrides
        # a self-reported "no"/"borderline" answer.
        G, T = x["LBDGLUSI"], x["LBDGLTSI"]
        if (G < 6.1) | (T < 7.8):
            return 0
        elif (6.1 < G < 6.9) | (T < 7.8):
            return 2
        elif (G < 7) | (7.8 < T < 11.0):
            return 2
        elif (G >= 7) | (7.8 < T >= 11.1):
            return 1
        return judge

    def judge(x):
        if x["DIQ010"] == 1:
            return 1
        if pd.isna(x["DIQ010"]):
            if pd.isna(x["LBDGLUSI"]) | pd.isna(x["LBDGLTSI"]):
                return np.nan
            return rules(x, np.nan)
        j = 0 if x["DIQ010"] == 2 else (2 if x["DIQ010"] == 3 else np.nan)
        return rules(x, j)

    df["diabetes_level"] = df.apply(judge, axis=1)
    return df


def hei_score(s, cyc):
    """Diet notebook: FPED food groups + HEI-2015-style scoring."""
    d1 = xpt(f"DR1IFF_{s}.XPT")
    d2 = xpt(f"DR2IFF_{s}.XPT")
    fped = pd.read_excel(RAW / f"FPED_{cyc}.xls")
    cols = ['F_TOTAL (cup eq.)', 'F_JUICE (cup eq.)', 'V_TOTAL (cup eq.)', 'V_DRKGR (cup eq.)',
            'PF_LEGUMES (oz. eq.)', 'G_WHOLE (oz. eq.)', 'G_REFINED (oz. eq.)', 'D_TOTAL (cup eq.)',
            'PF_SEAFD_HI (oz. eq.)', 'PF_SEAFD_LOW (oz. eq.)', 'PF_TOTAL (oz. eq.)',
            'PF_NUTSDS (oz. eq.)', 'PF_SOY (oz. eq.)', 'ADD_SUGARS (tsp. eq.)']
    short = [c.split(" ")[0] for c in cols]
    fped = fped[["FOODCODE"] + cols]

    ind = pd.concat([d1, d2]).reset_index(drop=True)
    ind = ind[["SEQN", "DR1IFDCD", "DR2IFDCD", "DR1IGRMS", "DR2IGRMS"]].fillna(0)
    ind["DRIGRMS"] = ind["DR1IGRMS"] + ind["DR2IGRMS"]
    ind["DRIGRMS/100"] = ind["DRIGRMS"] / 100
    ind["DRIFDCD"] = ind["DR1IFDCD"] + ind["DR2IFDCD"]
    m = pd.merge(ind[["SEQN", "DRIGRMS", "DRIGRMS/100", "DRIFDCD"]], fped,
                 left_on="DRIFDCD", right_on="FOODCODE", how="left")
    t = pd.DataFrame({"SEQN": m["SEQN"], "FOODCODE": m["FOODCODE"]})
    for a, c in zip(short, cols):
        t[a] = m["DRIGRMS/100"] * m[c]
    # AUTHOR QUIRK: both days are summed and divided by 2, even for people with one recall day
    dga = t.groupby("SEQN").sum().drop("FOODCODE", axis=1) / 2

    t1, t2 = xpt(f"DR1TOT_{s}.XPT"), xpt(f"DR2TOT_{s}.XPT")
    tot = pd.concat([t1, t2]).reset_index(drop=True)
    f = ["SEQN", "DR1TKCAL", "DR2TKCAL", "DR1TMFAT", "DR2TMFAT", "DR1TPFAT", "DR2TPFAT",
         "DR1TSFAT", "DR2TSFAT", "DR1TSODI", "DR2TSODI"]
    tot = tot[f].fillna(0)
    tt = pd.DataFrame({"SEQN": tot["SEQN"]})
    for v in ["TKCAL", "TMFAT", "TPFAT", "TSFAT", "TSODI"]:
        tt["DR" + v] = tot["DR1" + v] + tot["DR2" + v]
    tt = tt.groupby("SEQN").sum() / 2
    h = pd.merge(dga, tt, on="SEQN", how="left").reset_index(drop=False)
    kcal = h["DRTKCAL"]

    def up(v, mx, mn, pts):
        v = np.asarray(v, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(v >= mx, pts, np.where(v <= mn, 0, pts * (v - mn) / (mx - mn)))

    def down(v, mx, mn, pts):
        v = np.asarray(v, dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(v <= mn, pts, np.where(v >= mx, 0, pts * (mx - v) / (mx - mn)))

    with np.errstate(invalid="ignore", divide="ignore"):
        sc = pd.DataFrame({"SEQN": h["SEQN"]})
        sc["Total Fruits"] = up(h["F_TOTAL"] * 1000 / kcal, 0.8, 0, 5)
        sc["Whole Fruit"] = up((h["F_TOTAL"] - h["F_JUICE"]) * 1000 / kcal, 0.4, 0, 5)
        sc["Total Vegetables"] = up((h["V_TOTAL"] + h["PF_LEGUMES"]) * 1000 / kcal, 1.1, 0, 5)
        sc["Greens and Beans"] = up((h["V_DRKGR"] + h["PF_LEGUMES"]) * 1000 / kcal, 0.2, 0, 5)
        sc["Whole Grains"] = up(h["G_WHOLE"] * 1000 / kcal, 1.5, 0, 10)
        sc["Dairy"] = up(h["D_TOTAL"] * 1000 / kcal, 1.3, 0, 10)
        sc["Total Protein"] = up(h["PF_TOTAL"] * 1000 / kcal, 2.5, 0, 5)
        sc["Seafood and Plant Proteins"] = up((h["PF_SEAFD_HI"] + h["PF_SEAFD_LOW"] + h["PF_LEGUMES"]) * 1000 / kcal, 0.8, 0, 5)
        sc["Fatty Acids"] = up((h["DRTMFAT"] + h["DRTPFAT"]) / h["DRTSFAT"], 2.5, 1.2, 10)
        sc["Refined Grains"] = down(h["G_REFINED"] * 1000 / kcal, 4.3, 1.8, 10)
        sc["Sodium"] = down(h["DRTSODI"] * 1000 / kcal, 2.0, 1.1, 10)
        sc["Added Sugars"] = down(h["ADD_SUGARS"] * 16 / kcal, 0.26, 0.065, 10)
        sc["Saturated Fats"] = down(h["DRTSFAT"] * 9 / kcal, 0.16, 0.08, 10)
    sc["diet_score"] = sc.drop(labels="SEQN", axis=1).sum(axis=1)
    return sc


def hba1c(s):
    return xpt(f"GHB_{s}.XPT")


def medical_conditions(s):
    df = xpt(f"MCQ_{s}.XPT")[["SEQN", "MCQ300A", "MCQ300C", "MCQ220", "MCQ160C", "MCQ160F"]].copy()
    df["MCQ300A"] = df["MCQ300A"].replace([7, 9], np.nan)
    df["MCQ300C"] = df["MCQ300C"].replace([7, 9], np.nan)
    df["MCQ220"] = df["MCQ220"].replace([7, 9], np.nan)
    if s == "E":  # AUTHOR QUIRK: only the 2007-08 notebook sets missing/unknown CHD and stroke to "no"
        df["MCQ160C"] = df["MCQ160C"].replace([7, 9], 2).fillna(2)
        df["MCQ160F"] = df["MCQ160F"].replace([7, 9], 2).fillna(2)
    return df


def mental(s):
    df = xpt(f"DPQ_{s}.XPT").dropna(axis=0).astype("int")
    q = [f"DPQ0{i}0" for i in range(1, 10)]
    drop_index = df[(df[q] == 9).any(axis=1)].index
    # AUTHOR QUIRK: drop_index.append(...) for answers of 7 is never assigned, so 7s stay in
    df = df.drop(drop_index).drop("DPQ100", axis=1)
    df = df.set_index("SEQN")
    df["score"] = df.sum(axis=1)
    levels, level = [], None
    for i in df["score"].tolist():
        if i <= 4:
            level = 0
        elif i <= 9:
            level = 1
        elif i <= 14:
            level = 2
        elif i > 15:
            level = 3
        # AUTHOR QUIRK: a score of exactly 15 keeps the previous person's level
        levels.append(level)
    df["mental_level"] = levels
    return df.reset_index(drop=False)


def mortality(cyc):
    name = {"0708": "NHANES_07-08_mortality.csv", "0910": "NHANES_09-10_mortality.csv"}[cyc]
    df = pd.read_csv(MORT / name, index_col=0)
    df = df[df["eligstat"] == 1].rename(columns={"seqn": "SEQN"}).copy()
    df["ucod_leading"] = df["ucod_leading"].fillna(0)
    df["follow_year"] = df["permth_int"] / 12
    return df


def physical(s):
    f = ["SEQN", "PAQ605", "PAQ610", "PAD615", "PAQ620", "PAQ625", "PAD630", "PAQ650", "PAQ655", "PAD660",
         "PAQ665", "PAQ670", "PAD675", "PAQ635", "PAQ640", "PAD645", "PAD680"]
    # AUTHOR QUIRK: missing -> 0 and "refused/don't know" codes (77, 99, 7777, 9999) are not
    # removed before the minutes are multiplied
    p = xpt(f"PAQ_{s}.XPT")[f].fillna(0)
    out = pd.DataFrame({"SEQN": p["SEQN"]})
    out["moderate"] = p["PAQ625"] * p["PAD630"] + p["PAQ670"] * p["PAD675"] + p["PAQ640"] * p["PAD645"]
    out["vigorous"] = p["PAQ610"] * p["PAD615"] + p["PAQ655"] * p["PAD660"]
    out["equal minutes"] = out["moderate"] + 2 * out["vigorous"]
    out["Sedentary minutes"] = p["PAD680"]
    em = out["equal minutes"]
    out["physical_level"] = np.select([em == 0, em < 150, em <= 300, em > 300], [0, 1, 2, 3])
    out["Sedentary_minutes"] = p["PAD680"].replace([9999, 7777], np.nan)
    return out


def sleep(s):
    df = xpt(f"SLQ_{s}.XPT")[["SEQN", "SLD010H"]].copy()

    def ev(x):
        h = x["SLD010H"]
        if (h <= 5) | (h >= 10):
            return 0
        elif 6 <= h <= 8:
            return 2
        return 1  # AUTHOR QUIRK: missing sleep (NaN) ends up here as "intermediate"

    df["sleep_level"] = df.apply(ev, axis=1)
    return df


def smoking(s):
    df = xpt(f"SMQ_{s}.XPT")[["SEQN", "SMQ020", "SMQ040"]].copy()

    def f(x):
        if x["SMQ020"] == 2:
            return 0
        if x["SMQ040"] == 3:
            return 1
        if (x["SMQ040"] == 1) | (x["SMQ040"] == 2):
            return 2
        return np.nan

    df["smoking_status"] = df.apply(f, axis=1)
    return df


def alcohol(s):
    df = xpt(f"ALQ_{s}.XPT").loc[:, ["SEQN", "ALQ120Q", "ALQ120U", "ALQ130", "ALQ101"]]
    df = df.replace([777, 999, 7, 9], np.nan)

    def calc(x):
        if x["ALQ101"] == 2:
            drinks = 0
        else:
            num = x["ALQ120Q"] * x["ALQ120U"]  # AUTHOR QUIRK: frequency is multiplied by the unit code
            if x["ALQ120U"] == 1:
                num = num * 52
            elif x["ALQ120U"] == 2:
                num = num * 12
            elif x["ALQ120U"] == 3:
                num = num * 1
            drinks = num * x["ALQ130"] / 365
        return drinks * 14

    df["drinks"] = df.apply(calc, axis=1)
    return df[["SEQN", "drinks"]]


FEATURES = ["SEQN", "hypertension_level", "BMXBMI", "non_HDL", "LBXCRP", "RIDAGEYR", "RIAGENDR", "RIDRETH1",
            "DMDEDUC2", "INDFMPIR", "diabetes_level", "diet_score", "MCQ300A", "MCQ300C", "mental_level",
            "mortstat", "ucod_leading", "follow_year", "physical_level", "Sedentary_minutes", "sleep_level",
            "drinks", "smoking_status", "equal minutes", "LBXGH", "MCQ220", "MCQ160C", "MCQ160F"]


def build_cycle(cyc, s):
    parts = [blood_pressure(s), body_measure(s), cholesterol(s), crp(s), demographic(s), diabetes(s),
             hei_score(s, cyc), medical_conditions(s), mental(s), physical(s), sleep(s), alcohol(s),
             smoking(s), hba1c(s)]
    data = mortality(cyc)
    for p in parts:
        data = pd.merge(left=data, right=p, on="SEQN", how="outer")
    data = data[FEATURES]
    return data[pd.notna(data["mortstat"])]


if __name__ == "__main__":
    d0708 = build_cycle("0708", "E")
    d0910 = build_cycle("0910", "F")
    d0708.to_csv(OUT / "0708data.csv")
    d0910.to_csv(OUT / "0910data.csv")
    both = pd.concat([d0708, d0910], axis=0).reset_index(drop=True)
    both.to_csv(OUT / "0708-0910data.csv")
    print("0708:", d0708.shape, "0910:", d0910.shape, "combined:", both.shape)
