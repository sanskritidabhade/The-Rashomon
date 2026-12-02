"""The Rashomon - research demo (P5 final).

Run from the repo root:   streamlit run app/app.py
The app never retrains a model. It reads saved outputs and saved models.
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from rashomon import rules  # noqa: E402
from rashomon.build import build_all, models_ok  # noqa: E402
from rashomon.profiles import VALID_RANGES, load_models  # noqa: E402

st.set_page_config(page_title="The Rashomon - CVD model disagreement", layout="wide")


@st.cache_resource
def ensure_models():
    """Saved models only load on the Python/library versions that built them.
    On a new computer, rebuild them once (same data, same seeds) before anything is shown."""
    if not models_ok():
        with st.spinner("First start on this computer: building the Study 1 models "
                        "(about 1 minute, only happens once)..."):
            build_all(verbose=False)
            st.cache_data.clear()
    return True


ensure_models()

OUT = ROOT / "outputs"


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_json(path):
    return json.loads(Path(path).read_text())


@st.cache_resource
def get_models():
    return load_models(ROOT / "models" / "study1")


manifests = {p.stem: load_json(p) for p in sorted((ROOT / "manifests").glob("*.json"))}
status = load_csv(OUT / "reproduction_status.csv")

st.title("The Rashomon: do equally good heart-risk models agree?")
st.warning("**Research demo only - not a medical tool.** All profiles are synthetic. "
           "No personal data is collected or stored. Cutoffs (0.50, 0.20) are research "
           "conventions, not clinical thresholds.")

# ------------------------------------------------------------------ sidebar
st.sidebar.header("1. Choose a study")
labels = {k: f"{m['short_name']}  [{m['status']}]" for k, m in manifests.items()}
study_key = st.sidebar.radio("Study", list(manifests), format_func=lambda k: labels[k])
man = manifests[study_key]

st.sidebar.markdown("---")
st.sidebar.markdown("**Outcome predicted:**  \n" + man["outcome"])
st.sidebar.markdown(f"**Data:** {man['dataset']}")

if man.get("mode") == "summary":
    # Studies 2 and 3 (P5): no what-if models, only saved test-set results and reproduction evidence
    st.header(man["short_name"])
    row = status[status["study_id"] == study_key]
    tab_test2, tab_repro2 = st.tabs(["Test-set disagreement", "Reproduction evidence"])
    for label, rel in man["outputs"].items():
        summ = load_json(ROOT / rel / "disagreement_summary.json")
        perf2 = load_csv(ROOT / rel / "model_performance.csv")
        with tab_test2:
            st.subheader(f"{label}: do the comparable models agree on held-out cases?")
            st.caption(summ["outcome"])
            c = st.columns(4)
            c[0].metric("Held-out test cases", summ["n_test"])
            c[1].metric("Comparable models", len(summ["eligible_models"]))
            c[2].metric("Cases with different labels", f"{summ['label_disagreement_rate']:.1%}")
            c[3].metric("Cases with prob. spread >= 0.20", f"{summ['share_spread_ge_0.20']:.1%}")
            st.markdown(f"Among test cases where the outcome **really happened**, the comparable models "
                        f"split on **{summ['disagreement_among_true_cvd_cases']:.1%}**.")
            if len(summ["eligible_models"]) < 2:
                st.info("Only one model is within 0.02 of the best, so there is no comparable set here.")
            st.dataframe(perf2, hide_index=True, width="stretch")
            if summ["pairwise_label_disagreement"]:
                st.dataframe(pd.Series(summ["pairwise_label_disagreement"], name="share of test cases"),
                             width="stretch")
            st.markdown("---")
    with tab_repro2:
        st.subheader("Did the published results reproduce?")
        if len(row):
            r = row.iloc[0]
            st.markdown(f"**Status: {r['status']}** - {r['notes']}")
        for rel in man.get("audit_files", []):
            st.markdown(f"`{rel}`")
            st.dataframe(load_csv(ROOT / rel), hide_index=True, width="stretch")
        obs = load_csv(OUT / "obstacle_log.csv")
        st.markdown("**Obstacle log for this study:**")
        st.dataframe(obs[obs["study"] == man["log_name"]], hide_index=True, width="stretch")
    st.stop()

if not man.get("demo_available"):
    st.header(man["short_name"])
    st.info(f"**Status: {man['status']}.** Comparable models for this study are not built yet, "
            "so the app does not show predictions for it. Results from different studies are "
            "never combined, because each study predicts a different outcome.")
    row = status[status["study_id"] == study_key]
    if len(row):
        st.subheader("Reproduction progress so far")
        st.table(row.drop(columns=["study_id"]).T.rename(columns=lambda c: "value"))
    st.stop()

summary = load_json(OUT / "study1" / "disagreement_summary.json")
profiles = load_csv(OUT / "study1" / "synthetic_profiles.csv")
spred = load_csv(OUT / "study1" / "synthetic_predictions.csv")
perf = load_csv(OUT / "study1" / "model_performance.csv")
audit_path = OUT / "study1" / "reproduction_audit.csv"
feats = summary["features"]

st.sidebar.header("2. Choose a synthetic profile")
pid = st.sidebar.selectbox(
    "Profile", profiles["profile_id"],
    format_func=lambda p: f"{p} - {profiles.set_index('profile_id').loc[p, 'description']}")

tab_case, tab_whatif, tab_test, tab_repro = st.tabs(
    ["Case view", "What-if (edit a profile)", "Test-set disagreement", "Reproduction evidence"])


def show_decision(table: pd.DataFrame, decision: dict):
    """Render model outputs + warning + consensus. Uses text and icons, not colour alone."""
    show = table.copy()
    show["label at 0.50"] = show["label_at_0.5"].map({1: "CVD (1)", 0: "No CVD (0)"})
    st.dataframe(show[["model", "raw_score", "label at 0.50", "calibrated_prob"]]
                 .rename(columns={"raw_score": "raw score (balanced training)",
                                  "calibrated_prob": "calibrated probability"}),
                 hide_index=True, width="stretch")
    st.bar_chart(show.set_index("model")[["calibrated_prob"]], horizontal=True,
                 x_label="calibrated probability", y_label="")
    if decision["warning"]:
        st.error("**DISAGREEMENT WARNING** - " + decision["reason"])
    else:
        st.success("**Models agree** - all comparable models give the same label and their "
                   "calibrated probabilities are within 0.20.")
    if decision.get("consensus") is not None:
        st.metric("Consensus (mean calibrated probability)", f"{decision['consensus']:.3f}",
                  help="Shown only because >= 2 models predict the same outcome and passed the "
                       "calibration check (ECE <= 0.10, Brier <= prevalence baseline).")
    else:
        st.info("Combined number withheld: " + decision["reason"])


with tab_case:
    st.subheader(f"Profile {pid} ({man['short_name']})")
    prof = profiles.set_index("profile_id").loc[pid]
    st.caption(prof["description"])
    key = [f for f in ["Age", "BMI", "Waist_circ", "Systolic_BP", "Diastolic_BP",
                       "Total_Cholesterol", "C_Reactive", "Vitamin_B12"] if f in feats]
    st.table(prof[key].astype(float).map(lambda v: f"{v:.1f}").to_frame("value").T)
    with st.expander("All features of this profile"):
        st.dataframe(prof[feats].to_frame("value"))
    t = spred[spred["profile_id"] == pid]
    first = t.iloc[0]
    decision = {"warning": bool(first["warning"]), "reason": first["reason"],
                "consensus": None if pd.isna(first["consensus"]) else float(first["consensus"])}
    st.markdown(f"**{len(t)} comparable models** (validation AUROC within "
                f"{rules.SIMILAR_PERF_TOL} of the best). Values below are read from saved "
                "evaluation files.")
    show_decision(t, decision)

with tab_whatif:
    st.subheader("Change a few values and re-score with the saved models")
    st.caption("Starts from the selected synthetic profile. Models are loaded from disk; "
               "nothing is retrained and nothing you type is saved.")
    base = profiles.set_index("profile_id").loc[pid, feats].astype(float).to_dict()
    cols = st.columns(4)
    edited, errors = dict(base), []
    for i, f in enumerate([f for f in VALID_RANGES if f in feats]):
        lo, hi = VALID_RANGES[f]
        txt = cols[i % 4].text_input(f"{f} ({lo}-{hi})", value=f"{base[f]:.1f}", key=f"wi_{f}")
        try:
            v = float(txt)
            if not lo <= v <= hi:
                errors.append(f"{f} must be between {lo} and {hi} (you entered {v}).")
            edited[f] = v
        except ValueError:
            errors.append(f"{f}: '{txt}' is not a number.")
    if errors:
        for e in errors:
            st.error(e)
        st.stop()
    models = get_models()
    elig = summary["eligible_models"]
    x = pd.DataFrame([edited])[feats]
    raw = {m: float(models[m]["model"].predict_proba(x)[:, 1][0]) for m in elig}
    cal = {m: float(models[m]["calibrator"].predict([raw[m]])[0]) for m in elig}
    d = rules.case_decision(raw, cal, same_target=True, calibration_ok=summary["calibration_ok"])
    tbl = pd.DataFrame({"model": elig, "raw_score": [round(raw[m], 4) for m in elig],
                        "label_at_0.5": [int(raw[m] >= 0.5) for m in elig],
                        "calibrated_prob": [round(cal[m], 4) for m in elig]})
    show_decision(tbl, d)

with tab_test:
    st.subheader("How often do the comparable models disagree on real held-out cases?")
    c = st.columns(4)
    c[0].metric("Held-out test cases", summary["n_test"])
    c[1].metric("Comparable models", len(summary["eligible_models"]))
    c[2].metric("Cases with different labels", f"{summary['label_disagreement_rate']:.1%}")
    c[3].metric("Cases with prob. spread >= 0.20", f"{summary['share_spread_ge_0.20']:.1%}")
    st.markdown(f"Among test cases that **really had CVD**, the models split on "
                f"**{summary['disagreement_among_true_cvd_cases']:.1%}**.")
    st.markdown("**All candidate models** (selection uses validation AUROC only):")
    st.dataframe(perf, hide_index=True, width="stretch")
    st.markdown("**Pairwise label disagreement between comparable models:**")
    st.dataframe(pd.Series(summary["pairwise_label_disagreement"], name="share of test cases"),
                 width="stretch")

with tab_repro:
    st.subheader("Did the published results reproduce?")
    row = status[status["study_id"] == study_key].iloc[0]
    st.markdown(f"**Status: {row['status']}** - {row['notes']}")
    if audit_path.exists():
        st.dataframe(load_csv(audit_path), hide_index=True, width="stretch")
    obs = OUT / "obstacle_log.csv"
    if obs.exists():
        st.markdown("**Obstacle log (all studies):**")
        st.dataframe(load_csv(obs), hide_index=True, width="stretch")
