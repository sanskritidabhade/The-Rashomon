"""Study 3 (Hasan & Dhrubo 2026, Scientific Reports) - TabPFN stream.

Source: authors' Colab chain. The starting notebook linked from the GitHub README only does
clustering; the TabPFN cell is in the 5th linked notebook (Drive id 11bDv8obml4qHmCoT4-E0sGvnzQy3r8VV).
Their steps (cells 5, 7, 31):
    df = read_csv('combined_statslogExcluded_SMOTE_GenderBalancedWithCTGAN.csv')
    train_test_split(X, y, stratify=y, test_size=0.2, random_state=123)
    TabPFNClassifier(device="cpu").fit(...).predict(...)
Reported output: accuracy 0.9029, F1 0.9202 (paper Table 5: accuracy 0.90).
Environment pinned to what the notebook output shows: Python 3.11, tabpfn 2.0.8, torch 2.6.0,
scikit-learn 1.6.1, pandas 2.2.2.

Part A repeats their run exactly. Part B checks the split seed. Part C is our extra check:
the authors split AFTER SMOTE and CTGAN, so synthetic rows made from test patients can sit in
the training set. We split the real data first and oversample the training part only.

Usage: python run_tabpfn.py <drive_dir> <out_dir>
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier

os.environ["TABPFN_ALLOW_CPU_LARGE_DATASET"] = "1"
DRIVE, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)


def fit_eval(Xtr, ytr, Xte, yte, label, seed=None):
    t0 = time.time()
    m = TabPFNClassifier(device="cpu", random_state=0)
    m.fit(Xtr, ytr)
    proba_all = m.predict_proba(Xte)
    pred = m.classes_[proba_all.argmax(axis=1)]  # same as m.predict(); one forward pass instead of two
    proba = proba_all[:, 1]
    r = {"run": label, "split_seed": seed, "n_train": len(Xtr), "n_test": len(Xte),
         "accuracy": round(accuracy_score(yte, pred), 4), "f1": round(f1_score(yte, pred), 4),
         "recall": round(recall_score(yte, pred), 4), "auc": round(roc_auc_score(yte, proba), 4),
         "seconds": round(time.time() - t0, 1)}
    print(r, flush=True)
    return r, pred, proba


rows = []
df = pd.read_csv(DRIVE / "[4]combined_statslogExcluded_SMOTE_GenderBalancedWithCTGAN.csv")
X, y = df.drop("target", axis=1), df["target"]

# Part A: exact repeat of the authors' cell
Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.2, random_state=123)
r, pred, proba = fit_eval(Xtr, ytr, Xte, yte, "A_authors_exact", 123)
r["paper_accuracy"], r["notebook_accuracy"], r["notebook_f1"] = 0.90, 0.9029, 0.9202
rows.append(r)
pd.DataFrame({"row": Xte.index, "y": yte.values, "pred": pred, "proba": proba}).to_csv(
    OUT / "test_predictions_authors_split.csv", index=False)

# How many test rows are real patients (exact match in the original combined data)?
orig = pd.read_csv(DRIVE / "[2]combined_statslogExcluded.csv")
key = lambda d: d.round(4).astype(str).agg("|".join, axis=1)
real_keys = set(key(orig.drop("target", axis=1)))
te_real = key(Xte).isin(real_keys).values
acc_real = accuracy_score(yte[te_real], pred[te_real])
acc_syn = accuracy_score(yte[~te_real], pred[~te_real]) if (~te_real).any() else None
rows.append({"run": "A_authors_exact_real_rows_only", "split_seed": 123, "n_test": int(te_real.sum()),
             "accuracy": round(acc_real, 4)})
rows.append({"run": "A_authors_exact_synthetic_rows_only", "split_seed": 123, "n_test": int((~te_real).sum()),
             "accuracy": round(acc_syn, 4) if acc_syn is not None else None})

# Part B: same pipeline, other split seeds
for s in [1, 2, 3]:
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, test_size=0.2, random_state=s)
    rows.append(fit_eval(Xtr, ytr, Xte, yte, "B_other_split_seed", s)[0])

# Part C: leakage-free check - split the real data first, SMOTE on the training part only
Xo, yo = orig.drop("target", axis=1), orig["target"]
for s in [123, 1, 2]:
    Xtr, Xte, ytr, yte = train_test_split(Xo, yo, stratify=yo, test_size=0.2, random_state=s)
    Xtr_s, ytr_s = SMOTE(random_state=s).fit_resample(Xtr, ytr)
    rows.append(fit_eval(Xtr_s, ytr_s, Xte, yte, "C_split_first_real_test_only", s)[0])

res = pd.DataFrame(rows)
res.to_csv(OUT / "tabpfn_results.csv", index=False)
summary = {
    "authors_exact_accuracy": float(res.loc[res.run == "A_authors_exact", "accuracy"].iloc[0]),
    "other_seeds_accuracy_mean": round(res.loc[res.run == "B_other_split_seed", "accuracy"].mean(), 4),
    "other_seeds_accuracy_range": [float(res.loc[res.run == "B_other_split_seed", "accuracy"].min()),
                                   float(res.loc[res.run == "B_other_split_seed", "accuracy"].max())],
    "leakage_free_accuracy_mean": round(res.loc[res.run == "C_split_first_real_test_only", "accuracy"].mean(), 4),
    "leakage_free_auc_mean": round(res.loc[res.run == "C_split_first_real_test_only", "auc"].mean(), 4),
    "test_rows_real": int(te_real.sum()), "test_rows_synthetic": int((~te_real).sum()),
}
json.dump(summary, open(OUT / "tabpfn_summary.json", "w"), indent=2)
print(json.dumps(summary, indent=2))
