"""Convert the public NCHS linked mortality .dat files (2019 release) to the CSV
files the authors' notebooks read (NHANES_07-08_mortality.csv, NHANES_09-10_mortality.csv).

The authors did not share this step. We follow the fixed-width layout in the CDC's
own R read-in program for the public-use linked mortality files.
Usage: python convert_mortality.py <raw_dir> <out_dir>
"""
import sys
from pathlib import Path
import pandas as pd

COLS = ["seqn", "_f1", "eligstat", "mortstat", "ucod_leading", "diabetes", "hyperten", "_f2", "permth_int", "permth_exm"]
WIDTHS = [6, 8, 1, 1, 3, 1, 1, 21, 3, 3]

def convert(dat_path: Path) -> pd.DataFrame:
    df = pd.read_fwf(dat_path, widths=WIDTHS, names=COLS, na_values=["."], dtype=str)
    df = df.drop(columns=["_f1", "_f2"])
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

if __name__ == "__main__":
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for cyc, name in [("2007_2008", "NHANES_07-08_mortality.csv"), ("2009_2010", "NHANES_09-10_mortality.csv")]:
        df = convert(raw / f"NHANES_{cyc}_MORT_2019_PUBLIC.dat")
        df.to_csv(out / name)  # saved with index, the notebooks read it with index_col=0
        print(name, df.shape, "eligible:", int((df.eligstat == 1).sum()), "deaths:", int((df.mortstat == 1).sum()))
