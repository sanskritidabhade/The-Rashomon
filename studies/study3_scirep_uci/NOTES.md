# Study 3 - Hasan & Dhrubo 2026, Scientific Reports (lead: Ricardo)

## Artifact check (done for P4)
| Item | What we found |
|---|---|
| GitHub repo | Contains **only a README** (abstract plus two links). P2 cited github.com/KaziSakibHasan/CVD-AI-Research and P3 cited github.com/SakibHasanSimanto/CVD-AI-Research. Both exist and hold the same README. |
| Code | A single Google Colab notebook. It is not version-controlled, so the authors can change it at any time and there is no commit hash to pin. |
| Data | A Google Drive folder (authors' copies of the UCI Heart Disease data and combined datasets). It has no version or checksum. |
| Environment | Colab default runtime. Package versions are not stated. TabPFN, TabNet, FT-Transformer, CTGAN and DoWhy all need extra installs, and their APIs have changed between versions. |
| Target | Accuracy 0.90 for TabPFN in the neural-model comparison (Table 5), matched to the same experimental stream. |

## Remaining work
1. Save a dated copy of the notebook and a checksum of every Drive file used.
2. Run the TabPFN stream, record package versions and runtime, then compare against 0.90.
3. If TabPFN will not run on a laptop CPU, record that as a computational blocker. A simpler model does not count as reproducing TabPFN (P3 rule).
