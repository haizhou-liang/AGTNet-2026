！！！
Please note that the downloaded activity data may have a reverse order issue. You can use the code in this repository to correct it, or correct it yourself and conduct experiments.

## Data
The four benchmarks used in this work follow the data organization of
**t-PatchGNN** (Zhang et al., ICML 2024) and can be obtained from its public

| Dataset      | Variables | Source / notes |
|--------------|-----------|----------------|
| Activity     | 12        | Human-activity recordings; see the t-PatchGNN repository. |
| PhysioNet    | 41        | PhysioNet/Computing in Cardiology Challenge 2012 (ICU mortality). |
| USHCN        | 5         | U.S. Historical Climatology Network (daily climate observations). |
| MIMIC-III    | 96        | Restricted-access. The t-PatchGNN-processed release is hosted on
|              |           | PhysioNet: <https://physionet.org/content/mimic-iii-ext-tpatchgnn/1.0.0/>;
|              |           | credentialed access requires applying through PhysioNet. |

**Obtaining and placing the data.** Download the four datasets from the
t-PatchGNN repository and place the processed files under `data/`, matching the
layout expected by `lib/data.py`:

- Activity:  `data/activity/processed/data.pt`
- PhysioNet: `data/physionet/processed/set-a_0.0.pt`, `set-b_0.0.pt`, `set-c_0.0.pt`
- USHCN:     `data/ushcn/processed/ushcn.pt`
- MIMIC:     `data/mimic/processed/mimic.pt`

If the repository provides raw data instead of preprocessed files, run its
preprocessing script (or `lib/parse_datasets.py` in this repository) to generate
the files above.
