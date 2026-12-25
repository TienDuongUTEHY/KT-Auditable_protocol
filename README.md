# LC-MRSG: an auditable protocol for skill graphs in knowledge tracing

Anonymised reproducibility package for double-blind review.

## Update log

### 2026-12-25
This package replaces the snapshot of 2026-06-29. What changed and why:

- **Source code restored.** The Python files in the previous snapshot were empty (0 bytes). They are now included under `archived/`.
- **Audit re-implemented.** In the earlier audit scripts, checks L3 (temporal) and L5 (co-occurrence) were recorded as PASS without a test, L6 was asserted, and L1/L4 compared only skill lists. The old scripts and their output are kept for transparency (`archived/scripts/p0_audit_leakage_L1_L6.py`, `archived/src/leakage_audit.py`, `archived/results/leakage_audit_L1_L6_SUPERSEDED.csv`). `revision/audit.py` replaces them.
- **Audit outcome changed.** L1, L4 and L5 pass in all folds. L2 is unverified. L3 is not met (folds are split by learner). L6 is qualified (selection is reproducible from validation AUC, but test AUC was logged for every candidate). A new check, L7 (repeated labels from multi-skill expansion), is not met for KDD2010.
- **New experiments.** Leakage injection (549 contaminated graphs) and a control experiment (189 training runs).
- **Clean-up.** Internal working notes and unrelated logs were removed, and identifying strings and local paths were redacted.

The archived run-level results used in Tables 5 and 6 of the paper were **not** changed.

## Contents

| Path | Content |
|---|---|
| `revision/lib.py` | Graph construction and data loading used in the revision |
| `revision/audit.py`, `revision/audit_kdd_and_repeats.py` | L1–L5 rebuild audit, KDD2010 ties, L7 |
| `revision/inject.py` | Leakage-injection test of the audit |
| `revision/train.py`, `revision/summarise.py` | Control experiment and its summary |
| `revision/make_figures.py` | Figures 1 and 2 |
| `results_revision/` | Run-level outputs of the revision experiments |
| `archived/src`, `archived/scripts`, `archived/configs` | Code and settings of the original runs (the ASSIST2012 script is `run_assist2012_stagewise.py`; Junyi and KDD2010 use `run_junyi_kdd2010.py`) |
| `archived/results`, `archived/graphs` | Original run-level results and frozen graphs |
| `split_sha256.csv` | Row counts and SHA-256 hashes of the 27 split files |

## Data

ASSIST2012, Junyi and KDD2010 are third-party datasets and are not redistributed here. Processed splits are expected at `data/processed/<dataset>/fold_<k>/{train,valid,test}.csv` with the columns `interaction_id, learner_id, question_id, skill_id, timestamp, correct, dataset`. Compare your files with `split_sha256.csv`.

## Running the revision code

```
pip install -r requirements.txt
cd revision
python audit.py
python audit_kdd_and_repeats.py
python inject.py
python train.py assist2012 012 ../results_revision/assist.jsonl no_graph,e_pre,const,eco_only,full,full_leaky,gru
python summarise.py
```

`train.py` appends to its output file, so use a new file name to keep the supplied results. Set `LCMRSG_ROOT` if the package root is not the parent folder.

## Known limitations

- Archived scripts are provided as a record. Folder names were changed during anonymisation and some scripts expect intermediate files that are not included, so they are not guaranteed to run end to end.
- Absolute AUC values depend on the platform. On ASSIST2012, the same code gave values up to 0.009 lower on a second machine.
- `run_assist2012_stagewise.py` contains blocks that write hard-coded files: a reference-check log and two-row two-epoch prediction stubs. It also has a fallback that would generate random two-epoch values if its input were missing. None of these outputs is used in the paper or included here; the two-epoch AUC file comes from recorded runs.
- KDD2010 contains about 0.1% invalid time stamps, and many skills share the same median time stamp, so the exact order of E_pre and the top-k cut of E_co are not unique.
