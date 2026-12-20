# Off-Policy Evaluation of AI Social Planners

Code, derived results, and Source Data for **"Evaluating untested AI social planners from logged human network experiments"**.

## Repository Structure

| Path | Description |
|---|---|
| `ope_core.py` | Core library: OSF panel loader, budget rule, human acceptance and cooperation models (`M1`, `M2`), published bot model, vectorized game simulator, candidate planners and surrogates, cross-fitted one-step IS/SNIS/DM/DR estimators with CR1/CR2 game-cluster standard errors, whole-game second-moment bounds (design-only and Jensen), score-function policy gradients, and focal-player logging design |
| `run_rev.py` | Real-data pipeline: audits, permutation invariance tests, model-based planner values and 200-refit cluster bootstrap, leave-one-planner-out (LOPO) backtests, one-step evaluation battery, whole-game diagnostics, and logging-design evaluation |
| `run_synth2.py` | Semi-synthetic validation across six truths (`T0`–`T5`) and parametric-bootstrap calibration null distributions |
| `make_numbers.py` | Aggregates real-data and semi-synthetic outputs into `numbers.json` and summary tables (`tables/`) |
| `toy_second_moment.py` | Exact two-round counterexample showing why logged-path conditional second-moment products differ from $E_\mu[W^2]$ |
| `figs_rev.py`, `figs.py`, `style_rev.py` | Generates Figs. 1–6 (`.pdf` and 300-DPI `.png`) |
| `source_data_rev.py`, `source_data.py` | Exports plotted artist coordinates (`Source_Data_Fig1.csv`–`Source_Data_Fig6.csv`) and unshifted underlying tables |
| `derived_results/` | Pre-computed real-data outputs (`real/`), gzipped semi-synthetic replicates (`synthetic/`), summary tables (`tables/`), `numbers.json`, and `toy.json` |
| `source_data/` | Source Data CSVs (`Source_Data_Fig1.csv`–`Source_Data_Fig6.csv` and underlying tables) and `README_source_data.md` |
| `OSF_DATA.md` | Input data instructions and SHA-256 checksums for the six raw CSV files from [osf.io/8ahkg](https://osf.io/8ahkg) |
| `CHECKSUMS.sha256` | SHA-256 checksums for tracked code, derived results, and Source Data files |

## Environment

Python 3.11+ with scientific stack packages:

```bash
pip install -r requirements.txt
```

## Input Data

Raw experimental logs are publicly available from the Open Science Framework repository of McKee et al. (2023), [https://osf.io/8ahkg](https://osf.io/8ahkg) (CC-BY 4.0), and are not redistributed here. Place the six CSV files listed in `OSF_DATA.md` into an `osf/` directory and verify their SHA-256 checksums before running the commands below.

## Reproducing Results, Figures, and Source Data

Run all commands from the repository root with `PYTHONPATH=.` and `OMP_NUM_THREADS=1`.

### 1. From stored `derived_results/` (fast, ~15 seconds)

```bash
mkdir -p out

# Two-round second-moment counterexample (no raw OSF data required)
PYTHONPATH=. python toy_second_moment.py > out/toy.json

# Aggregate numbers.json and tables/ directly from derived_results/ (supports .json.gz)
PYTHONPATH=. OMP_NUM_THREADS=1 python make_numbers.py \
  derived_results/real \
  derived_results/synthetic/synth2_reps_h20.json.gz \
  derived_results/synthetic/synth2_reps_h20b.json.gz \
  --osf osf \
  --out out/numbers.json

# Generate Figs. 1-6 (PDF and 300-DPI PNG)
PYTHONPATH=. OMP_NUM_THREADS=1 python figs_rev.py \
  derived_results/real out/tables out/numbers.json out/figs --osf osf

# Export Source Data CSVs
PYTHONPATH=. OMP_NUM_THREADS=1 python source_data_rev.py \
  derived_results/real out/tables out/numbers.json out/source_data --osf osf
```

### 2. Full simulation pipelines from raw OSF logs (multi-core CPU)

Random-number generators are seeded by task identity (base seed `20261005`), so outputs are invariant to `NPROC`:

```bash
# Quick smoke test
PYTHONPATH=. OMP_NUM_THREADS=1 python run_rev.py osf out_quick --quick
PYTHONPATH=. OMP_NUM_THREADS=1 python run_synth2.py osf out_synth_quick --quick

# Full real-data analysis (~1 h on 40 workers; supports --only audits,invariance,perm,point,onestep,diag,design,lopo,boot)
PYTHONPATH=. OMP_NUM_THREADS=1 NPROC=40 python run_rev.py osf out_real

# Full semi-synthetic validation (600 replicates across T0-T5, shardable via --select)
PYTHONPATH=. OMP_NUM_THREADS=1 NPROC=40 python run_synth2.py osf out_synth --select 0,1/3 --tag _h20
PYTHONPATH=. OMP_NUM_THREADS=1 NPROC=40 python run_synth2.py osf out_synth --select 2/3 --tag _h20b --no-truth
```

## Figure-to-Script Mapping

| Figure | Entry Script (Function) | Inputs | Outputs |
|---|---|---|---|
| Fig. 1 | `figs_rev.py` (`figs.fig1`) | `osf/` CSVs, `derived_results/real/audits.json` | `Fig1.pdf`, `Fig1.png`, `Source_Data_Fig1.csv` |
| Fig. 2 | `figs_rev.py` (`fig2`) | `tables/wholegame_diagnostics.csv`, `tables/onestep_all.csv`, `tables/target_reliability.csv` | `Fig2.pdf`, `Fig2.png`, `Source_Data_Fig2.csv`, `Source_Data_Fig2a_table.csv` |
| Fig. 3 | `figs_rev.py` (`fig3`) | `tables/onestep_all.csv`, `tables/synthetic_onestep_by_target.csv`, `tables/target_reliability.csv`, `tables/calibration_null.csv`, `numbers.json` | `Fig3.pdf`, `Fig3.png`, `Source_Data_Fig3.csv`, `Source_Data_Fig2b_Fig3a_onestep_table.csv`, `Source_Data_Fig2b_Fig3b_reliability_table.csv`, `Source_Data_Fig3b_synthetic_table.csv`, `Source_Data_Fig3c_calibration_null.csv` |
| Fig. 4 | `figs_rev.py` (`figs.fig4`) | `osf/` CSVs, `derived_results/real/lopo.json` | `Fig4.pdf`, `Fig4.png`, `Source_Data_Fig4.csv`, `Source_Data_Fig4a_lopo_table.csv` |
| Fig. 5 | `figs_rev.py` (`figs.fig5`) | `derived_results/real/planner_values_point.json`, `derived_results/real/planner_values_boot.json` | `Fig5.pdf`, `Fig5.png`, `Source_Data_Fig5.csv` |
| Fig. 6 | `figs_rev.py` (`fig6`) | `tables/logging_designs.csv` | `Fig6.pdf`, `Fig6.png`, `Source_Data_Fig6.csv`, `Source_Data_Fig6_table.csv` |

## License

Code in this repository is released under the [MIT License](LICENSE). Derived summaries originate from the public CC-BY 4.0 dataset of McKee et al. (2023) ([https://osf.io/8ahkg](https://osf.io/8ahkg)).
