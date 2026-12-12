# Judging chains of thought before they end

Reproduction notebooks for the paper by Akshay Balsubramani, accepted at the NeurIPS 2026 workshop *Foundations of
LLM Post-Training in Changing Environments* (FLLMPT). The folder follows the version of the paper in `paper/`, which
is later than arXiv's version 1.

**arXiv:** [2612.06454](https://arxiv.org/abs/2612.06454).

The paper is [`paper/chain-length-is-evidence-time.pdf`](paper/chain-length-is-evidence-time.pdf). Its checksums are
recorded in `paper/RELEASE.json`. The notebooks reproduce the computed figures and results tables of that PDF.

The paper reads the length of a reasoning chain as the stopping time of a sequential test: a chain monitored by a
process reward model stops when the accumulated step log-odds reach a confidence boundary. When the scores are
calibrated and, given whether the chain is correct, independent and equally informative, a correct chain's expected
length is about the boundary divided by the reward model's per-step evidence. On real chains the relation holds only in
part. The experiments score real chains with public process
reward models, compare stopping and allocation rules, meter a problem's cost with a short probe, and fine-tune a
generator on the dense log-odds reward.

## Contents

| Path | Contents |
| --- | --- |
| `notebooks/` | The 32 notebooks (jupytext `.py` sources, with the executed `.ipynb` beside each) and the plotting and table modules that they import. `0_length_dial_analysis` computes the accuracy of the answer forced where each scorer's stop fires and of the chain's own answer at its natural end. `0_problem_fold_reading` refits the evidence reading of the four-scorer chains on folds of problems. `0_tie_rule_readings` recomputes the readings of a simulation rerun from its per-cell rows. The self-test reproduces six reference rows of the evidence reading on stored chains. Notebooks 1, 1b, 3, 4, 5 and 6b draw the figures and write the tables. The 22 numbers notebooks (`numbers_*`) write numbers at full precision, each tagged with the name of its analysis |
| `results/` | The stored results: analysis summaries and per-chain records, grouped by study. `notebooks/OUTPUTS.json` names the files read by each notebook |
| `configs/` | Settings of the runs, each with a short description (most are absent from the stored results, and the rest are checked against them), for `0_problem_fold_reading`, `0_tie_rule_readings`, the self-test and five of the numbers notebooks |
| `data/` | A note on the data: nothing needs to be downloaded |
| `figures/` | Every figure written by the notebooks, 13 in all. The paper includes 12 of them, under these file names |
| `tables/` | Every results table written by the notebooks, as a LaTeX `tabular` fragment, 24 in all. The paper includes 21 of them |
| `notebooks/OUTPUTS.json` | The record of each notebook run: SHA-256 hashes of its source, executed copy, inputs and outputs, and the Python and package versions of its environment |
| `reproduce/` | One script, `synthetic_stages.py`, recomputes a stored result from its own simulated chains. It names the file it reproduces and writes to the system's temporary folder unless given an output path |
| `smoke_test.py` | Checks the chain statistics against closed-form answers, and the answer normalization against fixed cases |
| `tests/` | `test_smoke.py`, which runs `smoke_test.py` under pytest |

The notebooks read the stored results and the settings in `configs/`. They sample no model and train nothing, so
they run on a CPU; the longest takes about six minutes.

## Running the notebooks

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python smoke_test.py
cd notebooks
python 0_length_dial_analysis.py
python 0_problem_fold_reading.py
python 0_tie_rule_readings.py
python evidence_reading_selftest.py
python 1_shared_chains.py
python 1b_scorers_certify_figure.py
python 3_dense_reward_training.py
python 4_allocation_and_metering.py
python 5_synthetic_and_adversarial.py
python 6b_instruments_summary_v2.py
for notebook in numbers_*.py; do python "$notebook"; done
cd ..
```

Notebooks 1, 1b, 3, 4, 5 and 6b write their figures to `figures/` and their tables to `tables/`. The notebooks
numbered 0, the self-test and the numbers notebooks write JSON files to `results/`, listed in `results/README.md`.
The notebooks numbered 0 run first, since later notebooks read their output:

- Notebooks 1 and 1b, the self-test and four numbers notebooks read the output of `0_problem_fold_reading`.
- `numbers_exit_and_length_rules` reads the output of `0_length_dial_analysis`.
- Notebooks 4 and 5 read the output of `0_tie_rule_readings`.

With Python 3.12 and the pinned packages on a Linux x86 host with AVX2 and FMA, a rerun writes the same bytes as the
recorded run; compare with the SHA-256 values in `notebooks/OUTPUTS.json`. On other systems a figure's bytes can
differ, and `python ../../.github/check_outputs.py` compares the numbers and tables with the committed ones. To open a notebook as a notebook, install `jupytext` and `notebook` and run
`jupyter notebook`.

## Figures and the notebook that draws each

The paper includes every figure below except `metering_allocation.pdf`.

| Figure file | What it shows | Notebook | Stored results |
| --- | --- | --- | --- |
| `scorers_certify_abc.pdf` | What a reward model's scores certify on real chains, in three panels | 1b | `shared_chains/`, `problem_folds/` |
| `two_prm_evidence_transport.pdf` | Two reward models of one family: evidence profile, paired transport, residual scorer effect | 1 | `shared_chains/` |
| `scorer_families_same_chains.pdf` | Four reward models of three families on the same chains | 1 | `problem_folds/` |
| `stop_rules_pareto_4scorers.pdf` | Six stopping rules under four reward models | 1 | `problem_folds/` |
| `dense_reward.pdf` | GRPO with the dense log-odds reward against three alternatives | 3 | `training/` |
| `dense_reward_finetune.pdf` | Training curves of the four rewards | 3 | `training/` |
| `cross_family_scoring.pdf` | The trained policies under reward models of other families | 3 | `training/` |
| `delta_sweep_real_chains.pdf` | Evidence at the stop against the confidence target, on real chains | 4 | `allocation/` |
| `drift_split_dial.pdf` | The drift split on simulated populations, and a real change-point | 4 | `allocation/` |
| `metering_allocation.pdf` | Metering a problem's cost with a short probe, and allocating one budget | 4 | `allocation/` |
| `synthetic_summary.pdf` | Each theorem's synthetic check | 5 | `synthetic/` |
| `adversarial_wasserstein_ball.pdf` | Chain length under a simulated adversary in a Wasserstein ball | 5 | `adversarial/` |
| `instruments_summary_v2.pdf` | Each instrument measured on real chains against a reference from the evidence ledger | 6b | `shared_chains/`, `stopping/`, `allocation/`, `training/` |

## Tables and the notebook that writes each

The paper includes every table below except the three `budgeting_value_*` tables.

| Table file | What it shows | Notebook | Stored results |
| --- | --- | --- | --- |
| `calibrated_stop.tex` | Recalibration slopes fitted on each fold of problems; stopping step, verdict accuracy and censored share, raw and recalibrated | 1 | `problem_folds/` |
| `real_panel_profile.tex` | The real-LM panel: chain length, total intrinsic time, its first-decile share, positivity | 4 | `intrinsic_time/` |
| `rate_order_allocation.tex` | One budget allocated by the information-rate order against a random-order null | 4 | `allocation/` |
| `levelcross_profile.tex` | Where the level-crossing mass and the evidence rate fall, by decile of the chain | 4 | `allocation/` |
| `levelcross_headtohead.tex` | Four meters read on the same probe, at three probe lengths | 4 | `allocation/` |
| `changepoint_allocation_real.tex` | Allocation across a real change-point, by re-probed fraction | 4 | `allocation/` |
| `budgeting_value_curve.tex` | Budget slack and the solved fraction of each order across budgets | 4 | `allocation/` |
| `budgeting_value_margins.tex` | The meter's margin over the random order, with and without the probe's cost | 4 | `allocation/` |
| `budgeting_value_dual.tex` | Steps spent to reach a target solved fraction, by order | 4 | `allocation/` |
| `metering_reliability.tex` | Reliability of a short probe and the probe length a target reliability needs | 4 | `allocation/` |
| `metering_probe_length.tex` | The probe's rate against the realized cost, by probe length | 4 | `allocation/` |
| `confidence_target_sweep.tex` | Evidence at the stop over the boundary, at four confidence targets | 4 | `allocation/` |
| `synthetic_binary_stage.tex` | Binary reward model: stopping step against Wald's prediction and the Pinsker bound | 5 | `synthetic/` |
| `synthetic_multiclass_stage.tex` | Multi-class reward model: stopping step against its bound | 5 | `synthetic/` |
| `synthetic_depth_decay_stage.tex` | Depth decay: stopping step against the realized mean rate | 5 | `synthetic/` |
| `synthetic_online_allocation_stage.tex` | Online allocation: solved count of the two-phase allocator minus that of fixed-uniform allocation | 5 | `allocation/tie_rule_readings.json`, written by `0_tie_rule_readings` |
| `synthetic_calibration_band_stage.tex` | The calibration band: predicted and empirical chain lengths, coverage | 5 | `synthetic/` |
| `synthetic_nonstationary_stage.tex` | Non-stationary populations: drift-blind against drift-aware regret | 5 | `allocation/tie_rule_readings.json`, written by `0_tie_rule_readings` |
| `synthetic_diffusive_limit_stage.tex` | Diffusive limit: stopping step against Wald, the discrete refinement and the Brownian limit | 5 | `synthetic/` |
| `synthetic_population_shape_stage.tex` | Population shape: inverse second moment of each gap law, and the regrets | 5 | `synthetic/`, `allocation/tie_rule_readings.json`, written by `0_tie_rule_readings` |
| `adversarial_wasserstein_ball.tex` | Chain length at each Wasserstein radius against the bound's leading term | 5 | `adversarial/` |
| `asymmetric_bachelier_anchor.tex` | Symmetric boundaries: first-passage step against the Bachelier mean | 5 | `theory_checks/` |
| `bernstein_band_coverage.tex` | Coverage of the Taylor band and of the additive band | 5 | `theory_checks/` |
| `knapsack_heavy_tail_fits.tex` | Rate fits of the greedy allocator's gap to the oracle, by tail of the gap law | 5 | `theory_checks/` |

## Citation

Cite the paper, [arXiv:2612.06454](https://arxiv.org/abs/2612.06454). `CITATION.cff` beside this README gives its
reference.

## License

The code is under the repository's MIT license. That license does not cover the PDF under `paper/`, which stays
the author's copyright.
