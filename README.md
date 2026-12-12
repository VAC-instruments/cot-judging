# cot-judging

Reproduction code for the paper
[Judging chains of thought before they end](https://arxiv.org/abs/2612.06454) (arXiv:2612.06454).
The folder [`papers/chain-length-is-evidence-time`](papers/chain-length-is-evidence-time)
contains a PDF of the paper, the notebooks that regenerate the computed figures and results
tables of that PDF, and the stored results read by the notebooks. The PDF is a later version
of the paper's manuscript than arXiv's version 1.

## The paper

A process reward model grades each step of a reasoning chain. The paper reads the log-odds
of the grades as evidence and stops reading a chain once their sum reaches a confidence
boundary. Its findings:

- If the log-odds are log-likelihood ratios, bounded and i.i.d. given whether the chain is
  correct, the stop reads on average log((1 - δ)/δ)/K + O(1) steps of a correct chain to
  call its outcome at confidence 1 - δ as δ → 0, with K the mean evidence per grade. The
  paper proves this law for graded chains and extends the law to grades whose sharpness
  drifts. On real chains the law holds only in part.
- On raw grades the stop can call a chain correct before its answer appears, but a chain
  forced to answer where the stop fires is right far less often than at its natural end.
  On grades recalibrated on held-out labels, the stop keeps a stated confidence of 80% under
  every grader tested; at 95% it errs more often than stated under at least one grader. On
  those grades, at equal mean steps read, a fixed-step call with a fitted threshold matches
  or beats the stop.
- A meter ranks problems by difficulty from a probe of their first steps, and an allocator
  funds the cheapest first. On raw grades at 95%, a 10-step probe ranks by cost the problems
  solved by the stop nearly as well as all their chains. On recalibrated grades at 80%, with
  each chain's full length counted in the cost, neither ranks the pooled problems. These
  metering results come from one process reward model on one workload.
- For one 1.5B generator on one workload, a per-step training reward raises the final grade
  over the outcome reward alone, with no resolved gain in first-choice accuracy and more
  tokens per answer.

## Running the notebooks

The notebooks read only the stored results and the settings in the folder's `configs/`.
The stored results come from GPU runs, which sampled chains from open-weight language
models, scored them with open-weight process reward models and fine-tuned one of the
language models, and from simulations. The notebooks sample no model and train nothing,
so they run on a CPU. The longest takes about six minutes. The pinned packages need
Python 3.11 or later.

```bash
cd papers/chain-length-is-evidence-time
python -m venv .venv && source .venv/bin/activate    # on Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python smoke_test.py
cd notebooks
for nb in 0_*.py evidence_reading_selftest.py 1_*.py 1b_*.py 3_*.py 4_*.py 5_*.py 6b_*.py numbers_*.py; do python "$nb"; done
```

The notebooks numbered 0 run first, since later notebooks read their output. On Windows,
run the notebooks in Python's UTF-8 mode (`PYTHONUTF8=1`), as CI does, because the stored
chains are UTF-8 text. The [folder's README](papers/chain-length-is-evidence-time/README.md)
names the notebook behind each figure and table, and its `results/README.md` lists the
results files that the notebooks write.

## Citing

To cite the paper and the code, use [`CITATION.cff`](CITATION.cff). The paper's folder has
a `CITATION.cff` of its own.

## License

The code is under the [MIT license](LICENSE). That license does not cover the PDF under
`papers/chain-length-is-evidence-time/paper/`: it stays the author's copyright.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
