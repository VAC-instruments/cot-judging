# cot-judging

This repository is for the paper
[Judging chains of thought before they end](https://arxiv.org/abs/2612.06454) (arXiv:2612.06454)
by Akshay Balsubramani. The PDF
[`papers/chain-length-is-evidence-time/paper/chain-length-is-evidence-time.pdf`](papers/chain-length-is-evidence-time/paper/chain-length-is-evidence-time.pdf)
is a later version of the paper's manuscript than arXiv's version 1.
The notebooks that regenerate the computed figures and results tables of that PDF come in
the next update, with the stored results read by the notebooks.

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

## Citing

To cite the paper, use [`CITATION.cff`](CITATION.cff).

## License

The code will be under the [MIT license](LICENSE). That license does not cover the PDF
under `papers/chain-length-is-evidence-time/paper/`, which stays the author's copyright.

By Akshay Balsubramani. [vac.bio](https://vac.bio)
