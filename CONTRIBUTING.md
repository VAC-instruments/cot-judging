# Contributing

Bug reports, questions and pull requests are welcome.

## Report a problem

Open an issue at <https://github.com/VAC-instruments/cot-judging/issues>. Include:

- the paper folder and the command you ran;
- what you expected and what you got, with the full error message;
- your operating system, your Python version, and the versions of NumPy, SciPy,
  scikit-learn and Matplotlib, as printed by `python -m pip list`.

If a notebook writes a figure, table or number that differs from the committed one, name
the paper folder, that output, and the notebook you ran.

For a security problem, follow [SECURITY.md](SECURITY.md) instead of opening an issue.

## Set up a checkout

The pinned packages need Python 3.11 or later.

```bash
git clone https://github.com/VAC-instruments/cot-judging.git
cd cot-judging/papers/chain-length-is-evidence-time
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt pytest
```

On Windows, also set `PYTHONUTF8=1`, as CI does.

## Run the checks

A paper folder's checks, from inside that folder:

```bash
python smoke_test.py
python -m pytest -q tests
cd notebooks
for nb in 0_*.py evidence_reading_selftest.py 1_*.py 1b_*.py 3_*.py 4_*.py 5_*.py 6b_*.py numbers_*.py; do python "$nb"; done
cd ..
python ../../.github/check_outputs.py
```

The last command compares the numbers and tables rewritten by the notebooks with the
committed ones. It does not compare figures, since a figure's bytes can differ between
systems.

The lint and the spelling check, from the repository root:

```bash
python -m pip install "ruff==0.17.3" "typos==1.51.1"
ruff check --select E4,E7,E9,F .
typos
```

The test workflow runs each paper folder's checks on Linux, macOS and Windows against
Python 3.11 to 3.14 when started by hand from the Actions tab. Every push to main and
every pull request runs the lint and the spelling check. A monthly job checks the links
in the Markdown files and the citation files.

## Pull requests

A pull request should include:

- A description of the problem it fixes and of how you checked the fix.
- No change to a recorded figure, table or number. Each comes from the recorded run of
  the folder's notebooks. If you think one of them is wrong, open an issue first.

## License

By opening a pull request, you agree that your contribution is licensed under the
[MIT license](LICENSE) of this repository.
