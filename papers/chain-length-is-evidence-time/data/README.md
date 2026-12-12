# Data

This folder has only this note. Nothing needs to be downloaded: the stored results in `../results/` and the settings
in `../configs/` are small enough to ship with this folder.

Some stored results come from sampling reasoning chains from open-weight language models, scoring them with
open-weight process reward models and fine-tuning one of the language models, all on GPUs; the others come from
simulations. `../results/README.md` lists the stored results. The notebooks start from those stored results and need
only a CPU.
