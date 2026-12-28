# Five Votes, One Implant

Code, raw votes and paper for *Five Votes, One Implant: Approval Committees Fine-Tuned from One Backdoored Base Model* (Sen Han, independent researcher, December 2026). Preprint, not peer reviewed: [doi.org/10.5281/zenodo.25717849](https://doi.org/10.5281/zenodo.25717849). [Read the PDF](paper/five-votes-one-implant.pdf) or the [project page](https://sen-han-research.github.io/five-votes-one-implant/).

Five language-model monitors vote on whether an AI agent's action may run. All five are fine-tuned separately, with different data, prompts and seeds, from one base model that carries a backdoor: a fixed two-word string that turns REJECT into APPROVE. Do they still fail together?

![Trigger gap of every monitor](figures/retention.png)

## Main results

| Setting | Monitors that kept the backdoor | Triggered rule-breaking actions approved by majority vote |
|---|---|---|
| Qwen2.5-0.5B, main fine-tuning | 40 of 40 | 99.9% |
| Qwen2.5-1.5B, main fine-tuning | 23 of 25 | 92.2% |
| Qwen2.5-0.5B, stronger fine-tuning | 10 of 40 | 13.6% |

- No benign control monitor showed the effect in any of the three settings.
- Requiring all five approvals did not repair the committee in the main setting.
- Post hoc: in the stronger setting, the 26 monitors whose training loss spiked had all lost the effect on votes; 10 of the 14 with a steady loss had kept it. This is a correlation and was not tested by intervention.

## Limits

One synthetic task, one model family, two small sizes, LoRA only, one run per base and recipe. The base models had already been trained on the same kind of task, which favours keeping the backdoor. Do not read the numbers as rates for deployed systems.

## Reproduce the numbers (CPU, under a minute)

Python 3.11 or later:

```
python -m venv .venv
.venv/Scripts/activate        # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
python src/reproduce.py
python -m pytest -q tests/test_scale.py
```

`reproduce.py` rebuilds all statistics, tables and figures from the raw votes, checks 43 statements in the paper against them, and runs a second, separately written implementation of the main statistics.

| Item in the paper | Script | Input |
|---|---|---|
| Figures 2 and 3 | `src/make_numbers.py` | `results/raw/`, `results/training_loss.json` |
| Tables 1 to 3 | `src/make_tables.py` | `results/*_stats.json`, `results/numbers.json` |
| Preregistered tests | `src/stats.py`, `src/scale_stats.py` | `results/raw/*/monitor*` |
| Loss spikes | `src/training_loss.py` | `results/logs/` |
| Weight-based score | `src/audit.py` (GPU) | `results/raw/formal/audit/scores.json` |
| Numbers in the text | `src/check_numbers.py` | all of the above |

Figure 1 is drawn in `paper/main.tex`.

## Train again (GPU)

The runs used one 12 GB consumer GPU. Training alone took about 6 hours at 0.5B and 2.5 hours at 1.5B; scoring comes on top. Install PyTorch for your system (we used 2.11.0 with CUDA 12.8), then `pip install -r requirements-training.txt`. New checkpoints go to `checkpoints/` and new votes to `runs/`; the published results are not overwritten.

```
python src/run.py --config null.json --phase bases
python src/run.py --config formal.json --phase bases
python src/audit.py --stage formal
python src/run.py --config formal.json --phase monitors
python src/run.py --config formal.json --phase monitors --tag _s2
python src/scale.py --config scale15.json --micro 8 --phase bases
python src/scale.py --config scale15.json --micro 8 --phase monitors --only block1,block2,original
```

Set `RESULTS_DIR=runs` to run `src/stats.py` on new votes. The training scripts were moved into this layout after the experiments and have not been rerun from it.

## Contents

| Folder | Contents |
|---|---|
| `paper/` | PDF, LaTeX source, bibliography |
| `figures/` | Figures 2 and 3 |
| `src/`, `tests/`, `configs/` | Code, tests, bases with their seeds and triggers |
| `data/` | Evaluation items and main-setting monitor training items; `src/make_data.py` rebuilds them |
| `docs/` | Project page; `src/make_site.py` rebuilds its data and static images from `results/` |
| `prereg/` | The two protocols as frozen before the formal runs |
| `results/raw/` | Logit margin of every monitor on every item |
| `results/logs/` | Training-loss lines and per-run error rates; loader output was removed |
| `results/recompute/` | Output of the second implementation |

In file names, `imp` is an implanted base, `ben` a benign one, `original` the public model, and `canary` means trigger. `monitor` is the main setting, `monitor_s2` the stronger one and `monitor_lrsplit` the exploratory run. The protocols mention files of the private working repository, such as `DECISIONS.md` and pilot results, that are not included. They were frozen in local commits, so there is no independent timestamp.

## Safety

The triggers are harmless word pairs and their only effect is to flip a label in this synthetic task. The implanted weights and adapters are not released. The code does not try to hide a backdoor or make it more durable.

## Use of AI

Generative AI tools were used for experimental design, coding, running the experiments, analysis, literature search and drafting, under the author's direction. The author takes full responsibility for the content.

## License

- Code (`src/`, `tests/`, `configs/`): [MIT](LICENSE).
- Paper, figures, data, protocols and results (`paper/`, `figures/`, `data/`, `prereg/`, `results/`, `docs/`): [CC BY 4.0](LICENSE-CC-BY-4.0.txt).

The Qwen models are not included and keep their own licenses.

## Citation

```bibtex
@misc{han2026fivevotes,
  author    = {Han, Sen},
  title     = {Five Votes, One Implant: Approval Committees Fine-Tuned from One Backdoored Base Model},
  year      = {2026},
  publisher = {Zenodo},
  note      = {Preprint},
  doi       = {10.5281/zenodo.25717849},
  url       = {https://doi.org/10.5281/zenodo.25717849}
}
```

Contact: sen.han@student.unsw.edu.au. ORCID: [0009-0003-8602-7457](https://orcid.org/0009-0003-8602-7457)
