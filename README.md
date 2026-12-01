# GraphSkillEvo

Code for the paper  [**GRAPHSKILLEVO: EVOLUTIONARY OPTIMIZATION OF GRAPH-STRUCTURED AGENT SKILLS**](https://arxiv.org/abs/2609.21749).

## Install

GraphSkillEvo requires Python 3.10+.

```bash
pip install -e .

# For the ALFWorld benchmark (optional):
pip install -e ".[alfworld]"
alfworld-download
```

Configure model access before launching runs. For OpenAI-compatible APIs:

```bash
export AZURE_OPENAI_ENDPOINT="https://api.openai.com/v1"
export AZURE_OPENAI_API_KEY="sk-..."
export AZURE_OPENAI_AUTH_MODE="openai_compatible"
```

## Data Preparation

See [data/README.md](data/README.md) for the complete data layout. The
repository releases lightweight split manifests under `data/`; large benchmark
payloads should be downloaded or materialized separately before optimization or
evaluation.

| Benchmark | Config | Released split manifest | Runnable data path |
|---|---|---|---|
| ALFWorld | `configs/alfworld/default.yaml` | `data/alfworld_path_split` | `data/alfworld_path_split` plus the ALFWorld data root |
| DocVQA | `configs/docvqa/default.yaml` | `data/docvqa_id_split` | `data/docvqa/splits` and `data/docvqa_images` |
| LiveMathematicianBench | `configs/livemathematicianbench/default.yaml` | `data/livemathematicianbench_id_split` | `data/livemathematicianbench_split` |
| SearchQA | `configs/searchqa/default.yaml` | `data/searchqa_id_split` | `data/searchqa_split` |
| SpreadsheetBench | `configs/spreadsheetbench/default.yaml` | `data/spreadsheetbench_id_split` | `data/spreadsheetbench_split` and `data/spreadsheetbench_verified_400` |

ALFWorld requires the optional dependency and raw data downloaded by
`alfworld-download`.

## Skill Optimization

DocVQA:

```bash
python -m graphskillevo.run \
  --config configs/docvqa/default.yaml \
  --out_root outputs/graphskillevo/docvqa
```

SearchQA:

```bash
python -m graphskillevo.run \
  --config configs/searchqa/default.yaml \
  --out_root outputs/graphskillevo/searchqa
```

LiveMathematicianBench:

```bash
python -m graphskillevo.run \
  --config configs/livemathematicianbench/default.yaml \
  --out_root outputs/graphskillevo/livemathematicianbench
```

SpreadsheetBench:

```bash
python -m graphskillevo.run \
  --config configs/spreadsheetbench/default.yaml \
  --out_root outputs/graphskillevo/spreadsheetbench
```

ALFWorld:

```bash
python -m graphskillevo.run \
  --config configs/alfworld/default.yaml \
  --out_root outputs/graphskillevo/alfworld
```

Each run writes evolved populations, logs, summaries, and the selected skill
artifact under its `--out_root`.

## Evaluation

Use `scripts/eval_only.py` to evaluate a saved skill without re-running
optimization. Replace `path/to/best_skill.md` with the skill artifact you want
to test.

SearchQA:

```bash
python scripts/eval_only.py \
  --split valid_unseen \
  --target_model gpt-5.4-nano \
  --target_backend openai_chat \
  --reasoning_effort medium \
  --config configs/searchqa/default.yaml \
  --split_dir data/searchqa_split \
  --skill path/to/best_skill.md \
  --out_root outputs/eval/searchqa
```

DocVQA:

```bash
python scripts/eval_only.py \
  --split valid_unseen \
  --target_model gpt-5.4-nano \
  --target_backend openai_chat \
  --reasoning_effort medium \
  --config configs/docvqa/default.yaml \
  --split_dir data/docvqa/splits \
  --workers 4 \
  --skill path/to/best_skill.md \
  --out_root outputs/eval/docvqa
```

LiveMathematicianBench:

```bash
python scripts/eval_only.py \
  --split valid_unseen \
  --target_model gpt-5.4-nano \
  --target_backend openai_chat \
  --reasoning_effort medium \
  --config configs/livemathematicianbench/default.yaml \
  --split_dir data/livemathematicianbench_split \
  --skill path/to/best_skill.md \
  --out_root outputs/eval/livemathematicianbench
```

SpreadsheetBench:

```bash
python scripts/eval_only.py \
  --split valid_unseen \
  --target_model gpt-5.4-nano \
  --target_backend openai_chat \
  --reasoning_effort medium \
  --config configs/spreadsheetbench/default.yaml \
  --split_dir data/spreadsheetbench_split \
  --data_root data/spreadsheetbench_verified_400 \
  --workers 4 \
  --skill path/to/best_skill.md \
  --out_root outputs/eval/spreadsheetbench
```

ALFWorld:

```bash
python scripts/eval_only.py \
  --split valid_unseen \
  --target_model gpt-5.4-nano \
  --target_backend openai_chat \
  --reasoning_effort medium \
  --config configs/alfworld/default.yaml \
  --split_dir data/alfworld_path_split \
  --skill path/to/best_skill.md \
  --out_root outputs/eval/alfworld
```

The evaluation script reports hard and soft scores and writes
`eval_summary.json` to the output directory.

## Pretrained Skill Artifacts

Pretrained GraphSkillEvo skills are plain Markdown files released under
`ckpt/`. They can be passed directly to `scripts/eval_only.py` with `--skill`.

```text
ckpt/gpt-5.4-nano/
|-- alfworld/best_skill.md
|-- docvqa/best_skill.md
|-- livemath/best_skill.md
|-- searchqa/best_skill.md
|-- spreadsheetbench/best_skill.md
```
## Fixed SearchQA baseline on the CPU server

From the repository's Python environment, export the following six settings and run:

```bash
export OPENAI_COMPATIBLE_BASE_URL=https://tokenhub.sensetime.com/v1
export OPENAI_COMPATIBLE_API_KEY='<your key>'
export OPENAI_COMPATIBLE_MODEL='deepseek-v4.1-flash-1017/huoshan_L/sfc'
export OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export TARGET_OPENAI_COMPATIBLE_MAX_TOKENS=131072
export SKILLOPT_WORKERS=24
bash scripts/run_searchqa_full.sh
```

The launcher reads the materialized 400/200/1,400 split at
`/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split`. It preserves the
SearchQA configuration's population of four and five generations. The two token
limits control graph generation and question answering separately. Results go
to a fresh `~/searchqa-original-runs/graphskillevo_<model>_<timestamp>` directory.
Training and validation usage is in `summary.json`; the seed and dev winner each
receive a full test evaluation with scores and usage in
`test_eval_baseline/eval_summary.json` and `test_eval/eval_summary.json`.
The launcher uses the repository's `.venv/bin/python` if present, otherwise
`python` from the active environment. Set `PYTHON_BIN`, `SEARCHQA_SPLIT_DIR`, or
`SEARCHQA_RUNS_ROOT` to override the interpreter, data directory, or results parent.

## SearchQA early stopping

From the repository root, use the fixed-data launcher and the same six environment
variables as for the full run. Each command starts a fresh training run, followed
by complete seed and winner evaluations on the 1,400 test items.

| Command | Dev evaluation | Training budget |
|---|---|---|
| `bash scripts/run_searchqa_full.sh full` | Full dev | 5 generations |
| `bash scripts/run_searchqa_full.sh mild` | Hardest first, 4 items per batch | 5 generations |
| `bash scripts/run_searchqa_full.sh rho075` | Same as mild | Earliest stop after generation 4 |
| `bash scripts/run_searchqa_full.sh rho050` | Same as mild | Earliest stop after generation 3 |

The initial four skills receive full dev scores. For each new child, rank dev
questions by the historical fraction answered correctly. After each batch,
stop evaluating the child when its correct count plus all remaining questions
cannot beat the fourth-place survivor. Parents take priority on ties, followed
by children in their original order. Every survivor has full EM and F1 scores
for parent selection in the next generation.

With training early stopping, compare each child with the champion at the
start of the generation on the questions observed for both. Its progress score
is the net gain in correct answers divided by the square root of the number of
changed verdicts (zero for no changes or a cache hit). At the end of the
generation, accumulate `max(0, previous_cusum + max_child_progress - 0.5)`.
Stop after this reaches zero for two consecutive generations, once at least
`max(3, ceil(rho * planned_generations))` generations have completed.
Training plus dev token usage is recorded in the root `summary.json`. Each
test has a separate `eval_summary.json`. Early-stop directories append
`_mild`, `_rho075`, or `_rho050` to the full run's model and timestamp naming.

## Citation

If you use this code or the released skill artifacts, please cite the
corresponding paper:

```bibtex
@misc{sun2026graphskillevoevolutionaryoptimizationgraphstructured,
      title={GraphSkillEvo: Evolutionary Optimization of Graph-Structured Agent Skills}, 
      author={Rui Sun and Zhi Zheng and Zhenkun Wang and Zhichao Lu},
      year={2026},
      eprint={2609.21749},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2609.21749}, 
}
```

## Fixed SearchQA run on 2026-12-01 (Asia/Shanghai)

- Runtime commit `b6bc1fc`; CPU output `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_094441`.
- tmux socket `trivia-evo2-20261126_170926`, session `searchqa-full-graphskillevo-20261201_094441`.
- The repository's own uv environment uses CPython 3.11.15, openai 3.24.0, and httpx 0.28.1. Install from the repository root with `uv venv --python 3.11.15 .venv` and `uv pip install --python .venv/bin/python -e . 'openai==3.24.0' 'httpx==0.28.1'`.
- With the six settings documented above, the session runs `PYTHONUNBUFFERED=1 bash scripts/run_searchqa_full.sh`. Both roles use `deepseek-v4.1-flash-1017/huoshan_L/sfc`, output budgets of 131072, and 24 question workers. The launcher chooses a new model- and time-stamped directory on every run.

## Fixed SearchQA early-stop runs, 2026-12-01 (Asia/Shanghai)

All three CPU jobs launched at 12:19:29 from commit `5559654ac824eb75a7e3f3b2a8f9599e4cd24961` using this repository's uv environment. They use the original SearchQA 400/200/1,400 split, four initial individuals, four offspring per generation, a five-generation budget, 24 question workers, the same DeepSeek model for both roles, and output limits of 131072. New candidates are validated in batches of four. The 24-worker limit is per job. Each job runs the complete seed and best-skill tests after training.

| Mode | tmux session (socket `trivia-evo2-20261126_170926`) | CPU output directory |
|---|---|---|
| `mild` | `searchqa-graph-mild-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_mild` |
| `rho075` | `searchqa-graph-rho075-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_rho075` |
| `rho050` | `searchqa-graph-rho050-20261201_121929` | `/mnt/sdd3/xuancheng/searchqa-original-runs/graphskillevo_deepseek-v4.1-flash-1017-huoshan_L-sfc_20261201_121929_rho050` |

Reproduce from a CPU tmux server whose environment contains the six settings above. Fresh timestamps keep outputs separate.

```bash
cd /mnt/sdd3/xuancheng/code/github/GraphSkillEvo
sock=trivia-evo2-20261126_170926
stamp=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
for mode in mild rho075 rho050; do
  name="searchqa-graph-$mode-$stamp"
  tmux -L "$sock" new-session -d -s "$name" -c "$PWD" \
    "tmux set-window-option -t $name:0 remain-on-exit on && export PYTHONUNBUFFERED=1 && exec bash scripts/run_searchqa_full.sh $mode"
done
```

The training-plus-validation cost is in `summary.json` under `tokens._total`; `completed_generations` and `stopped_at` report the actual finish. Final test EM and F1 are `hard` and `soft` in `test_eval/eval_summary.json`, with the initial-skill comparison in `test_eval_baseline/eval_summary.json`. Partial validations and their upper bounds are archived in the per-child `val_score.json`; each paid screening also has its observed answers and batch trace in `eval_val/`.
