#!/usr/bin/env bash
# Train on the fixed SearchQA split, then test the seed and winner.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."

mode=${1-full}
case "$mode" in
    full|mild|rho075|rho050) ;;
    *) echo "Usage: $0 [full|mild|rho075|rho050]" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
    echo "Usage: $0 [full|mild|rho075|rho050]" >&2
    exit 2
fi

: "${OPENAI_COMPATIBLE_API_KEY:?Set OPENAI_COMPATIBLE_API_KEY}"
: "${OPENAI_COMPATIBLE_BASE_URL:?Set OPENAI_COMPATIBLE_BASE_URL}"
: "${OPENAI_COMPATIBLE_MODEL:?Set OPENAI_COMPATIBLE_MODEL}"
for name in OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS TARGET_OPENAI_COMPATIBLE_MAX_TOKENS SKILLOPT_WORKERS; do
    if ! [[ ${!name:-} =~ ^[1-9][0-9]*$ ]]; then
        echo "Set $name to a positive integer" >&2
        exit 2
    fi
done

# Bind each role explicitly, including on hosts that already have role-specific Azure settings.
for prefix in '' OPTIMIZER_ TARGET_; do
    export "${prefix}AZURE_OPENAI_ENDPOINT=$OPENAI_COMPATIBLE_BASE_URL"
    export "${prefix}AZURE_OPENAI_API_KEY=$OPENAI_COMPATIBLE_API_KEY"
    export "${prefix}AZURE_OPENAI_AUTH_MODE=openai_compatible"
done

py=${PYTHON_BIN:-}
if [[ -z $py ]]; then
    if [[ -x .venv/bin/python ]]; then
        py=.venv/bin/python
    else
        py=python
    fi
fi
command -v "$py" >/dev/null || { echo "Python interpreter unavailable: $py" >&2; exit 2; }
split=${SEARCHQA_SPLIT_DIR:-/mnt/sdd3/xuancheng/code/github/SkillOpt/data/searchqa_split}
for partition in train val test; do
    if [[ ! -r "$split/$partition/items.json" ]]; then
        echo "Missing SearchQA data: $split/$partition/items.json" >&2
        exit 2
    fi
done
runs=${SEARCHQA_RUNS_ROOT:-"$HOME/searchqa-original-runs"}
model_slug=${OPENAI_COMPATIBLE_MODEL//\//-}
out="$runs/graphskillevo_${model_slug}_$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)"
if [[ $mode != full ]]; then
    out="${out}_${mode}"
fi
mkdir -p "$runs"
mkdir "$out"
git rev-parse HEAD > "$out/code_revision.txt"
echo "Run directory: $out"

common=(--config configs/searchqa/default.yaml
        --target_model "$OPENAI_COMPATIBLE_MODEL" --optimizer_model "$OPENAI_COMPATIBLE_MODEL")
options=("env.split_dir=$split" "env.workers=$SKILLOPT_WORKERS"
         "env.max_completion_tokens=$TARGET_OPENAI_COMPATIBLE_MAX_TOKENS")
train_options=("${options[@]}")
if [[ $mode != full ]]; then
    train_options+=(graphskillevo.selection_early_stop=true graphskillevo.selection_early_stop_batch=4)
fi
case "$mode" in
    rho075) train_options+=(graphskillevo.train_early_stop=true graphskillevo.train_early_stop_rho=0.75) ;;
    rho050) train_options+=(graphskillevo.train_early_stop=true graphskillevo.train_early_stop_rho=0.5) ;;
esac

"$py" -m graphskillevo.run "${common[@]}" --out_root "$out" \
    --operator_max_completion_tokens "$OPTIMIZER_OPENAI_COMPATIBLE_MAX_TOKENS" --cfg-options "${train_options[@]}"
"$py" scripts/eval_only.py "${common[@]}" --split valid_unseen \
    --skill graphskillevo/initial_skills/searchqa/init_skill.md --out_root "$out/test_eval_baseline" --cfg-options "${options[@]}"
"$py" scripts/eval_only.py "${common[@]}" --split valid_unseen \
    --skill "$out/best_skill.md" --out_root "$out/test_eval" --cfg-options "${options[@]}"
