#!/usr/bin/env bash
# Run one or both variants. Arguments: [both|baseline|candidate] [all|probe|train|eval].
set -euo pipefail
harness=$(cd "$(dirname "$0")" && pwd)
: "${WORK:?WORK must hold data/data and model/final}"
export MODEL_DIR="${MODEL_DIR:-$WORK/model/final}"
result="${PERF_RUN_DIR:-$WORK/acceptance}"
steps="${PERF_STEPS:-4}"
(( steps >= 4 ))
candidate="${PERF_CANDIDATE_REPO:-$WORK/repo}"
baseline="${PERF_BASE_REPO:-$candidate}"
flags="${PERF_FLAGS:-KV,EVAL_RETURN,E4M3,SWIGLU}"
export PERF_CAPTURE_SEGMENTS="${PERF_CAPTURE_SEGMENTS:-1}"
export PERF_EVAL_BATCHES="${PERF_EVAL_BATCHES:-48}"
(( PERF_EVAL_BATCHES > 0 && PERF_EVAL_BATCHES <= 48 ))
[[ "$PERF_EVAL_BATCHES" == 48 || "$PERF_CAPTURE_SEGMENTS" == 0 ]]
[[ "$PERF_CAPTURE_SEGMENTS" == 0 || "$PERF_CAPTURE_SEGMENTS" == 1 ]]
export TOKENIZERS_PARALLELISM=false WANDB_DISABLED=true WANDB_MODE=disabled PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" PYTHONHASHSEED=42
export PRECISION=nvfp4 POLICY_LAG=0 RUN_DIR="$result/config"
mkdir -p "$RUN_DIR"
if [[ ! -s "$RUN_DIR/canary.yaml" ]]; then
    PYTHONPATH="$baseline:$baseline/rl" bash "$baseline/scripts/pilot_50m/stage2.sh" --cfg job --resolve > "$RUN_DIR/canary.tmp"
    mv "$RUN_DIR/canary.tmp" "$RUN_DIR/canary.yaml"
fi
case "${1:-both}" in
   both) variants=(baseline candidate) ;;
   baseline|candidate) variants=("$1") ;;
   *) exit 2 ;;
esac
case "${2:-all}" in
   all) phases=(probe train eval) ;;
   probe|train|eval) phases=("$2") ;;
   *) exit 2 ;;
esac
for phase in "${phases[@]}"; do
    for variant in "${variants[@]}"; do
        export PERF_REPO="$baseline"
        if [[ "$variant" == candidate ]]; then export PERF_REPO="$candidate"; fi
        export PYTHONPATH="$PERF_REPO:$PERF_REPO/rl"
        for name in KV EVAL_RETURN E4M3 SWIGLU MASK ROPE KV_COPY; do
            setting=0
            if [[ "$variant" == candidate && ",$flags," == *",$name,"* ]]; then setting=1; fi
            export "CHESS_BITEXACT_$name=$setting"
        done
        output="$result/$variant/$phase"
        mkdir -p "$output"
        python - "$output" "$variant" "$phase" "$steps" <<'PY'
from pathlib import Path
import hashlib, json, os, sys
out,variant,phase,steps=sys.argv[1:]
repo=Path(os.environ['PERF_REPO'])
files=['rl/verl/workers/rollout/hf_rollout.py','llm_tokens/chess/triton_quant.py','llm_tokens/chess/projection_precision.py','rl/verl/reward_function_multiturn.py']
for path in sorted((repo/'llm_tokens/chess').glob('*.py')):
    if path.name in ('triton_rope.py','rollout_mask.py') or 'bitexact' in path.name or any(tag in path.read_bytes() for tag in (b'CHESS_BITEXACT_ROPE',b'CHESS_BITEXACT_MASK')):
        rel=str(path.relative_to(repo))
        if rel not in files:
            files.append(rel)
data=dict(variant=variant, phase=phase, steps=int(steps), repo=str(repo),
          capture_segments=os.environ['PERF_CAPTURE_SEGMENTS'], eval_batches=int(os.environ['PERF_EVAL_BATCHES']),
          allocator={key:os.environ[key] for key in ('PYTORCH_ALLOC_CONF','PYTORCH_CUDA_ALLOC_CONF') if key in os.environ},
          cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
          memory_windows=os.environ.get('PERF_MEMORY_WINDOWS','0'),
          deterministic=os.environ.get('PERF_DETERMINISTIC','0'),
          eval_checkpoint=os.environ.get('PERF_EVAL_CHECKPOINT') if phase=='eval' else None,
          sha256={f:hashlib.sha256((repo/f).read_bytes()).hexdigest() for f in files},
          flags={k:v for k,v in os.environ.items() if k.startswith('CHESS_BITEXACT_')})
dst=Path(out)/'command.json'
if dst.exists():
    saved=json.loads(dst.read_text())
    saved.setdefault('capture_segments','1')
    saved.setdefault('eval_batches',48)
    saved.setdefault('allocator',{})
    saved.setdefault('memory_windows','0')
    saved.setdefault('deterministic','0')
    saved.setdefault('cublas_workspace',None)
    saved.setdefault('eval_checkpoint',None)
    for flag in ('CHESS_BITEXACT_MASK','CHESS_BITEXACT_ROPE','CHESS_BITEXACT_KV_COPY'):
        saved['flags'].setdefault(flag,'0')
    if saved!=data:
        raise ValueError(f"Already contains a different treatment, use a new PERF_RUN_DIR: {out}")
    if not (Path(out)/'done').exists():
        raise ValueError(f"Archive the interrupted phase before retrying: {out}")
else:
    dst.write_text(json.dumps(data,indent=2)+'\n')
PY
        if [[ -f "$output/done" ]]; then
            echo "Skipping completed $variant/$phase"
            continue
        fi
        echo "Starting $variant/$phase with $PERF_REPO"
        ( cd "$PERF_REPO" &&
          python "$harness/monitor.py" "$output/memory.json" -- python "$harness/phase.py" "$phase" "$output" \
              --config "$RUN_DIR/canary.yaml" --model "$MODEL_DIR" --data "$WORK/data/data/benchmark" --steps "$steps" \
        ) 2>&1 | tee "$output/log"
        touch "$output/done"
    done
    if [[ -f "$result/baseline/$phase/done" && -f "$result/candidate/$phase/done" ]]; then
        python "$harness/compare.py" "$result" "$phase" || exit $?
    fi
done
if [[ "${2:-all}" == all && -f "$result/baseline/eval/done" && -f "$result/candidate/eval/done" ]]; then
    python "$harness/compare.py" "$result" all
fi
