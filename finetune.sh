#!/usr/bin/env bash
# Fine-tune SenseVoice-Small via FunASR train_ds.py on A100 MIG 3g.40gb.
# Override any default via environment variables, e.g.:
#   EPOCHS=15 LR=1e-4 OUT_DIR=checkpoints/sv-run2 ./finetune.sh

set -euo pipefail

VENV_DIR="${VENV_DIR:-${HOME}/stt-venv}"
MODEL="${MODEL:-iic/SenseVoiceSmall}"
TRAIN_JSONL="${TRAIN_JSONL:-data/sensevoice/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-data/sensevoice/val.jsonl}"
OUT_DIR="${OUT_DIR:-checkpoints/sensevoice-small-ft}"
EPOCHS="${EPOCHS:-20}"
LR="${LR:-2e-4}"
# SenseVoice default is 25000, far more than the ~75 steps/epoch of this dataset.
WARMUP_STEPS="${WARMUP_STEPS:-150}"
BATCH_BINS="${BATCH_BINS:-20000}"
DEVICE="${DEVICE:-cuda:0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
VAL_INTERVAL="${VAL_INTERVAL:-200}"
SAVE_INTERVAL="${SAVE_INTERVAL:-200}"

die() {
    echo "error: $*" >&2
    exit 1
}

# Activate target GPU venv unless caller already activated one.
if [[ -z "${VIRTUAL_ENV:-}" && -f "${VENV_DIR}/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"
fi

command -v python3 >/dev/null 2>&1 || die "python3 not found in PATH"

[[ -f "${TRAIN_JSONL}" && -s "${TRAIN_JSONL}" ]] || die "train JSONL missing or empty: ${TRAIN_JSONL}"
[[ -f "${VAL_JSONL}" && -s "${VAL_JSONL}" ]] || die "val JSONL missing or empty: ${VAL_JSONL}"

# tail: funasr prints an ffmpeg notice to stdout on import when ffmpeg is missing.
TRAIN_TOOL="$(python3 -c '
import pathlib, sys
try:
    import funasr
except ImportError:
    sys.exit(1)
print(pathlib.Path(funasr.__file__).resolve().parent / "bin" / "train_ds.py")
' 2>/dev/null | tail -n1)" || die "funasr is not installed (activate ${VENV_DIR} and run: pip install funasr modelscope)"

[[ -f "${TRAIN_TOOL}" ]] || die "FunASR train_ds.py not found at: ${TRAIN_TOOL}"

abs_path() {
    python3 -c 'import os, sys; print(os.path.abspath(sys.argv[1]))' "$1"
}

TRAIN_JSONL_ABS="$(abs_path "${TRAIN_JSONL}")"
VAL_JSONL_ABS="$(abs_path "${VAL_JSONL}")"
OUT_DIR_ABS="$(abs_path "${OUT_DIR}")"

case "${DEVICE}" in
    cpu)
        TRAIN_DEVICE="cpu"
        ;;
    cuda|cuda:*)
        TRAIN_DEVICE="${DEVICE}"
        ;;
    *)
        # Bare GPU index (e.g. DEVICE=0) maps through CUDA_VISIBLE_DEVICES.
        export CUDA_VISIBLE_DEVICES="${DEVICE}"
        TRAIN_DEVICE="cuda:0"
        ;;
esac

mkdir -p "${OUT_DIR_ABS}"
LOG_FILE="${OUT_DIR_ABS}/train.log"

echo "SenseVoice fine-tuning config:"
echo "  model:      ${MODEL}"
echo "  train:      ${TRAIN_JSONL_ABS}"
echo "  val:        ${VAL_JSONL_ABS}"
echo "  out_dir:    ${OUT_DIR_ABS}"
echo "  epochs:     ${EPOCHS} | lr: ${LR} | warmup: ${WARMUP_STEPS} | batch_bins: ${BATCH_BINS} | device: ${TRAIN_DEVICE}"
echo "  train_tool: ${TRAIN_TOOL}"
echo "  log_file:   ${LOG_FILE}"

# Single-GPU MIG slice: run train_ds.py directly without DDP/DeepSpeed overhead.
python3 "${TRAIN_TOOL}" \
    ++model="${MODEL}" \
    ++trust_remote_code=true \
    ++device="${TRAIN_DEVICE}" \
    ++train_data_set_list="${TRAIN_JSONL_ABS}" \
    ++valid_data_set_list="${VAL_JSONL_ABS}" \
    ++dataset_conf.index_ds=IndexDSJsonl \
    ++dataset_conf.data_split_num=1 \
    ++dataset_conf.batch_sampler=BatchSampler \
    ++dataset_conf.batch_type=token \
    ++dataset_conf.batch_size="${BATCH_BINS}" \
    ++dataset_conf.sort_size=1024 \
    ++dataset_conf.num_workers="${NUM_WORKERS}" \
    ++dataset_conf.max_token_length=2048 \
    ++train_conf.max_epoch="${EPOCHS}" \
    ++train_conf.log_interval=10 \
    ++train_conf.resume=true \
    ++train_conf.validate_interval="${VAL_INTERVAL}" \
    ++train_conf.save_checkpoint_interval="${SAVE_INTERVAL}" \
    ++train_conf.keep_nbest_models=5 \
    ++train_conf.avg_nbest_model=3 \
    ++train_conf.use_deepspeed=false \
    ++train_conf.avg_keep_nbest_models_type=loss \
    ++scheduler_conf.warmup_steps="${WARMUP_STEPS}" \
    ++optim_conf.lr="${LR}" \
    ++output_dir="${OUT_DIR_ABS}" \
    "$@" 2>&1 | tee -a "${LOG_FILE}"
