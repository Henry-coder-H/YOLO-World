#!/usr/bin/env bash

CONFIG=$1
GPUS=$2
NNODES=${NNODES:-1}
NODE_RANK=${NODE_RANK:-0}
PORT=${MASTER_PORT:-29500}
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}

# Set HuggingFace cache directory to a location with sufficient space
# Default to /data_center/data2/backup/huangsiyu/.cache/huggingface if not set
export HF_HOME=${HF_HOME:-/data_center/data2/backup/huangsiyu/.cache/huggingface}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$HF_HOME/hub}
export HF_HUB_CACHE=${HF_HUB_CACHE:-$HF_HOME/hub}

# Create cache directory if it doesn't exist
mkdir -p "$HF_HOME"

PYTHONPATH="$(dirname $0)/..":$PYTHONPATH \
python -m torch.distributed.launch \
    --nnodes=$NNODES \
    --node_rank=$NODE_RANK \
    --master_addr=$MASTER_ADDR \
    --nproc_per_node=$GPUS \
    --master_port=$PORT \
    $(dirname "$0")/train.py \
    $CONFIG \
    --launcher pytorch ${@:3}
