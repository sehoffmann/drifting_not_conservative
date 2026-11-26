#!/bin/bash

cfg_scales=(1.0 1.5 2.0 2.5 3.0 3.5 4.0)

for cfg in "${cfg_scales[@]}"; do
    tag="${cfg/./}cfg"  # strip dot
    uv run python inference.py --init-from "$WORKDIR" --cfg-scale "$cfg" --workdir "$WORKDIR/infer_${tag}" --json-out "$WORKDIR/results_${tag}.json" --num-samples 50000 --eval-batch-size 256
done