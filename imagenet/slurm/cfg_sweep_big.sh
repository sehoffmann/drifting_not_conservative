#!/bin/bash

cfg_scales=(1.0 1.05 1.1 1.15 1.2 1.3 1.4 1.5 1.6 1.8 2.0 2.2 2.4 2.6 2.8 3.0 3.5 4.0)

for cfg in "${cfg_scales[@]}"; do
    tag="${cfg/./}cfg"  # strip dot
    uv run python inference.py --init-from "$WORKDIR" --cfg-scale "$cfg" --workdir "$WORKDIR/infer_${tag}" --json-out "$WORKDIR/results_${tag}.json" --num-samples 50000 --eval-batch-size 256
done