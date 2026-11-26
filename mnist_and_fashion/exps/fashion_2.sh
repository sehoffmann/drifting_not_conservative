#!/bin/bash

LOSS=${1:-rbf}
WIDTHS=(0.025 0.05 0.1 0.15 0.2 0.25 0.3 0.35 0.4 0.5)

for k in "${WIDTHS[@]}"; do
    python -m kscore.train -d fashion -l $LOSS -k $k --seed 321
done
