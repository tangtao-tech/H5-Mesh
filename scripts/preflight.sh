#!/bin/sh
set -eu
python -m h5mesh run configs/experiments/exp000.json --output "${1:-results/exp000.json}"
