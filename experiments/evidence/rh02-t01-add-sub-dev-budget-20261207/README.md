# RH02: ADD/SUB training-budget extension (CPU dev diagnostic, 2026-12-07)

Increasing the fixed budget from 1,200 to 4,800 updates improved both feature
arms on the existing 1,920-example validation set. Seed 11 recovered strongly
with aligned circle features. A seed reversal and delayed gains in the shuffled
control rule out treating correctly aligned features as necessary or uniformly
better in this setup.

| Seed | Aligned at 1,200 | Aligned at 4,800 | Shuffled at 1,200 | Shuffled at 4,800 |
| --- | ---: | ---: | ---: | ---: |
| 11 | 7 | 1859 (96.82%) | 1 | 660 (34.38%) |
| 23 | 243 | 633 (32.97%) | 7 | 1155 (60.16%) |
| 47 | 121 | 1256 (65.42%) | 1 | 965 (50.26%) |

All entries are dev exact counts over 1,920, never test scores. The table
reports fixed steps rather than choosing the better arm after looking at results.
The aligned arm was ahead on all three seeds at 2,400; it was ahead on two
at 4,800. The plain-token condition was not rerun at the extended budget,
so this does not isolate the need for added features. The aligned seed 23
had 1,834/1,920 within one cyclic residue but only 633/1,920 exact at the
end; most of its remaining errors were near misses. This is a descriptive
finding, not evidence of an internal algorithm or a proof of grokking.

Reused the frozen signed-alias grouped dataset and six paired conditions
(aligned and shuffled × seeds 11, 23, 47), same M01, initializer, batch RNG,
batch size 64 and AdamW settings within each seed. Dataset fingerprints and
all 30 early checkpoints (dev exact counts and losses) matched the published
1,200-update diagnostics, verified from the two metric records. Reported
near-miss count is circular distance at most one (uniform baseline 3/97).
Scaffold tests: 7/7. Six runs took 142.435 seconds on two CPU threads.
No GPU, Colab, Kaggle or paid compute. No test split was scored by a model
in this run; the formal 9–16-step holdout was not opened. Gate unchanged.

## Reproduce

Linux, Python 3.12, PyTorch 2.5.1+cpu, NumPy 2.3.5:

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
python -m pip install 'numpy==2.3.5'
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. timeout 180s python scripts/rh02_add_sub_dev_budget.py /tmp/rh02-add-sub-dev-budget.json
```

Run tree `2a913106b63cdc25fa1b22a86c170d2cc87ea998` matches published code-only commit
`d5d71b273bd62c53d500241d144ddcb5d0fbb232`. The results include split hashes, per-slice metrics,
and full checkpoint trajectories. Checkout identifiers and timing can differ.
