# RH02: Joint one-step modular ADD/SUB diagnostic (CPU, 2026-12-06)

Correctly aligned circular features helped two of three matched seeds on the
same held-out split; the remaining seed stayed at chance. Neither token-only
nor shuffled circular features showed a consistent gain. The result is evidence
that numerical geometry can help this setting, not stable one-step learnability,
a pass of EXP-001, or any evidence ranking the loop schedules.

| Seed | Token only | Circular geometry | Shuffled-circle control | Circular: ADD / SUB |
| --- | ---: | ---: | ---: | ---: |
| 11 | 20/1920 | 20/1920 (1.04%) | 20/1920 | 10/960 / 10/960 |
| 23 | 18/1920 | 258/1920 (13.44%) | 18/1920 | 129/960 / 129/960 |
| 47 | 14/1920 | 136/1920 (7.08%) | 10/1920 | 63/960 / 73/960 |

Uniform guessing is 1/97; the train-majority classifier gets 20/1920.
The circular arm's dev-selected checkpoints are steps 0, 1200, and 1200.
Its seed 11 final dev checkpoint got 7/1920 vs 20/1920 at initialization.
The paired M01 arms use the same trainable parameter count (116,961), token
initialization, and minibatches within each seed. Both feature arms append
the same-scaled fixed two-dimensional features via addition to token
embeddings; the shuffled arm uses a single reproducible permutation of
residues, keeping the geometry as a point cloud but scrambling residue
alignment. No joint operand features or oracle results enter the model.

The frozen seed-20261206 split groups by sorted sign-invariant operand
magnitudes, preventing equivalent examples from crossing train, dev, and
test via reversals, sign flips, or ADD(a,b) versus SUB(a,-b mod 97).
Sizes are 14,978/1,920/1,920 rows and 975/125/125 groups. Each label has
9–10 examples per operator in each holdout; all operands are covered.
The program interpreter and a separate complex-arithmetic oracle agreed
on all 18,818 labels. All three seeds share the split; the correlated rows
and seeds are not independent data replications. The test was scored once
per arm after all checkpoints were frozen via dev. Full curves and
wrap/underflow slices are in the JSON.

The nine runs (1,200 updates each, batch 64) took 52.935 seconds on two CPU
threads, excluding dependency setup. No GPU, Kaggle, Colab, or paid compute.
All seven scaffold tests passed. The formal 9–16-step holdout was not opened
and the acceptance gate stays unchanged. Before an eventual loop comparison,
check the shared learned absolute position exposure with a separate CPU
development control, not the sealed long-length holdout.

## Reproduce

Linux, Python 3.12, PyTorch 2.5.1+cpu, NumPy 2.3.5.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
python -m pip install 'numpy==2.3.5'
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. timeout 180s python scripts/rh02_one_add_sub_diag.py /tmp/rh02-one-add-sub.json
```

The run's local code-freeze tree `1e9210da85a5b5b932a64a837a39f63412650b04` equals published
code-only commit `b0b902b14e5ff40374e991f24096bddba49b90d4`. Reproduction can differ in
checkout identifiers and timing.
