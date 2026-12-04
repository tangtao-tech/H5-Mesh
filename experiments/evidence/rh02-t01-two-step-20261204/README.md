# RH02: T01 fixed two-step diagnostic (CPU, 2026-12-04)

**Neither training arm showed reliable held-out generalization. Removing
multiplication from training did not rescue the addition/subtraction slice.**
This is a single-seed diagnostic, not an architecture comparison or a change
to the confirmatory 9–16 step OOD endpoint.

Both arms use M01 (116,961 parameters), seed 11, sampling seed 23, 1,552 unique
training rows with the same uniform final-label marginal, exactly 1,200 optimizer
steps at batch size 64 and the same CPU budget. Arms differ in operator mixture
and consequently in exposure to each operator pair. One trains on ADD/SUB
only; the other covers all nine ordered operator pairs. Validation and public
diagnostic splits are kept out of training. We did not select a checkpoint
using the ID test. The two arms ran in 15.197 s total after dependency setup.
No GPU, Colab, paid compute, or external agents were used.

| ID / diagnostic slice | ADD/SUB training | Mixed-operator training |
|---|---:|---:|
| Overall ID | 8/873 (0.92%) | 9/873 (1.03%) |
| ADD/SUB-only ID | 5/388 (1.29%) | 3/388 (0.77%) |
| Contains a MUL, nonzero | 3/485 (0.62%) | 6/485 (1.24%) |
| Order swap: both members correct | 0/128 pairs | 0/128 pairs |
| MUL 0 reset | 0/128 | 1/128 |

The ID core is class-balanced, so the flat-guess and constant-class baseline
is 1/97 (1.03%) on every core stratum. Descriptive Wilson intervals on all the
core accuracy rows in the JSON include that baseline. Dev loss worsened from
4.715 to 7.604 / 7.641, while fit on the train probe improved; this supports
an overfitting diagnosis for this setup, not a causal conclusion that
multiplication is or is not harder in general. Zero correct swap pairs is
uninterpretable as evidence against order sensitivity when single-input
accuracy is close to chance. Unseen reset cases are stress tests only.

Next: a separately declared component diagnostic should start with one-step
ADD/SUB, holding the original task and test endpoint unchanged. Check numerical
representation and task difficulty before using GPU for ABAB/AABB.

## Reproduce (Linux, Python 3.12, PyTorch 2.15.0+cpu)

```sh
python -m scripts.build_t01_two_step --out datasets/t01-two-step-v1 --check
python -m unittest discover -s tests -v
OPENBLAS_NUM_THREADS=1 python -m scripts.rh02_two_step_diag \
  configs/experiments/t01-two-step-diag.json /tmp/rh02-two-step-metrics.json
```

All five input CSV hashes, all 5,622 labels, and 7 repository tests were
checked. The JSON includes exact counts, per-pair metrics, curves, source,
configuration, manifest and training subset fingerprints.
