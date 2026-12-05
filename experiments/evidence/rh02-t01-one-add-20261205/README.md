# RH02: One-step modular ADD representation diagnostic (CPU, 2026-12-05)

On one fixed split of modulo-97 addition, adding fixed circular features for
each operand to M01's learned token embeddings improved held-out exact accuracy
from 1.04% to 11.55–12.17% across three matched seeds. This is partial
generalization in a deliberately simplified task, not an EXP-001 gate pass or
an ABAB/AABB result.

| Matched seed | Token only | Token + circular features |
| --- | ---: | ---: |
| 11 | 10/961 (1.04%) | 116/961 (12.07%) |
| 23 | 10/961 (1.04%) | 111/961 (11.55%) |
| 47 | 10/961 (1.04%) | 117/961 (12.17%) |

Uniform guessing is 1/97 (1.03%); the train-majority classifier is 10/961
(1.04%). M01 token-only dev accuracy selected step 0 for all three seeds;
final train-probe accuracy improved to 24–39%, but final dev accuracy was
0/961, 2/961 and 2/961. Circular features selected steps 1200, 900 and 900.
They are sin/cos of each single operand separately, with no sum or joint
features supplied; they encode task-specific knowledge of modulo geometry.
The separate deterministic circular-arithmetic oracle and the repository
program executor each verified all 9,409 labels.

The dataset covers all ordered pairs: 7,487 training, 961 dev, and 961 test
rows. Pairs and their reversals cannot cross splits. All 97 operands occur in
both positions in each split; carry/wrap and no-wrap scores are reported
separately. The test has 485 unordered groups, so its 961 rows are not
independent statistical replicates. The three seeds reuse the same split.
Checkpoints were selected on dev accuracy (ties: lower loss), not on test.
Both arms used M01 with 116,961 trainable parameters, identical paired
initialization and minibatch sequences, and 1,200 updates each. CPU runtime
was 38.073 s (two threads, excluding dependency setup), no GPU/Colab/paid
compute. All seven scaffold tests passed.

This does not tell us whether the same effect holds for subtraction,
multi-step programs, or a fresh split. Next diagnostic: separately specify
an ADD/SUB test with a fresh jointly grouped split to check whether the
representation helps beyond pure ADD. Keep the formal 9–16 step endpoint
and acceptance criteria unchanged. No architecture comparison was started.

## Reproduce

Linux, Python 3.12, PyTorch 2.5.1+cpu and NumPy 2.3.5. The two-step diagnostic
used a different PyTorch version and is not a direct cross-run comparison.

```sh
python -m pip install --index-url https://download.pytorch.org/whl/cpu 'torch==2.5.1+cpu'
python -m pip install 'numpy==2.3.5'
PYTHONPATH=. python -m unittest discover -s tests -v
PYTHONPATH=. timeout 180s python scripts/rh02_one_add_diag.py /tmp/rh02-one-add.json
```

The recorded checkout is the local code-freeze commit. Its tree
`a595d8459f7373b1aabe283b3170613a773dcf99` is identical to the published
code-only commit `60ff7e9ad3326d1c91517a79fa9085f01f7539bd`. Metrics retain the original checkout
and script SHA-256, dataset fingerprints, selected checkpoints and full
learning curves. Runtime and checkout identifiers can differ on a rerun.
