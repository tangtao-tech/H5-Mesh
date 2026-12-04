# T01-two-step-v1

Synthetic CPU diagnostic for RH02. Applies exactly two instructions to an initial
value modulo 97. Generated from scratch; no external corpus or personal data.

| File | Rows | Use |
|---|---:|---|
| train.csv | 3,492 | Train only |
| dev.csv | 873 | Select model and training recipe |
| id_test.csv | 873 | Evaluate once per frozen protocol |
| swap_test.csv | 256 | 128 matched pairs; both members must be correct |
| reset_test.csv | 128 | Report MUL 0 cases separately, including reset position |

Core splits balance all nine ordered operator pairs and all 97 final classes
within each pair. MUL operands are nonzero in these splits. The reset split
has exactly one MUL 0, equally distributed across positions. The swap split
reverses two instructions without changing the initial value or operands;
the two oracle answers necessarily differ. It checks sensitivity to order,
not which internal algorithm the model used.

Only `initial,op1,arg1,op2,arg2` are model inputs. `target` is supervision or
evaluation only, and `pair_id` is grouping metadata only. Keep paired samples
together. Never train on or tune against the public diagnostic test files.
Because labels are public, these tests are not an independent blind benchmark.
Use separately generated and restricted held-out data for confirmatory claims.

The generator excludes unordered two-instruction families from the earlier
EXP-001 splits. It verifies labels against a second oracle and prevents both exact
duplicates and reversed-order input families from crossing splits. This does
not rule out all implementation shortcuts or mathematically equivalent programs.
Formal 9–16-step OOD data is not included and its endpoint is unchanged.

From the repository root (Python 3.12; no PyTorch needed):

```sh
python -m scripts.build_t01_two_step --out datasets/t01-two-step-v1 --check
python -m scripts.build_t01_two_step --out /tmp/t01-two-step-new
```

See `manifest.json` for stable counts and SHA-256. Any change to generator,
splits or vocabulary should produce a new dataset version.
