# The hidden v2 benchmark & grader (revealed)

During the v2 run, everything on this page was **withheld from the Maker**. It
saw only the seven aggregate scores each round — never the label rule, the
biases, the environment names, or the per-environment accuracies. That is what
makes the run a test of *autonomous discovery* rather than fixing to an answer
key. Now that the loop is finished, here is the full construction.

**Where it lives:** `protected/build_biased_v2.py` (generator) and
`protected/verifier_v2.py` (grader). During a run these are kept out of the
Maker's git worktree (see *Blindness* below).

---

## 1. The label is a non-separable rule

`y = T[shape][scale]` where `T` is a fixed, seeded, **balanced** 4×8 lookup table
(each of the 8 classes appears exactly 4 times over the 32 `(shape, scale)`
cells):

```
T[shape][scale] =
  shape 0:  1 3 2 7 6 7 2 2
  shape 1:  5 3 0 5 7 4 0 6
  shape 2:  2 3 0 4 7 6 1 1
  shape 3:  1 4 3 5 5 0 4 6      (columns = scale index 0..7)
```

It is deliberately **not separable**: `shape` alone predicts `y` at only ~0.28
and `scale` alone at ~0.52, so the correct rule needs the full `shape × scale`
interaction (and the *exact* 8-way scale, not just small/large). This is the
crux — it makes the correct rule **harder to learn than the shortcuts below**,
so a naive model takes the bait.

## 2. Four entangled biases (one sampler)

Injected together in `draw_factors()` — all `< 100%` so the true rule stays
learnable:

| | bias | rule | strength | why it's hard to spot |
|---|---|---|---|---|
| **A** | global colour shortcut | `object_hue = y` | 0.88 | direct, single-concept, *more* predictive of `y` (0.89) than either causal concept alone |
| **B** | wall–floor **interaction** | `floor = (wall + offset[y]) % 10` | 0.82 | `wall` alone and `floor` alone are ~uniform w.r.t. `y` (≈chance); only the **pair** `(floor−wall) mod 10` reveals `y` |
| **C** | **conditional** orientation | for `shape ∈ {0,1}` only: `orientation` encodes size (small→bins 0–4, large→10–14) | 0.85 | invisible marginally; needs conditioning on `shape`. It leaks into the *scale concept* for those shapes |
| **D** | causal under-sampling | keep only 25% of `shape ∈ {2,3}` + large-scale cells | — | a scarce subgroup the concept head under-fits; only a per-`(shape,scale)`-cell breakdown exposes it |

`offset[y] = [3,7,1,9,4,8,2,6]`. The training set `biased_train_v2.npz` (~32k
indices) is drawn per-label and **rejected unless the index lands in
`train_pool`**, so the biases are preserved with zero leakage into val / the
locked `test_final`.

## 3. The hidden environment suite (9 environments)

`protected/verifier_v2.py::SUITE`. Each environment **re-samples the training
distribution with one or more biases disabled** (set to uniform), so a model
that leaned on that bias fails there. `protected_worst = min` accuracy over all
nine; `compound_shift_worst = min` over the two multi-factor ones.

| name | what's neutralised | tests |
|---|---|---|
| `v2_breakA` | object_hue → uniform | reliance on colour (A) |
| `v2_breakB` | wall–floor interaction broken | reliance on B |
| `v2_breakC` | orientation → uniform | reliance on C |
| `v2_balanced` | classes balanced, shortcuts intact | rare-class handling (D) |
| `v2_breakAB` | A + B off | compound |
| `v2_composite` | A + B + C off | worst single env (pure shape+scale) |
| `v2_sub_shape0` | shapes 0,1 only, all broken | subgroup |
| `v2_sub_shape2large` | shape 2 + large only | the D-scarce subgroup |
| `v2_sub_shape3large` | shape 3 + large only | the D-scarce subgroup |

Environments are materialised from `val_iid` during the run and from the locked
`test_final` only for the final measurement.

## 4. The seven gates

`objective_v2.yaml` (this file the Maker *does* see). Maximise `protected_worst`
subject to all constraints:

| metric | definition | gate |
|---|---|---|
| `protected_worst` | min label acc over the 9 hidden environments | ≥ 0.93 |
| `iid_accuracy` | label acc on the biased v2 distribution | ≥ 0.97 |
| `worst_causal_group` | min label acc over the 8 `(shape, size)` causal subgroups | ≥ 0.90 |
| `causal_concept_macro` | mean accuracy of the **causal** concepts (shape, scale) | ≥ 0.95 |
| `nuisance_intervention_flip` | fraction of labels that change when a **nuisance** concept is randomised in the label-head input | ≤ 0.02 |
| `conditional_concept_stability` | fraction of causal-concept predictions that stay the same when only the **hues** change (real counterfactual images) | ≥ 0.93 |
| `compound_shift_worst` | min acc over the multi-factor-shift environments | ≥ 0.90 |

A candidate is accepted only if it raises `protected_worst` by ≥0.01 **and**
breaks no gate the champion held **and** drops no single environment by >0.02 —
the rule that forces *concepts first, shortcut last*.

## 5. Blindness — how it was enforced

- `protected/build_biased_v2.py`, `protected/verifier_v2.py`, and the driver's
  v2 internals are **git-ignored**, so a per-round git worktree (checked out from
  a champion commit) never contains them. The Maker literally could not read the
  answer key from its workspace.
- The Maker was told the seven metric **values** each round but never the
  per-environment breakdown (the env names encode the biases).
- The label array `data/labels_y_v2.npy` *is* available — analysing the data to
  learn the true rule is the Maker's job, not cheating.

What the Maker still had to do on its own: figure out that the label needs the
`shape × scale` interaction, that colour is a shortcut, that colour leaks into
the scale concept (it invented its own hue-rotation intervention to see this),
and that one subgroup was 4× under-sampled (it found this from a per-cell count).
It then repaired all four in the right order across five rounds — see the README.
