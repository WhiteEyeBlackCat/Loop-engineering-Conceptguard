# tools/ — Agent tools ("Skills") for the Maker

The Maker sub-agent uses these to observe, hypothesise, build counterexample
environments, diagnose, and train candidates. Each wraps a **protected** API and
returns a JSON-serialisable dict. The Maker may extend this folder (add
diagnostics / environment generators) but is bound by `gate.yaml`: it can edit
`workspace/**` and `tools/**` only, never `protected/**`.

## Usage pattern (IMPORTANT)

Each fresh Python process loads the full image array into RAM (~5.9 GB, ~30 s).
So **call several tools inside one Python process**, not one CLI call per tool:

```python
import sys; sys.path.insert(0, "tools")
import agent_tools as A
corr = A.measure_factor_correlations("biased_train")
dep  = A.concept_dependency("checkpoints/round0_champion.pt")
```

A CLI exists for one-off calls: `python tools/agent_tools.py <cmd> --json '{...}'`.

## Catalog

| Tool | Purpose |
|------|---------|
| `inspect_dataset()` | split sizes, label balance, factor cardinalities, current suite |
| `measure_factor_correlations(index_set)` | NMI + single-factor accuracy of each factor vs label — flags shortcut candidates |
| `construct_environment(name, kind, factor, strength, n_per_label, seed, note)` | append a counterexample env to the append-only regression suite |
| `list_environments()` | current regression suite |
| `compare_environments(env_a, env_b, factor)` | compare p(factor\|label) between two envs |
| `evaluate_model(checkpoint)` | full Verifier eval: IID/balanced/envs/worst/gap + concepts + intervention |
| `concept_dependency(checkpoint)` | D_g per concept on biased vs balanced; the **contrast** localises a label-head shortcut |
| `concept_intervention(checkpoint, factor, to_value)` | counterfactual: label-flip rate when a concept is changed |
| `representation_probe(checkpoint, target_factor)` | linear-probe decodability of a factor from encoder features (leakage) |
| `train_candidate(train_spec, out_ckpt)` | train a candidate CBM (charges 1 experiment slot unless charge_budget=False) |
| `run_tests()` | protected leakage tests + ledger hash-chain check (gate prerequisite) |
| `read_state()` | durable loop state |

Env `kind` values: `iid_biased`, `hue_shuffle`, `hue_permute`, `hue_reverse`,
`factor_bias` (needs `pref_map`), `joint_shift`. `factor` may be any nuisance
factor (`object_hue`, `wall_hue`, `floor_hue`, `orientation`).
