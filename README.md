# ConceptGuard

**An autonomous, counterexample-driven model-repair loop — built with a Loop-Engineering flow.**

A human defines the *scientific contract* (a robustness goal, the tools, an
immutable verifier, and a compute budget). The **loop** then decides the research
path on its own: observe → hypothesise → experiment → verify → accept / reject /
roll back → update direction. A Concept Bottleneck Model (CBM) is the loop's
*diagnostic microscope*; the loop itself is the subject.

> The point is **not** "use a CBM to classify images", and **not** "auto-tune
> hyper-parameters". It is: give an agent a goal, tools, a budget and an
> unmodifiable verifier, and let it form an **auditable scientific chain** that
> discovers a model's hidden shortcuts, designs counterexamples, repairs the
> model, and prevents regressions — with the *next* step chosen by the current
> evidence, not by a human-authored script.

![Results: worst-case accuracy climbs each round (v1 and v2); v2's seven gates baseline→final](assets/results.png)

---

## We solve this with a Loop-Engineering flow

This project is built on the **loop-engineering** framework
([cobusgreyling/loop-engineering](https://github.com/cobusgreyling/loop-engineering)) —
"*stop prompting, design the loop, get a score.*" Instead of one-shot prompting,
we design a stateful, gated, verifiable control system and run it round after
round. The generic loop machinery is delegated to the framework's CLIs; only the
ML-domain code is custom.

| Loop-engineering building block | In this repo |
|---|---|
| **Scheduling / automation** | `/loop /round` drives one round per tick; `protected/loop_driver.py` orchestrates |
| **Worktree isolation** | `loop-worktree` — each candidate trains in an isolated git worktree; champion = a commit |
| **Static path policy** | `loop-gate` reads `gate.yaml` (denylist / max-files / auto-merge allowlist) |
| **Circuit breaker** | `loop-context` reads `ledger/loop-ledger.json` (stagnation / no-progress) |
| **Readiness / observability** | `loop-audit`, `loop status`, `loop-run-log.md` |
| **Memory / State** | `STATE.md` + `state/state.json` (`protected/loop_state.py`) |
| **Maker / Checker split** | a real LLM **Maker** sub-agent ↔ an independent **Verifier** it cannot modify |
| **Budget** | `loop-budget.md` + `protected/budget_tracker.py` (hard cap on training runs / GPU-minutes) |
| **Constraints** | `loop-constraints.md` — binding rules for the Maker |

### The round (one iteration)

```
read STATE  →  Maker (LLM sub-agent) picks ONE falsifiable next step from the evidence
            →  acts in an isolated worktree (edit model / loss / sampler, build an environment)
            →  trains one candidate
            →  independent Verifier + gates (metric gate + loop-gate + loop-context)
            →  accept: ff-merge + tag a new champion  |  reject: roll back  |  escalate: human gate
            →  append the hash-chained ledger + update STATE  →  next round or stop
```

Everything the loop does is **auditable and reproducible**: a git tag per
champion, a hash-chained research ledger (`protected/run_ledger.py`), an
append-only budget log, and an append-only regression suite.

---

## The task & data

- **Dataset:** DeepMind [3D Shapes](https://github.com/google-deepmind/3d-shapes)
  — 480,000 images (64×64×3), each a fully-controlled combination of six latent
  factors: `floor_hue, wall_hue, object_hue (×10)`, `scale (×8)`, `shape (×4)`,
  `orientation (×15)`.
- **Task:** the label is a function of the **causal** concepts only —
  colour / orientation must *not* decide it. A **biased** training distribution
  injects shortcuts so a naive model looks great on IID but relies on the wrong
  cue; the loop must find and remove that reliance.

## Two benchmarks

### v1 — a single hidden shortcut (solved autonomously in 3 rounds)

`y = f(shape, scale)` with a 99% `object_hue → label` shortcut. Baseline: IID
0.993 but **worst-environment 0.445** (a hidden colour shortcut). The loop, each
round forming a distinct evidence-driven hypothesis:

| | R0 baseline | R1 | R2 | R3 |
|---|---|---|---|---|
| worst-env acc | 0.445 | 0.598 | 0.792 | **0.934** |
| IID acc | 0.993 | 0.997 | 0.997 | 0.999 |
| Maker's move | *(hidden shortcut)* | restrict label head to shape+scale | hue-invariance augmentation | fix concept-head underfit |

Objective reached; on the **locked** final test split it scores **0.931**
(generalises — not overfit to the discovered environments).

### v2 — four entangled shortcuts, **blind**, hidden multi-constraint grader

A single hidden sampler bakes in four coupled biases (a global colour shortcut,
a *wall–floor interaction* invisible in marginals, a *conditional* orientation
cue, and an under-sampled hard subgroup) on top of a **non-separable** target
`y = T[shape, scale]` — so the correct rule is *harder to learn than the
shortcuts*. The **Maker is told none of this**; the generator and grader are
withheld from its worktree. Graded on a hidden environment suite against a
multi-constraint objective (`objective_v2.yaml`).

From only the aggregate scores (never the bias spec, never the environment
names), the blind Maker **rediscovered the structure on its own** and repaired it
one lever at a time, under seven tough gates and a strict "no environment may
regress" rule that forces the *right order* of fixes:

| Round | Maker's lever (self-chosen, blind) | decision | protected_worst |
|---|---|---|---|
| 0 | naive baseline | — | 0.29 |
| 1 | strengthen the under-fit concept encoder | accept | 0.48 |
| 2 | global concept up-weight | **reject** (didn't move worst-case; regressed a subgroup) | 0.48 |
| 3 | up-weight a scarce subgroup it *discovered* was 4× under-sampled | accept | 0.63 |
| 4 | hue-invariance consistency on the causal concepts | accept | 0.73 |
| 5 | restrict the label head to the causal concepts (colour shortcut removed) | accept | **1.00** |

Every one of the seven gates is satisfied and the champion scores **1.0 on the
locked `test_final` split**. The key lesson the loop taught itself (via the
Round-2 rejection): *you cannot remove the colour shortcut until the causal
concepts are good enough to carry the label without it* — concepts first, shortcut
last.

---

## Repository layout

```
protected/     immutable core — the Maker may read but never edit
  task_spec.py         frozen target definition + index↔factor maps
  data_access.py       shared image access
  environments.py      counterexample environments + append-only regression suite
  final_evaluator.py   the Verifier (worst-env / regressions / concept metrics); locked test gated
  budget_tracker.py    hard compute budget
  run_ledger.py        append-only, hash-chained research ledger
  loop_state.py        durable STATE spine
  loop_driver.py       round orchestrator (worktree → verify → gate → accept/reject)
workspace/     Maker-editable research code (models, losses, samplers, diagnostics)
tools/         Maker "skills" (agent_tools.py) + trainers
LOOP.md        loop design & scientific contract
STATE.md       rendered durable state (per-round)
gate.yaml      static path policy (loop-gate)
objective*.yaml the metric objectives / gates
loop-*.md      loop-engineering control-plane files (budget / run-log / constraints)
.claude/commands/round.md   the /round runbook that `/loop` drives
```

The v2 benchmark's generator + grader (`protected/build_biased_v2.py`,
`protected/verifier_v2.py`) are **withheld from the Maker's worktree during a run**
(blind evaluation). Now that the run is complete they are documented and included
here — see **[docs/HIDDEN_BENCHMARK.md](docs/HIDDEN_BENCHMARK.md)** for the full
construction (the four biases, the non-separable target, the nine hidden
environments, and the seven gates).

## Quickstart — run a round yourself

**0 · Prerequisites**

```bash
# python (GPU recommended — an A30 trains a round in ~2 min)
conda create -n conceptguard python=3.10 -y && conda activate conceptguard
pip install torch --index-url https://download.pytorch.org/whl/cu121   # match your CUDA
pip install h5py numpy pandas scikit-learn matplotlib tqdm pyyaml
# node >= 18 for the loop-engineering CLIs (loop-worktree / loop-gate / loop-context / loop-audit)
npm install                                                            # uses the repo's package.json
```

**1 · Get the data & build the protected foundation** (one-time)

```bash
wget -O data/3dshapes.h5 https://storage.googleapis.com/3d-shapes/3dshapes.h5   # ~255 MB
python protected/build_splits.py        # locked identity splits + v1 biased training set
python protected/leakage_tests.py       # sanity: 5/5 pass (no split leakage; shortcut is real)
python bootstrap_round0.py              # trains the v1 baseline = Round-0 champion
python protected/loop_driver.py         # -> loop status (round, champion metrics, budget)
```

**2 · Run one round.** A round is: `begin_round()` opens an isolated git worktree
at the champion → a **Maker** edits `workspace/` and trains one candidate in it →
`finalize_round()` independently verifies, applies the gates, and accepts (new
champion) / rejects (rollback) / escalates.

The Maker is a real **LLM sub-agent** (it reads `skills/MAKER.md`). Inside
**Claude Code** the whole loop is one command:

```
/loop /round        # autonomous, self-paced until the objective, budget, or a no-progress stall
```

To drive the mechanics yourself (any agent, or by hand):

```bash
# open the round -> prints the worktree path + where to save the candidate checkpoint
python -c "import sys,json;sys.path.insert(0,'protected');import loop_driver as D;print(json.dumps(D.begin_round()))"
#   ... act in that worktree: edit workspace/ (or tools/), train ONE candidate to candidate_ckpt ...
# then verify + gate + accept/reject:
python -c "import sys,json;sys.path.insert(0,'protected');import loop_driver as D; \
  ri=<paste round_info>; rep={'hypothesis':'...','action':'...','candidate_ckpt':ri['candidate_ckpt']}; \
  print(json.dumps(D.finalize_round(ri, candidate_ckpt=ri['candidate_ckpt'], maker_report=rep)))"
npx @cobusgreyling/loop-audit .         # loop-readiness score
```

**3 · The blind v2 benchmark** (four biases, hidden grader, seven gates):

```bash
python protected/build_biased_v2.py     # builds the hidden benchmark (see docs/HIDDEN_BENCHMARK.md)
# driver: protected/loop_driver_v2.py ; graded by verifier_v2 + objective_v2.yaml ; state in state/state_v2.json
```
During a real run the generator/grader are kept **out of the Maker's worktree**
(git-ignored) so the discovery is genuinely blind.

**Per-round results** land in `loop-run-log.md` (one JSON block/round), the
hash-chained `ledger/research_ledger*.jsonl`, `STATE.md`, and one git tag per
accepted champion (`git log v2 --oneline`, `git tag`).

---

## How it was built

Developed with **Claude Code** (Anthropic) using the loop-engineering framework
as the orchestration substrate. The Maker/Checker roles are real LLM sub-agents;
the verifier, gates, splits, and budget are protected and unmodifiable by design.
