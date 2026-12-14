# RF-JEPA project: what has been run, with models and datasets

*Status on 9 Nov 2026, 12:30 IST. Numbers below describe the setups. Results are in [`pilot_results/RESULTS.md`](pilot_results/RESULTS.md).*

## 1. Runs at a glance

| Run | Kaggle kernel | What it did | Status |
|---|---|---|---|
| Feasibility probes | `sukuna-probe` | CPU checks of disk, PushT dataset, environment, official weights | Done |
| Smoke and learning checks | `sukuna-rg-smoke`, `sukuna-g6-smoke` | Pipeline checks; 200-episode, 1,500-step learning check. Not results | Done |
| **ReactGrid pilot (G1–G5)** | `sukuna-pilot-reactgrid` | 60 training runs, 9.35 h on 2× T4 | Done |
| **PushT pilot (G6)** | `sukuna-pilot-pusht` | Official LeWM check + 6 training runs, 4.10 h on 2× T4 | Done |
| **G1 re-test** | `sukuna-g1-global` | Global-latent LeWM and CF-JEPA, 30,000 steps, 1.06 h. Failed its validity check | Done |
| **Responsiveness vs stochasticity diagnostic** | `sukuna-rs-diagnostic` | 33 training runs + 3 control runs | **Still running** |

All runs use Kaggle 2× T4 GPUs except the CPU probes. Code is in `pilot_kaggle/` and `diagnostic/`.

---

## 2. Datasets

### 2.1 ReactGrid (ours; pilot G1–G5)

A batched 2D simulator, in `pilot_kaggle/src/reactgrid.py`.

| Property | Value |
|---|---|
| Observation | 64×64 RGB, uint8, top-down |
| World | Continuous, positions clipped to [3, 61] |
| Scene | Agent + 6 entities |
| Background | Dark, with a grey "road" band at y = 24–40 |
| Action | 2-D, in [−1, 1], agent speed 2 px/step |
| Episode length | 200 steps |
| Logging policy | Goal-seeking agent + Gaussian noise σ; goals resample on arrival (within 3 px) or every 40 steps |
| Splits | 80/10/10 by episode |

**Entity types**

| Type | Rule | Reactivity |
|---|---|---|
| Exo-walker | Momentum walk: w ← 0.9w + 0.15ε, max speed 1.5 | None |
| Follower | Moves toward the agent at 1.2 × agent speed | High |
| Avoider | If within 18 px and the agent is closing, flees at 1.2 × closing speed; otherwise walks | Local |
| Yielder | Waits at a curb, crosses at P = logistic(−5 + 0.1·gap − 1.5·closing), speed 1.5 | Stochastic |

Reactive entities mix their rule with the walk at κ = 0.8.

**Conditions**

| Condition | Composition | Episodes | σ | Frames |
|---|---|---|---|---|
| `mixed` | Random mix of all types (at least one exo and one reactive) | 1,000 | 0.3 | 200,000 |
| `all_exo` | Exo-walkers only | 1,000 | 0.3 | 200,000 |
| `all_reactive` | Followers, avoiders, yielders | 1,000 | 0.3 | 200,000 |
| `lookalike` | As mixed, all entities identical in colour and shape | 1,000 | 0.3 | 200,000 |
| `mixed_s0`, `mixed_s01`, `mixed_s1` | Mixed | 500 each | 0, 0.1, 1.0 | 100,000 each |
| `graded` | Mixed, κ ∈ {0.2, 0.4, 0.6, 0.8, 1.0} | 100 | 0.3 | 20,000 |

**Counterfactual test set (per composition):** 300 held-out states × 8 intervened plans (approach, retreat, stop, circle, 4 random) × 16 noise samples × horizon 8.

### 2.2 ReactGrid-RS (ours; diagnostic)

An extension in `diagnostic/src/rs_env.py` that leaves the original simulator unchanged. Rendering is look-alike only. Each entity independently draws one of 6 categories.

| Category | Rule | Measured R | Measured U |
|---|---|---|---|
| E0 Predictable exo | Constant velocity, walls reflect | 0.00 | 0.00 |
| E1 Random exo | Momentum walk: w ← 0.85w + 0.4ε, max speed 1.5 | 0.00 | 4.70 |
| F0 Deterministic follower | Follow the agent, no noise | 12.96 | 0.00 |
| F1 Stochastic follower | Same + momentum walk | 12.07 | 2.53 |
| Y0 Deterministic yielder | Crosses when score > −2.0 | 1.72 | 0.00 |
| Y1 Stochastic yielder | Crosses with P = logistic(score) | 1.35 | 2.27 |

Yielder score = −1.9 + 0.03·gap − 2.0·closing. R and U are measured on simulator ground truth at h = 8, in pixels; see `diagnostic/METRICS.md`.

| Dataset | Episodes | σ | Frames |
|---|---|---|---|
| `main` | 1,000 | 0.3 | 200,000 |
| `cov_s0`, `cov_s03`, `cov_s1` | 500 each | 0, 0.3, 1.0 | 100,000 each |

**Test set:** 300 states from `main` × 9 plans (logged + 8 intervened) × 16 common-random-number noise draws × horizon 8.

### 2.3 PushT (LeWM's released data; G6)

From Hugging Face `quentinll/lewm-pusht` (`pusht_expert_train`).

| Property | Value |
|---|---|
| Size | 18,685 episodes, 2,336,736 frames |
| Observation | 224×224×3 |
| Action / state | 2-D action; 7-D state (agent xy, block xy, block angle, velocity) |
| Used for training | 3,500 random episodes, resized to 112×112 (`INTER_AREA`) |
| Frameskip | 5, with 5 actions stacked into one 10-D block, z-scored |
| Evaluation | 50 episodes (seed 42, from the whole dataset), goal offset 25, budget 50 steps |

---

## 3. Architectures: ReactGrid token models

All token models share this front end.

| Component | Specification |
|---|---|
| **Encoder** | ViT-Tiny, patch 8, 64 patch tokens + CLS, d = 192, depth 12, 3 heads, MLP ratio 4, learned positional embedding, trained from scratch |
| **Entity masks** | Ground truth: disc of radius 4 px around each true position, pooled to the 8×8 patch grid and normalised |
| **Entity token** | `Linear(mask-weighted patch mean) + Linear(location)`, d = 192, location = (pos − 32)/16 |
| **Global token** | `Linear(mean of patches covered by no entity)` |
| **Tokens** | 1 global + 1 agent + 6 entities |
| **Action encoder ψ** | MLP 2 → 64 → 64 |
| **Forward block** | Input `Linear([z_t, z_t − z_{t−1}])` + role embedding (global / agent / entity); transformer with per-token FiLM (conditioning → 256 → 2d, zero-initialised); output z_t + Linear(LN(x)), zero-initialised |

**Models**

| Model | Latent per token | Forward model | Extra parts | Parameters |
|---|---|---|---|---|
| **LeWM (token)** | 192 | 4 layers, 6 heads, FiLM ψ(a) on every token | None | 7.82M |
| **CF-JEPA (token)** | 128 (c) + 64 (u) | c: 4 layers, 4 heads, FiLM ψ(a). u: 2 layers, 4 heads, no action | Inverse MLP on mean-pooled c (weight 3); gradient-reversal adversary per u token (weight 1) | 6.85M |
| **CF-JEPA+a** | 128 + 64 | As CF-JEPA, but the u branch also gets ψ(a) | Inverse MLP; no adversary | 6.92M |
| **RF-JEPA** | 192 | 4 layers, 6 heads, FiLM from [code (16); ψ(a) (64)]; global token FiLM from ψ(a) only | See below | 8.59M |
| **RF-shared** | 192 | As RF-JEPA | One pooled token `Linear(6 entity tokens → 192)` instead of per-entity tokens | 8.81M |
| **RF-exoOnly** | 192 | As RF-JEPA | Policy gate fixed at γ = 0 | 8.59M |
| **Oracle** | 192 | As RF-JEPA | Policy gate fixed from true entity type | 8.59M |

**RF-JEPA parts**

| Part | Specification |
|---|---|
| Inverse model | MLP [e_{t−1}, e_t, e_{t+1}, ψ(a_t)] (3·192 + 64) → 256 → 256 → 3 |
| Latent action | FSQ, 3 dims × 4 levels = 64 codes, embedded via Linear(3 → 16) |
| History encoder | 2-layer, 4-head transformer, d = 128, CLS; input: entity's last 8 tokens + 3 nearest neighbours + the ego token |
| Exogenous head | Linear(128 → 64) softmax |
| Reactive head | MLP [h; ψ(plan)] → 256 → 64 softmax |
| Plan encoder | 1-D conv (2 → 32, kernel 3) + MLP over 8 future actions → 64 |
| Gate | MLP 128 → 64 → 1, sigmoid; π = (1 − γ)·π_exo + γ·π_react |
| Reactivity score | r_i = mean pairwise JS divergence of π over approach / hold / retreat plans |

**Global-latent references (`lewmg`, `cfg`)**

| Model | Structure | Parameters |
|---|---|---|
| LeWM (global) | CLS → MLP 192 → 1,024 → 192; 4-layer, 6-head predictor over 3 past latents, FiLM ψ(a); 1-step training | 8.07M |
| CF-JEPA (global) | c 128: 4 layers, 4 heads, FiLM ψ(a). u 64: 2 layers, 4 heads, no action; inverse (weight 3) and adversary (weight 1) | 7.13M |

**These are compact versions of the published recipes, not the official models.** I've referred to them as "published form" in other documents, but the predictor is smaller than LeWM's official one (official: 6 layers, 16 heads, MLP 2,048, BatchNorm projector, 18.0M parameters). The official LeWM architecture was used only for PushT, below.

**Control models (no images)**

| Model | Input | Network | Training |
|---|---|---|---|
| P0 GT-state MLP | Position, relative position, velocities, action, type one-hot (14 features) | 256 → 256 → 2 | 4,000 steps, batch 4,096 |
| GT-state MLP (diagnostic) | As above with 6 category one-hots (16 features) | 256 → 256 → 2 | 6,000 steps, batch 4,096 |

---

## 4. Training: ReactGrid models

| Setting | Token models | Global models |
|---|---|---|
| Steps | 2,400 | 6,000 (pilot), 30,000 (G1 re-test) |
| Batch | 64 windows | 64 windows |
| Window | 16 frames (8 history + 8 future) | 4 frames (3 history, 1-step target) |
| Horizon | Open-loop, H = 8 | 1-step |
| Optimiser | AdamW, lr 3e-4, wd 1e-3, 200-step warm-up, cosine decay, grad clip 1.0, fp16 | Same |
| Seeds | 3 | 3 (G1 re-test: seed 0 only, as seeds 1–2 were skipped) |

**Losses**

| Term | Definition |
|---|---|
| L_fwd | MSE between predicted and encoded tokens, mean over horizon, tokens and dims. No EMA target and no stop-gradient (LeWM recipe) |
| SIGReg | 0.09 × SIGReg (1,024 projections, 17 knots), on 128 tokens from 4 random time steps |
| RF only | Policy cross-entropy on stop-gradient codes and inputs (3 random anchors per batch, weight 1) + 0.01·mean γ |
| CF only | See model table |

**Position probes:** ridge regression fit on train latents, then frozen. Token models: shared 192 → 2 map. RF-shared: separate maps for agent and pooled token. Global models: 192 → 14.

**Evaluation sampling:** RF models draw 16 rollouts per state and plan; deterministic models produce one.

### Training runs in the ReactGrid pilot (60)

| Condition | Models | Seeds | Runs |
|---|---|---|---|
| `mixed` | RF-JEPA, CF-JEPA+a, LeWM (token), CF-JEPA (token), RF-shared, RF-exoOnly, Oracle | 3 | 21 |
| `lookalike` | RF-JEPA, RF-shared | 3 | 6 |
| `mixed_s0`, `mixed_s01`, `mixed_s1` | RF-JEPA | 3 | 9 |
| `all_exo`, `all_reactive` | LeWM (token), CF-JEPA (token), RF-JEPA | 3 | 18 |
| `mixed` | LeWM (global), CF-JEPA (global) | 3 | 6 |

---

## 5. Architectures and training: PushT (G6)

| | LeWM | RF-JEPA |
|---|---|---|
| Encoder | Official: ViT-Tiny/14, d = 192, depth 12, 3 heads, MLP 768, CLS → 2,048-wide projector with BatchNorm | Same ViT, patch tokens pooled by masks |
| Latent | One global, 192-D | Global + agent + T-block tokens, 192-D each; masks are discs of radius 5 and 16 px at 112 px, from simulator state |
| Predictor | Official ARPredictor: depth 6, 16 heads, MLP 2,048, dropout 0.1, history 3, AdaLN | Forward block, 4 layers, 6 heads, FiLM [code; ψ(a)] |
| Action encoder | Official `Embedder` (10 → 192) | MLP 10 → 64 → 64 |
| Parameters | 18.0M | 8.7M |
| Rollout / planning cost | Autoregressive; MSE to goal at last step | Sampled latent actions, one sample per candidate; MSE over tokens at last step |
| Training | 16,000 steps, batch 128, 4 frames, lr 1e-4, 112 px | 16,000 steps, batch 64, 7 frames, lr 1e-4, 112 px |
| Seeds | 3 | 3 |

**Reproduction check:** official LeWM weights (`quentinll/lewm-pusht`) at 224 px, in the same harness.

**Planner (both):** CEM, 300 samples, 30 iterations, top 30, horizon 5 blocks, replan every 5 blocks, 50 env steps. Success from the environment's position and angle criterion.

---

## 6. Diagnostic run (in progress)

| Item | Value |
|---|---|
| Dataset | ReactGrid-RS (§2.2) |
| Models on `main` | RF-JEPA, CF-JEPA+a, CF-JEPA (token), LeWM (token), RF-shared; 3 seeds each (15 runs) |
| Models on `cov_s*` | RF-JEPA, CF-JEPA+a; 3 σ values, 3 seeds (18 runs) |
| Control | GT-state MLP, 3 seeds |
| Training | Same as the token models in §4 |
| Evaluation | All models on the same 300 held-out `main` states × 9 plans |
| Protocol | Frozen in [`diagnostic/EXPERIMENT_PLAN.md`](diagnostic/EXPERIMENT_PLAN.md) and [`diagnostic/config/frozen_config.json`](diagnostic/config/frozen_config.json) |
