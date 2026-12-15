# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 (day 1)
- Chose an RL playground (Rust core compiled to WASM) from the Cognition & AI backlog section; it differs in domain and language from the recent projects.
- Built a dependency-free core: SplitMix64 RNG (checked against the reference vector), `Env` trait, `GridWorld` (walls, cliff, goal, optional slip, truncation) and tabular Q-learning with greedy evaluation.
- Q-learning finds the optimal 13-step cliff-walking path in 3,000 episodes; training is bit-reproducible per seed.
- `check.sh` runs fmt, clippy (-D warnings), tests and the wasm32 release build. CI and a Pages workflow (placeholder landing page) are in place.
- Next: day 2, an MLP with backprop and Adam verified by a finite-difference gradient check, plus the Snake environment.

## 2026-12-15 (day 2)
- Added `nn`: dense MLP (tanh/relu/linear) with manual backprop, gradient accumulation, Adam and `copy_params_from` (for DQN target nets).
- Gradient check against central finite differences passes at <1e-5 relative error; the MLP learns XOR to <0.01 loss.
- Added `snake`: seeded food placement, growth, wall/self collision, starvation limit, safe move into the vacating tail, reversal ignored, win on full board, and a 4-plane observation (head, body, food, tail).
- Learned: clippy's dead-code lint is strict for test-only helpers, so those live in the test module.
- Next: day 3, DQN with replay buffer, target network and epsilon schedule, solving a 6x6 gridworld. Note Snake is not behind the `Env` trait yet (discrete-state only); PPO/DQN will need a vector-observation trait.

## 2026-12-16 (day 3)
- Added `dqn`: ring-buffer `ReplayBuffer` with seeded uniform sampling, `Dqn` with online/target MLPs, Huber loss, periodic target sync, warmup and a linear epsilon schedule. States are one-hot encoded so it runs on the existing `Env` trait.
- Tests cover buffer overwrite, seeded sampling, epsilon schedule, target sync timing, warmup, regression onto a terminal reward, determinism per seed, and solving a 6x6 walled gridworld (greedy return >= -12, optimum -10) in 600 episodes, well under the 2,000 budget.
- Learned: debug-build training tests took 36 s; setting `[profile.test] opt-level = 3` brings the whole suite to ~3 s. Clippy now prefers `is_multiple_of`.
- Only one seed is asserted for the solve test; broader seed sweeps would be a good robustness check later.
- Next: day 4, PPO (categorical policy + value heads, GAE, clipped objective). Needs a vector-observation path since Snake is not behind `Env`.
