# Work log

Newest entries at the bottom. Each entry records what actually changed, what was learned, and what comes next.

## 2026-12-14 (day 1)
- Chose an RL playground (Rust core compiled to WASM) from the Cognition & AI backlog section; it differs in domain and language from the recent projects.
- Built a dependency-free core: SplitMix64 RNG (checked against the reference vector), `Env` trait, `GridWorld` (walls, cliff, goal, optional slip, truncation) and tabular Q-learning with greedy evaluation.
- Q-learning finds the optimal 13-step cliff-walking path in 3,000 episodes; training is bit-reproducible per seed.
- `check.sh` runs fmt, clippy (-D warnings), tests and the wasm32 release build. CI and a Pages workflow (placeholder landing page) are in place.
- Next: day 2, an MLP with backprop and Adam verified by a finite-difference gradient check, plus the Snake environment.
