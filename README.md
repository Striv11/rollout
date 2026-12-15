# rollout

> An RL playground: watch agents learn gridworlds and Snake live in your browser, with reward curves and value heatmaps. Algorithms written from scratch in Rust, compiled to WebAssembly.

**Live demo:** https://striv11.github.io/rollout/ *(Pages deploy is set up; the interactive UI is planned for day 5.)*

![CI](https://github.com/Striv11/rollout/actions/workflows/ci.yml/badge.svg)

## Problem
Reinforcement learning is hard to build intuition for. Textbook plots hide what the agent believes at each moment, and most demos are either videos or need a Python/GPU setup. Learners and educators want to *see* a policy form, watch the value function spread backwards from the goal, and compare algorithms on the same task, without installing anything.

## Motivation
Everything is built from scratch with zero dependencies: PRNG, environments, an MLP with backprop and Adam, Q-learning, DQN with replay and target networks, and PPO with GAE. One Rust core runs natively for tests and benchmarks and as WebAssembly in the browser, so nothing leaves your device and no API keys exist. Engineering ideas explored: deterministic seeded training across platforms, a C-ABI boundary for WASM without bindgen tooling, and performance budgets for in-browser learning.

## Architecture
```
 browser UI (web/)  <--- C ABI (ints, f64 buffers) --->  rollout-core (Rust, wasm32)
   canvas grid, curves, heatmap                          rng ─ env (GridWorld, Snake)
   controls, shortcuts                                    ├─ qlearn (tabular)
                                                          ├─ nn (MLP, Adam), snake env
                                                          ├─ dqn (replay, target net)
                                                          └─ ppo              [day 4]
```
Invariants: every run is a pure function of its seed; learners only talk to environments through the `Env` trait; the core has no dependencies and no I/O.

## Setup
Prerequisites: Rust stable with the `wasm32-unknown-unknown` target (`rustup target add wasm32-unknown-unknown`).
```
bash check.sh                                   # fmt, clippy, tests, wasm build
cargo test -p rollout-core                      # tests only
```

## Demo
**Planned.** Today the demo is the test suite: `cargo test -p rollout-core learns_optimal_cliff_walking_path` trains Q-learning on the cliff-walking task and asserts the greedy policy finds the optimal 13-step path. The browser UI (day 5-6) will show this live.

## Design decisions & trade-offs
- **Raw C ABI instead of wasm-bindgen:** no JS toolchain needed to build; costs a little hand-written glue.
- **SplitMix64 RNG:** tiny, fast, identical on every platform; not cryptographic (not needed).
- **Time-limit truncation treated as terminal in Q-learning:** simple and fine for these tasks; noted as a known simplification.

- **DQN with one-hot states and Huber loss:** keeps the gridworld DQN on the same `Env` trait and the hand-written MLP; per-sample backprop accumulated over a minibatch is slow but dependency-free. Tests build with `opt-level=3` to keep the gate fast.

## Roadmap
- [x] Day 1: RNG, GridWorld, tabular Q-learning, CI and Pages workflows
- [x] Day 2: MLP + Adam, Snake environment
- [x] Day 3: DQN
- [ ] Day 4: PPO
- [ ] Day 5: WASM API and first UI
- [ ] Day 6: Polish, Playwright tests
- [ ] Day 7: Benchmarks, screenshots, release

## License
MIT. See [LICENSE](LICENSE).
