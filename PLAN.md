# Plan

Seven-day arc. Every milestone has acceptance criteria that can be checked by a test or a command.

| Day | Milestone | Acceptance criteria | Status |
|-----|-----------|---------------------|--------|
| 1 | Scaffold, RNG, GridWorld, tabular Q-learning | `bash check.sh` passes; seeded RNG matches the SplitMix64 reference vector; cliff-walking map parses and rejects malformed maps; Q-learning converges to the optimal 13-step path (return -13) and training is reproducible per seed; wasm32 build succeeds; CI and Pages workflows in place | [x] |
| 2 | Neural-net toolkit and Snake env | Dense MLP with forward/backward and Adam; finite-difference gradient check agrees within 1e-5 relative error; MLP learns XOR to <0.01 loss; Snake env (grid, food, growth, collision, seeded food placement) has tests for each rule and a 4-channel feature observation | [x] |
| 3 | DQN | Replay buffer (ring, uniform sampling), target network sync, epsilon schedule; DQN solves a 6x6 gridworld (greedy return within 2 of optimal) in under 2,000 episodes at a fixed seed; deterministic per seed | [ ] |
| 4 | PPO | Categorical policy and value heads, GAE(lambda), clipped objective, minibatch epochs; GAE verified against a hand-computed example; PPO solves the gridworld and beats a random policy on Snake (mean score >= 3 after the training budget) | [ ] |
| 5 | WASM API and first UI | C-ABI exports (create, train N episodes, stats, value grid, policy grid, snapshot of env) with tests through a native shim; the page loads the .wasm, renders the grid, reward curve and value heatmap, and Q-learning visibly learns cliff walking within 10 s | [ ] |
| 6 | Product polish and e2e | Algorithm/env pickers for all learners, run/pause/step/reset, speed slider, light/dark design system, keyboard shortcuts, empty/loading/error states, landing section, phone layout; Playwright tests for load, train, reset and shortcuts | [ ] |
| 7 | Performance, docs, release | Benchmark with budgets (Q-learning >= 200k steps/s native; DQN update under 1 ms for the default net; WASM first paint < 1.5 s); screenshots in README; live link verified; v0.1.0 tagged | [ ] |

## Stretch
- Custom grid editor (paint walls, cliffs, goal) with shareable URLs.
- Value-function heatmap for DQN/PPO by evaluating the network on every cell.
- Save and load trained agents as JSON.
