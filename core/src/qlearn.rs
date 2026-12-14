//! Tabular Q-learning with epsilon-greedy exploration.

use crate::env::Env;
use crate::rng::Rng;

pub struct QLearner {
    q: Vec<f64>,
    n_actions: usize,
    pub alpha: f64,
    pub gamma: f64,
    pub epsilon: f64,
    rng: Rng,
}

impl QLearner {
    pub fn new(n_states: usize, n_actions: usize, seed: u64) -> Self {
        QLearner {
            q: vec![0.0; n_states * n_actions],
            n_actions,
            alpha: 0.5,
            gamma: 0.99,
            epsilon: 0.1,
            rng: Rng::new(seed),
        }
    }

    pub fn q(&self, state: usize, action: usize) -> f64 {
        self.q[state * self.n_actions + action]
    }

    fn row(&self, state: usize) -> &[f64] {
        &self.q[state * self.n_actions..(state + 1) * self.n_actions]
    }

    /// State value under the greedy policy: max_a Q(s, a).
    pub fn value(&self, state: usize) -> f64 {
        self.row(state)
            .iter()
            .cloned()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Greedy action; ties are broken by the lowest index so results are stable.
    pub fn greedy(&self, state: usize) -> usize {
        let row = self.row(state);
        let mut best = 0;
        for (a, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = a;
            }
        }
        best
    }

    pub fn act(&mut self, state: usize) -> usize {
        if self.rng.next_f64() < self.epsilon {
            self.rng.below(self.n_actions)
        } else {
            self.greedy(state)
        }
    }

    /// One TD update. `done` transitions do not bootstrap.
    pub fn update(&mut self, s: usize, a: usize, r: f64, s2: usize, done: bool) {
        let target = if done {
            r
        } else {
            r + self.gamma * self.value(s2)
        };
        let i = s * self.n_actions + a;
        self.q[i] += self.alpha * (target - self.q[i]);
    }

    /// Run one episode; returns the undiscounted return.
    pub fn run_episode<E: Env>(&mut self, env: &mut E) -> f64 {
        let mut s = env.reset();
        let mut total = 0.0;
        loop {
            let a = self.act(s);
            let step = env.step(a);
            // Time-limit truncation is treated as terminal; fine for these tasks.
            self.update(s, a, step.reward, step.state, step.done);
            total += step.reward;
            s = step.state;
            if step.done {
                return total;
            }
        }
    }

    /// Greedy rollout without learning; returns the undiscounted return.
    pub fn evaluate<E: Env>(&self, env: &mut E) -> f64 {
        let mut s = env.reset();
        let mut total = 0.0;
        loop {
            let step = env.step(self.greedy(s));
            total += step.reward;
            s = step.state;
            if step.done {
                return total;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::GridWorld;

    #[test]
    fn update_moves_toward_target() {
        let mut q = QLearner::new(2, 2, 0);
        q.alpha = 0.5;
        q.update(0, 1, 10.0, 1, true);
        assert_eq!(q.q(0, 1), 5.0);
        q.update(0, 1, 10.0, 1, true);
        assert_eq!(q.q(0, 1), 7.5);
    }

    #[test]
    fn non_terminal_update_bootstraps() {
        let mut q = QLearner::new(2, 2, 0);
        q.alpha = 1.0;
        q.gamma = 0.5;
        q.update(1, 0, 4.0, 1, true); // Q(1,0) = 4
        q.update(0, 0, 1.0, 1, false); // 1 + 0.5 * 4
        assert_eq!(q.q(0, 0), 3.0);
    }

    #[test]
    fn greedy_breaks_ties_low() {
        let q = QLearner::new(1, 4, 0);
        assert_eq!(q.greedy(0), 0);
    }

    #[test]
    fn learns_optimal_cliff_walking_path() {
        let mut env = GridWorld::cliff_walking(0.0, 1);
        let mut q = QLearner::new(env.num_states(), env.num_actions(), 11);
        q.alpha = 0.5;
        q.epsilon = 0.2;
        for _ in 0..3_000 {
            q.run_episode(&mut env);
        }
        // Optimal path: up, 11x right, down = 13 steps => return -13.
        assert_eq!(q.evaluate(&mut env), -13.0);
    }

    #[test]
    fn training_is_reproducible() {
        let train = |seed| {
            let mut env = GridWorld::cliff_walking(0.1, seed);
            let mut q = QLearner::new(env.num_states(), env.num_actions(), seed);
            (0..200)
                .map(|_| q.run_episode(&mut env))
                .collect::<Vec<_>>()
        };
        assert_eq!(train(9), train(9));
    }
}
