//! Deep Q-network for discrete-state environments (one-hot encoded), with a
//! ring-buffer replay memory, a target network and a linear epsilon schedule.

use crate::env::Env;
use crate::nn::{Activation, Mlp};
use crate::rng::Rng;

#[derive(Clone, Debug, PartialEq)]
pub struct Transition {
    pub s: usize,
    pub a: usize,
    pub r: f64,
    pub s2: usize,
    pub done: bool,
}

/// Fixed-capacity ring buffer with uniform sampling.
#[derive(Clone, Debug)]
pub struct ReplayBuffer {
    data: Vec<Transition>,
    capacity: usize,
    next: usize,
}

impl ReplayBuffer {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "capacity must be positive");
        ReplayBuffer {
            data: Vec::with_capacity(capacity),
            capacity,
            next: 0,
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Insert, overwriting the oldest entry once full.
    pub fn push(&mut self, t: Transition) {
        if self.data.len() < self.capacity {
            self.data.push(t);
        } else {
            self.data[self.next] = t;
        }
        self.next = (self.next + 1) % self.capacity;
    }

    /// Uniform sample with replacement.
    pub fn sample(&self, n: usize, rng: &mut Rng) -> Vec<&Transition> {
        assert!(!self.data.is_empty(), "cannot sample an empty buffer");
        (0..n)
            .map(|_| &self.data[rng.below(self.data.len())])
            .collect()
    }
}

#[derive(Clone, Debug)]
pub struct DqnConfig {
    pub hidden: usize,
    pub gamma: f64,
    pub lr: f64,
    pub batch_size: usize,
    pub buffer_capacity: usize,
    /// Start learning once the buffer holds this many transitions.
    pub warmup: usize,
    /// Copy online weights to the target network every this many updates.
    pub target_sync: usize,
    pub eps_start: f64,
    pub eps_end: f64,
    /// Environment steps over which epsilon decays linearly.
    pub eps_decay_steps: usize,
}

impl Default for DqnConfig {
    fn default() -> Self {
        DqnConfig {
            hidden: 32,
            gamma: 0.95,
            lr: 0.005,
            batch_size: 32,
            buffer_capacity: 10_000,
            warmup: 200,
            target_sync: 100,
            eps_start: 1.0,
            eps_end: 0.05,
            eps_decay_steps: 5_000,
        }
    }
}

pub struct Dqn {
    cfg: DqnConfig,
    online: Mlp,
    target: Mlp,
    buffer: ReplayBuffer,
    n_states: usize,
    n_actions: usize,
    steps: usize,
    updates: usize,
    rng: Rng,
}

impl Dqn {
    pub fn new(n_states: usize, n_actions: usize, cfg: DqnConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let sizes = [n_states, cfg.hidden, n_actions];
        let online = Mlp::new(&sizes, Activation::Tanh, &mut rng);
        let mut target = Mlp::new(&sizes, Activation::Tanh, &mut rng);
        target.copy_params_from(&online);
        Dqn {
            buffer: ReplayBuffer::new(cfg.buffer_capacity),
            cfg,
            online,
            target,
            n_states,
            n_actions,
            steps: 0,
            updates: 0,
            rng,
        }
    }

    fn one_hot(&self, s: usize) -> Vec<f64> {
        let mut v = vec![0.0; self.n_states];
        v[s] = 1.0;
        v
    }

    /// Current epsilon from the linear schedule.
    pub fn epsilon(&self) -> f64 {
        let frac = (self.steps as f64 / self.cfg.eps_decay_steps.max(1) as f64).min(1.0);
        self.cfg.eps_start + (self.cfg.eps_end - self.cfg.eps_start) * frac
    }

    pub fn updates(&self) -> usize {
        self.updates
    }

    pub fn buffer_len(&self) -> usize {
        self.buffer.len()
    }

    /// Q-values of the online network for a state.
    pub fn q_values(&mut self, s: usize) -> Vec<f64> {
        let x = self.one_hot(s);
        self.online.forward(&x)
    }

    /// Greedy action; ties go to the lowest index.
    pub fn greedy(&mut self, s: usize) -> usize {
        argmax(&self.q_values(s))
    }

    pub fn value(&mut self, s: usize) -> f64 {
        self.q_values(s)
            .into_iter()
            .fold(f64::NEG_INFINITY, f64::max)
    }

    pub fn act(&mut self, s: usize) -> usize {
        if self.rng.next_f64() < self.epsilon() {
            self.rng.below(self.n_actions)
        } else {
            self.greedy(s)
        }
    }

    /// One minibatch update with a Huber loss against the target network.
    /// Returns the mean Huber loss, or None while the buffer is warming up.
    pub fn learn(&mut self) -> Option<f64> {
        if self.buffer.len() < self.cfg.warmup.max(self.cfg.batch_size) {
            return None;
        }
        let batch: Vec<Transition> = self
            .buffer
            .sample(self.cfg.batch_size, &mut self.rng)
            .into_iter()
            .cloned()
            .collect();
        let mut loss = 0.0;
        for t in &batch {
            let y = if t.done {
                t.r
            } else {
                let x2 = self.one_hot(t.s2);
                let q2 = self.target.forward(&x2);
                t.r + self.cfg.gamma * q2.iter().cloned().fold(f64::NEG_INFINITY, f64::max)
            };
            let x = self.one_hot(t.s);
            let q = self.online.forward(&x);
            let err = q[t.a] - y;
            let (l, g) = if err.abs() <= 1.0 {
                (0.5 * err * err, err)
            } else {
                (err.abs() - 0.5, err.signum())
            };
            loss += l;
            let mut d = vec![0.0; self.n_actions];
            d[t.a] = g;
            self.online.backward(&d);
        }
        self.online.adam_step(self.cfg.lr, 1.0 / batch.len() as f64);
        self.updates += 1;
        if self.updates.is_multiple_of(self.cfg.target_sync) {
            self.target.copy_params_from(&self.online);
        }
        Some(loss / batch.len() as f64)
    }

    /// Run one training episode; returns the undiscounted return.
    /// Time-limit truncation is treated as terminal, as in `QLearner`.
    pub fn run_episode<E: Env>(&mut self, env: &mut E) -> f64 {
        let mut s = env.reset();
        let mut total = 0.0;
        loop {
            let a = self.act(s);
            let step = env.step(a);
            self.buffer.push(Transition {
                s,
                a,
                r: step.reward,
                s2: step.state,
                done: step.done,
            });
            self.steps += 1;
            self.learn();
            total += step.reward;
            s = step.state;
            if step.done {
                return total;
            }
        }
    }

    /// Greedy rollout without learning.
    pub fn evaluate<E: Env>(&mut self, env: &mut E) -> f64 {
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

fn argmax(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::GridWorld;

    fn tr(i: usize) -> Transition {
        Transition {
            s: i,
            a: 0,
            r: 0.0,
            s2: i,
            done: false,
        }
    }

    #[test]
    fn buffer_overwrites_oldest() {
        let mut b = ReplayBuffer::new(3);
        for i in 0..5 {
            b.push(tr(i));
        }
        assert_eq!(b.len(), 3);
        let mut seen: Vec<usize> = b.data.iter().map(|t| t.s).collect();
        seen.sort();
        assert_eq!(seen, vec![2, 3, 4]);
    }

    #[test]
    fn sampling_is_seeded_and_in_range() {
        let mut b = ReplayBuffer::new(10);
        for i in 0..10 {
            b.push(tr(i));
        }
        let a: Vec<usize> = b.sample(20, &mut Rng::new(3)).iter().map(|t| t.s).collect();
        let c: Vec<usize> = b.sample(20, &mut Rng::new(3)).iter().map(|t| t.s).collect();
        assert_eq!(a, c);
        assert!(a.iter().all(|&s| s < 10));
    }

    #[test]
    fn epsilon_decays_linearly_then_holds() {
        let cfg = DqnConfig {
            eps_start: 1.0,
            eps_end: 0.1,
            eps_decay_steps: 100,
            ..DqnConfig::default()
        };
        let mut d = Dqn::new(4, 2, cfg, 0);
        assert_eq!(d.epsilon(), 1.0);
        d.steps = 50;
        assert!((d.epsilon() - 0.55).abs() < 1e-12);
        d.steps = 1000;
        assert!((d.epsilon() - 0.1).abs() < 1e-12);
    }

    #[test]
    fn target_network_syncs_on_schedule() {
        let cfg = DqnConfig {
            warmup: 8,
            batch_size: 8,
            target_sync: 3,
            ..DqnConfig::default()
        };
        let mut d = Dqn::new(3, 2, cfg, 1);
        for i in 0..20 {
            d.buffer.push(Transition {
                s: i % 3,
                a: i % 2,
                r: 1.0,
                s2: (i + 1) % 3,
                done: false,
            });
        }
        let x = d.one_hot(0);
        d.learn();
        d.learn();
        // After 2 updates the online net moved but the target did not.
        assert_ne!(d.online.forward(&x), d.target.forward(&x));
        d.learn();
        assert_eq!(d.online.forward(&x), d.target.forward(&x));
    }

    #[test]
    fn no_learning_during_warmup() {
        let mut d = Dqn::new(3, 2, DqnConfig::default(), 0);
        d.buffer.push(tr(0));
        assert!(d.learn().is_none());
        assert_eq!(d.updates(), 0);
    }

    #[test]
    fn regresses_terminal_reward() {
        // Single transition type: reward 5 and done, so Q(0,0) must approach 5.
        let cfg = DqnConfig {
            warmup: 8,
            batch_size: 8,
            ..DqnConfig::default()
        };
        let mut d = Dqn::new(2, 2, cfg, 4);
        for _ in 0..16 {
            d.buffer.push(Transition {
                s: 0,
                a: 0,
                r: 5.0,
                s2: 1,
                done: true,
            });
        }
        for _ in 0..800 {
            d.learn();
        }
        assert!((d.q_values(0)[0] - 5.0).abs() < 0.2);
    }

    const MAP: &str = "S.....\n.##...\n...#..\n.#...#\n...#..\n.....G";

    fn train(seed: u64, episodes: usize) -> (Dqn, GridWorld) {
        let mut env = GridWorld::from_ascii(MAP, 0.0, seed).unwrap();
        let mut d = Dqn::new(
            env.num_states(),
            env.num_actions(),
            DqnConfig::default(),
            seed,
        );
        for _ in 0..episodes {
            d.run_episode(&mut env);
        }
        (d, env)
    }

    #[test]
    fn solves_6x6_gridworld_within_budget() {
        let (mut d, mut env) = train(7, 600);
        // Shortest path from (0,0) to (5,5) is 10 steps, so the optimal return is -10.
        let ret = d.evaluate(&mut env);
        assert!(ret >= -12.0, "greedy return {ret} is worse than -12");
    }

    #[test]
    fn training_is_deterministic_per_seed() {
        let (mut a, mut env_a) = train(3, 60);
        let (mut b, mut env_b) = train(3, 60);
        for s in 0..36 {
            assert_eq!(a.q_values(s), b.q_values(s));
        }
        assert_eq!(a.evaluate(&mut env_a), b.evaluate(&mut env_b));
    }
}
