//! Minimal dense MLP with manual backprop and the Adam optimizer.

use crate::rng::Rng;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    Tanh,
    Relu,
    Linear,
}

impl Activation {
    fn apply(self, x: f64) -> f64 {
        match self {
            Activation::Tanh => x.tanh(),
            Activation::Relu => x.max(0.0),
            Activation::Linear => x,
        }
    }
    /// Derivative expressed in terms of the activation output `y`.
    fn grad_from_output(self, y: f64) -> f64 {
        match self {
            Activation::Tanh => 1.0 - y * y,
            Activation::Relu => {
                if y > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Activation::Linear => 1.0,
        }
    }
}

#[derive(Clone, Debug)]
struct Layer {
    n_in: usize,
    n_out: usize,
    act: Activation,
    /// Row-major `n_out x n_in`.
    w: Vec<f64>,
    b: Vec<f64>,
    gw: Vec<f64>,
    gb: Vec<f64>,
    // Adam moments.
    mw: Vec<f64>,
    vw: Vec<f64>,
    mb: Vec<f64>,
    vb: Vec<f64>,
}

/// Multi-layer perceptron. `forward` caches activations so `backward` can be
/// called right after it; gradients accumulate until `zero_grad`.
#[derive(Clone, Debug)]
pub struct Mlp {
    layers: Vec<Layer>,
    /// Per-layer outputs from the last forward pass (index 0 is the input).
    acts: Vec<Vec<f64>>,
    t: u64,
}

impl Mlp {
    /// `sizes` = [inputs, hidden..., outputs]. Hidden layers use `hidden`,
    /// the final layer is linear. Xavier-uniform initialisation.
    pub fn new(sizes: &[usize], hidden: Activation, rng: &mut Rng) -> Self {
        assert!(sizes.len() >= 2, "need at least input and output sizes");
        let n = sizes.len() - 1;
        let layers = (0..n)
            .map(|i| {
                let (n_in, n_out) = (sizes[i], sizes[i + 1]);
                let limit = (6.0 / (n_in + n_out) as f64).sqrt();
                let w = (0..n_in * n_out)
                    .map(|_| (rng.next_f64() * 2.0 - 1.0) * limit)
                    .collect();
                Layer {
                    n_in,
                    n_out,
                    act: if i + 1 == n {
                        Activation::Linear
                    } else {
                        hidden
                    },
                    w,
                    b: vec![0.0; n_out],
                    gw: vec![0.0; n_in * n_out],
                    gb: vec![0.0; n_out],
                    mw: vec![0.0; n_in * n_out],
                    vw: vec![0.0; n_in * n_out],
                    mb: vec![0.0; n_out],
                    vb: vec![0.0; n_out],
                }
            })
            .collect();
        Mlp {
            layers,
            acts: Vec::new(),
            t: 0,
        }
    }

    pub fn num_inputs(&self) -> usize {
        self.layers[0].n_in
    }

    pub fn num_outputs(&self) -> usize {
        self.layers.last().unwrap().n_out
    }

    pub fn num_params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    pub fn forward(&mut self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.num_inputs(), "input size mismatch");
        self.acts.clear();
        self.acts.push(x.to_vec());
        for l in &self.layers {
            let prev = self.acts.last().unwrap();
            let mut out = Vec::with_capacity(l.n_out);
            for o in 0..l.n_out {
                let row = &l.w[o * l.n_in..(o + 1) * l.n_in];
                let s: f64 = row.iter().zip(prev).map(|(w, x)| w * x).sum::<f64>() + l.b[o];
                out.push(l.act.apply(s));
            }
            self.acts.push(out);
        }
        self.acts.last().unwrap().clone()
    }

    /// Backpropagate `d_out` (gradient of the loss w.r.t. the network output)
    /// for the most recent `forward`, accumulating parameter gradients.
    pub fn backward(&mut self, d_out: &[f64]) {
        assert_eq!(self.acts.len(), self.layers.len() + 1, "call forward first");
        assert_eq!(d_out.len(), self.num_outputs());
        let mut delta = d_out.to_vec();
        for i in (0..self.layers.len()).rev() {
            let l = &mut self.layers[i];
            let y = &self.acts[i + 1];
            let x = &self.acts[i];
            for o in 0..l.n_out {
                delta[o] *= l.act.grad_from_output(y[o]);
            }
            let mut d_in = vec![0.0; l.n_in];
            for o in 0..l.n_out {
                l.gb[o] += delta[o];
                for j in 0..l.n_in {
                    l.gw[o * l.n_in + j] += delta[o] * x[j];
                    d_in[j] += delta[o] * l.w[o * l.n_in + j];
                }
            }
            delta = d_in;
        }
    }

    pub fn zero_grad(&mut self) {
        for l in &mut self.layers {
            l.gw.iter_mut().for_each(|g| *g = 0.0);
            l.gb.iter_mut().for_each(|g| *g = 0.0);
        }
    }

    /// One Adam step using the accumulated gradients scaled by `scale`
    /// (e.g. 1/batch_size), then clears the gradients.
    pub fn adam_step(&mut self, lr: f64, scale: f64) {
        const B1: f64 = 0.9;
        const B2: f64 = 0.999;
        const EPS: f64 = 1e-8;
        self.t += 1;
        let c1 = 1.0 - B1.powi(self.t as i32);
        let c2 = 1.0 - B2.powi(self.t as i32);
        for l in &mut self.layers {
            for (p, g, m, v) in [
                (&mut l.w, &l.gw, &mut l.mw, &mut l.vw),
                (&mut l.b, &l.gb, &mut l.mb, &mut l.vb),
            ] {
                for k in 0..p.len() {
                    let gk = g[k] * scale;
                    m[k] = B1 * m[k] + (1.0 - B1) * gk;
                    v[k] = B2 * v[k] + (1.0 - B2) * gk * gk;
                    p[k] -= lr * (m[k] / c1) / ((v[k] / c2).sqrt() + EPS);
                }
            }
        }
        self.zero_grad();
    }

    /// Copy parameters (not optimizer state) from another network of the same
    /// shape; used for DQN target networks.
    pub fn copy_params_from(&mut self, other: &Mlp) {
        assert_eq!(self.layers.len(), other.layers.len());
        for (a, b) in self.layers.iter_mut().zip(&other.layers) {
            assert_eq!(a.w.len(), b.w.len());
            a.w.copy_from_slice(&b.w);
            a.b.copy_from_slice(&b.b);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    impl Mlp {
        fn param_mut(&mut self, idx: usize) -> &mut f64 {
            let mut idx = idx;
            for l in &mut self.layers {
                if idx < l.w.len() {
                    return &mut l.w[idx];
                }
                idx -= l.w.len();
                if idx < l.b.len() {
                    return &mut l.b[idx];
                }
                idx -= l.b.len();
            }
            panic!("parameter index out of range");
        }

        fn grads_flat(&self) -> Vec<f64> {
            self.layers
                .iter()
                .flat_map(|l| l.gw.iter().chain(l.gb.iter()).copied())
                .collect()
        }
    }

    fn loss(net: &mut Mlp, x: &[f64], target: &[f64]) -> f64 {
        let y = net.forward(x);
        y.iter()
            .zip(target)
            .map(|(a, b)| 0.5 * (a - b).powi(2))
            .sum()
    }

    #[test]
    fn gradient_check_matches_finite_differences() {
        let mut rng = Rng::new(11);
        let mut net = Mlp::new(&[3, 5, 4, 2], Activation::Tanh, &mut rng);
        let x = [0.3, -0.7, 0.9];
        let target = [0.5, -0.2];

        net.zero_grad();
        let y = net.forward(&x);
        let d: Vec<f64> = y.iter().zip(&target).map(|(a, b)| a - b).collect();
        net.backward(&d);
        let analytic = net.grads_flat();
        assert_eq!(analytic.len(), net.num_params());

        let h = 1e-6;
        let mut worst: f64 = 0.0;
        for (i, &a) in analytic.iter().enumerate() {
            *net.param_mut(i) += h;
            let lp = loss(&mut net, &x, &target);
            *net.param_mut(i) -= 2.0 * h;
            let lm = loss(&mut net, &x, &target);
            *net.param_mut(i) += h;
            let numeric = (lp - lm) / (2.0 * h);
            let denom = a.abs().max(numeric.abs()).max(1e-8);
            worst = worst.max((a - numeric).abs() / denom);
        }
        assert!(worst < 1e-5, "worst relative error {worst}");
    }

    #[test]
    fn gradients_accumulate_over_a_batch() {
        let mut rng = Rng::new(5);
        let mut net = Mlp::new(&[2, 3, 1], Activation::Relu, &mut rng);
        net.zero_grad();
        net.forward(&[1.0, 2.0]);
        net.backward(&[1.0]);
        let once = net.grads_flat();
        net.forward(&[1.0, 2.0]);
        net.backward(&[1.0]);
        let twice = net.grads_flat();
        for (a, b) in once.iter().zip(&twice) {
            assert!((2.0 * a - b).abs() < 1e-12);
        }
    }

    #[test]
    fn learns_xor() {
        let mut rng = Rng::new(1);
        let mut net = Mlp::new(&[2, 8, 1], Activation::Tanh, &mut rng);
        let data = [
            ([0.0, 0.0], 0.0),
            ([0.0, 1.0], 1.0),
            ([1.0, 0.0], 1.0),
            ([1.0, 1.0], 0.0),
        ];
        for _ in 0..2000 {
            for (x, t) in &data {
                let y = net.forward(x);
                net.backward(&[y[0] - t]);
            }
            net.adam_step(0.02, 1.0 / 4.0);
        }
        let mean: f64 = data
            .iter()
            .map(|(x, t)| loss(&mut net, x, &[*t]))
            .sum::<f64>()
            / 4.0;
        assert!(mean < 0.01, "xor loss {mean}");
    }

    #[test]
    fn adam_step_clears_gradients_and_is_deterministic() {
        let build = || {
            let mut rng = Rng::new(9);
            let mut net = Mlp::new(&[2, 4, 1], Activation::Tanh, &mut rng);
            net.forward(&[0.5, -0.5]);
            net.backward(&[1.0]);
            net.adam_step(0.01, 1.0);
            net
        };
        let (a, b) = (build(), build());
        assert!(a.grads_flat().iter().all(|g| *g == 0.0));
        assert_eq!(a.layers[0].w, b.layers[0].w);
    }

    #[test]
    fn copy_params_makes_outputs_equal() {
        let mut rng = Rng::new(2);
        let mut a = Mlp::new(&[2, 4, 2], Activation::Relu, &mut rng);
        let mut b = Mlp::new(&[2, 4, 2], Activation::Relu, &mut rng);
        assert_ne!(a.forward(&[1.0, 1.0]), b.forward(&[1.0, 1.0]));
        b.copy_params_from(&a);
        assert_eq!(a.forward(&[1.0, 1.0]), b.forward(&[1.0, 1.0]));
    }
}
