//! Snake environment on a bounded grid with seeded food placement.

use crate::rng::Rng;
use std::collections::VecDeque;

/// Actions: 0 = up, 1 = right, 2 = down, 3 = left (same as `env::ACTIONS`).
const DIRS: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

pub const FOOD_REWARD: f64 = 1.0;
pub const DEATH_REWARD: f64 = -1.0;
pub const STEP_REWARD: f64 = -0.01;
/// Observation channels: head, body (excluding head), food, tail.
pub const CHANNELS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnakeStep {
    pub reward: f64,
    pub done: bool,
    pub ate: bool,
}

#[derive(Clone, Debug)]
pub struct Snake {
    pub width: usize,
    pub height: usize,
    /// Head first.
    body: VecDeque<(usize, usize)>,
    food: Option<(usize, usize)>,
    dir: usize,
    score: u32,
    steps: u32,
    max_steps: u32,
    steps_since_food: u32,
    done: bool,
    rng: Rng,
}

impl Snake {
    pub fn new(width: usize, height: usize, seed: u64) -> Self {
        assert!(width >= 3 && height >= 1, "grid too small");
        let mut s = Snake {
            width,
            height,
            body: VecDeque::new(),
            food: None,
            dir: 1,
            score: 0,
            steps: 0,
            max_steps: 0,
            steps_since_food: 0,
            done: false,
            rng: Rng::new(seed),
        };
        s.reset();
        s
    }

    /// Start a new episode: length-2 snake in the middle heading right.
    /// The RNG continues, so successive episodes differ but runs are seeded.
    pub fn reset(&mut self) -> Vec<f64> {
        let (cx, cy) = (self.width / 2, self.height / 2);
        self.body.clear();
        self.body.push_back((cx, cy));
        self.body.push_back((cx - 1, cy));
        self.dir = 1;
        self.score = 0;
        self.steps = 0;
        self.steps_since_food = 0;
        self.max_steps = 0;
        self.done = false;
        self.place_food();
        self.observation()
    }

    fn place_food(&mut self) {
        let free: Vec<(usize, usize)> = (0..self.height)
            .flat_map(|y| (0..self.width).map(move |x| (x, y)))
            .filter(|c| !self.body.contains(c))
            .collect();
        self.food = if free.is_empty() {
            None
        } else {
            Some(free[self.rng.below(free.len())])
        };
    }

    pub fn head(&self) -> (usize, usize) {
        self.body[0]
    }
    pub fn food(&self) -> Option<(usize, usize)> {
        self.food
    }
    pub fn body(&self) -> impl Iterator<Item = &(usize, usize)> {
        self.body.iter()
    }
    pub fn len(&self) -> usize {
        self.body.len()
    }
    pub fn is_empty(&self) -> bool {
        self.body.is_empty()
    }
    pub fn score(&self) -> u32 {
        self.score
    }
    pub fn is_done(&self) -> bool {
        self.done
    }
    pub fn num_actions(&self) -> usize {
        4
    }
    pub fn obs_size(&self) -> usize {
        CHANNELS * self.width * self.height
    }

    /// Advance one tick. Reversing into the neck is ignored (the snake keeps
    /// its heading). Death on walls, self collision, or starving for
    /// `4 * width * height` ticks without food.
    pub fn step(&mut self, action: usize) -> SnakeStep {
        assert!(action < 4, "bad action");
        assert!(!self.done, "step after done; call reset");
        let reverse = (self.dir + 2) % 4;
        if action != reverse {
            self.dir = action;
        }
        self.steps += 1;
        self.steps_since_food += 1;
        self.max_steps = (4 * self.width * self.height) as u32;

        let (hx, hy) = self.head();
        let (dx, dy) = DIRS[self.dir];
        let (nx, ny) = (hx as i32 + dx, hy as i32 + dy);
        if nx < 0 || ny < 0 || nx >= self.width as i32 || ny >= self.height as i32 {
            return self.die();
        }
        let new_head = (nx as usize, ny as usize);
        let ate = self.food == Some(new_head);
        // The tail cell frees up this tick unless we grow.
        let tail = *self.body.back().unwrap();
        if self.body.contains(&new_head) && (ate || new_head != tail) {
            return self.die();
        }
        self.body.push_front(new_head);
        if ate {
            self.score += 1;
            self.steps_since_food = 0;
            self.place_food();
            if self.food.is_none() {
                self.done = true; // board full: win
            }
            return SnakeStep {
                reward: FOOD_REWARD,
                done: self.done,
                ate: true,
            };
        }
        self.body.pop_back();
        if self.steps_since_food >= self.max_steps {
            self.done = true;
        }
        SnakeStep {
            reward: STEP_REWARD,
            done: self.done,
            ate: false,
        }
    }

    fn die(&mut self) -> SnakeStep {
        self.done = true;
        SnakeStep {
            reward: DEATH_REWARD,
            done: true,
            ate: false,
        }
    }

    /// Channel-major feature planes of size `width*height`:
    /// 0 head, 1 body, 2 food, 3 tail. Index = `c*w*h + y*w + x`.
    pub fn observation(&self) -> Vec<f64> {
        let plane = self.width * self.height;
        let mut o = vec![0.0; CHANNELS * plane];
        let idx = |(x, y): (usize, usize)| y * self.width + x;
        for (i, &c) in self.body.iter().enumerate() {
            if i == 0 {
                o[idx(c)] = 1.0;
            } else {
                o[plane + idx(c)] = 1.0;
            }
        }
        if let Some(f) = self.food {
            o[2 * plane + idx(f)] = 1.0;
        }
        o[3 * plane + idx(*self.body.back().unwrap())] = 1.0;
        o
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn starts_with_two_segments_and_food_off_body() {
        let s = Snake::new(6, 6, 1);
        assert_eq!(s.len(), 2);
        assert_eq!(s.head(), (3, 3));
        let f = s.food().unwrap();
        assert!(!s.body().any(|&b| b == f));
    }

    #[test]
    fn moves_forward_and_keeps_length() {
        let mut s = Snake::new(8, 8, 1);
        s.food = Some((0, 0));
        let r = s.step(1);
        assert_eq!(s.head(), (5, 4));
        assert_eq!(s.len(), 2);
        assert_eq!(r.reward, STEP_REWARD);
        assert!(!r.done);
    }

    #[test]
    fn eating_grows_scores_and_respawns_food() {
        let mut s = Snake::new(8, 8, 1);
        s.food = Some((5, 4));
        let r = s.step(1);
        assert!(r.ate && !r.done);
        assert_eq!(r.reward, FOOD_REWARD);
        assert_eq!((s.len(), s.score()), (3, 1));
        let f = s.food().unwrap();
        assert!(!s.body().any(|&b| b == f));
    }

    #[test]
    fn wall_collision_ends_episode() {
        let mut s = Snake::new(4, 4, 1);
        s.food = Some((0, 0));
        let mut last = s.step(1);
        for _ in 0..5 {
            if last.done {
                break;
            }
            last = s.step(1);
        }
        assert!(last.done);
        assert_eq!(last.reward, DEATH_REWARD);
        assert!(s.is_done());
    }

    #[test]
    fn self_collision_ends_episode() {
        let mut s = Snake::new(8, 8, 1);
        // Length-5 snake, then curl into itself.
        s.body = VecDeque::from(vec![(4, 4), (3, 4), (2, 4), (1, 4), (0, 4)]);
        s.dir = 1;
        s.food = Some((7, 7));
        assert!(!s.step(2).done); // down: (4,5)
        assert!(!s.step(3).done); // left: (3,5)
        let r = s.step(0); // up: (3,4) is body
        assert!(r.done && r.reward == DEATH_REWARD);
    }

    #[test]
    fn moving_into_vacating_tail_is_safe() {
        let mut s = Snake::new(8, 8, 1);
        // 2x2 loop: head (1,1) heading up-left chase tail at (1,2)... build a square.
        s.body = VecDeque::from(vec![(2, 2), (2, 3), (3, 3), (3, 2)]);
        s.dir = 0;
        s.food = Some((7, 7));
        // head (2,2) -> left would be (1,2); instead go right into tail (3,2).
        let r = s.step(1);
        assert!(!r.done, "tail cell is vacated this tick");
        assert_eq!(s.head(), (3, 2));
    }

    #[test]
    fn reversal_is_ignored() {
        let mut s = Snake::new(8, 8, 1);
        s.food = Some((0, 0));
        s.step(3); // left is the neck direction; keeps heading right
        assert_eq!(s.head(), (5, 4));
    }

    #[test]
    fn starvation_ends_episode() {
        let mut s = Snake::new(3, 3, 1);
        s.food = Some((0, 0));
        // Shuttle in a safe loop is hard on 3x3; just force the counter.
        s.steps_since_food = 4 * 9 - 1;
        s.body = VecDeque::from(vec![(1, 1), (0, 1)]);
        s.dir = 1;
        let r = s.step(1);
        assert!(r.done && !r.ate);
    }

    #[test]
    fn food_placement_is_seeded() {
        let foods = |seed| {
            let mut s = Snake::new(10, 10, seed);
            (0..5)
                .map(|_| {
                    let f = s.food().unwrap();
                    s.reset();
                    f
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(foods(4), foods(4));
        assert_ne!(foods(4), foods(5));
    }

    #[test]
    fn observation_has_four_channels() {
        let mut s = Snake::new(5, 4, 3);
        s.food = Some((0, 0));
        let o = s.observation();
        let plane = 20;
        assert_eq!(o.len(), 4 * plane);
        let (hx, hy) = s.head();
        assert_eq!(o[hy * 5 + hx], 1.0);
        assert_eq!(o[plane..2 * plane].iter().sum::<f64>(), 1.0); // body
        assert_eq!(o[2 * plane], 1.0); // food at (0,0)
        assert_eq!(o[3 * plane..].iter().sum::<f64>(), 1.0); // tail
        assert_eq!(o.len(), s.obs_size());
    }

    #[test]
    fn filling_the_board_wins() {
        let mut s = Snake::new(3, 1, 1);
        s.body = VecDeque::from(vec![(1, 0), (0, 0)]);
        s.dir = 1;
        s.food = Some((2, 0));
        let r = s.step(1);
        assert!(r.ate && r.done);
        assert!(s.food().is_none());
    }
}
