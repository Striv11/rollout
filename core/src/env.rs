//! Environments. All environments share the discrete-action `Env` trait.

use crate::rng::Rng;

/// Result of one environment step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Step {
    pub state: usize,
    pub reward: f64,
    pub done: bool,
}

/// A discrete-state, discrete-action environment.
pub trait Env {
    fn num_states(&self) -> usize;
    fn num_actions(&self) -> usize;
    fn reset(&mut self) -> usize;
    fn step(&mut self, action: usize) -> Step;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cell {
    Empty,
    Wall,
    Cliff,
    Goal,
}

/// Actions: 0 = up, 1 = right, 2 = down, 3 = left.
pub const ACTIONS: [(i32, i32); 4] = [(0, -1), (1, 0), (0, 1), (-1, 0)];

/// Grid world with walls, a cliff (big penalty, teleport to start) and a goal.
/// With probability `slip` the chosen action is replaced by a random one.
#[derive(Clone, Debug)]
pub struct GridWorld {
    pub width: usize,
    pub height: usize,
    cells: Vec<Cell>,
    start: usize,
    pos: usize,
    slip: f64,
    steps: usize,
    max_steps: usize,
    rng: Rng,
}

impl GridWorld {
    pub const STEP_REWARD: f64 = -1.0;
    pub const CLIFF_REWARD: f64 = -100.0;

    /// Parse an ASCII map: `.` empty, `#` wall, `C` cliff, `S` start, `G` goal.
    pub fn from_ascii(map: &str, slip: f64, seed: u64) -> Result<Self, String> {
        let rows: Vec<&str> = map
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        let height = rows.len();
        if height == 0 {
            return Err("empty map".into());
        }
        let width = rows[0].chars().count();
        let mut cells = Vec::with_capacity(width * height);
        let (mut start, mut goals) = (None, 0);
        for (y, row) in rows.iter().enumerate() {
            if row.chars().count() != width {
                return Err(format!("row {y} has a different width"));
            }
            for (x, ch) in row.chars().enumerate() {
                cells.push(match ch {
                    '.' => Cell::Empty,
                    '#' => Cell::Wall,
                    'C' => Cell::Cliff,
                    'G' => {
                        goals += 1;
                        Cell::Goal
                    }
                    'S' => {
                        if start.replace(y * width + x).is_some() {
                            return Err("multiple start cells".into());
                        }
                        Cell::Empty
                    }
                    other => return Err(format!("unknown cell {other:?}")),
                });
            }
        }
        let start = start.ok_or("missing start cell")?;
        if goals == 0 {
            return Err("missing goal cell".into());
        }
        if !(0.0..=1.0).contains(&slip) {
            return Err("slip must be in [0, 1]".into());
        }
        Ok(GridWorld {
            width,
            height,
            cells,
            start,
            pos: start,
            slip,
            steps: 0,
            max_steps: width * height * 4,
            rng: Rng::new(seed),
        })
    }

    /// The classic 12x4 cliff-walking task.
    pub fn cliff_walking(slip: f64, seed: u64) -> Self {
        Self::from_ascii(
            "............\n............\n............\nSCCCCCCCCCCG",
            slip,
            seed,
        )
        .expect("builtin map is valid")
    }

    pub fn cell(&self, state: usize) -> Cell {
        self.cells[state]
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    fn is_terminal(&self, state: usize) -> bool {
        self.cells[state] == Cell::Goal
    }

    fn walk(&self, from: usize, action: usize) -> usize {
        let (dx, dy) = ACTIONS[action];
        let x = (from % self.width) as i32 + dx;
        let y = (from / self.width) as i32 + dy;
        if x < 0 || y < 0 || x >= self.width as i32 || y >= self.height as i32 {
            return from;
        }
        let next = y as usize * self.width + x as usize;
        if self.cells[next] == Cell::Wall {
            from
        } else {
            next
        }
    }
}

impl Env for GridWorld {
    fn num_states(&self) -> usize {
        self.width * self.height
    }

    fn num_actions(&self) -> usize {
        ACTIONS.len()
    }

    fn reset(&mut self) -> usize {
        self.pos = self.start;
        self.steps = 0;
        self.pos
    }

    fn step(&mut self, action: usize) -> Step {
        assert!(action < ACTIONS.len(), "invalid action {action}");
        let action = if self.slip > 0.0 && self.rng.next_f64() < self.slip {
            self.rng.below(ACTIONS.len())
        } else {
            action
        };
        self.steps += 1;
        let next = self.walk(self.pos, action);
        let (state, reward) = if self.cells[next] == Cell::Cliff {
            (self.start, Self::CLIFF_REWARD)
        } else {
            (next, Self::STEP_REWARD)
        };
        self.pos = state;
        let done = self.is_terminal(state) || self.steps >= self.max_steps;
        Step {
            state,
            reward,
            done,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cliff_map() {
        let env = GridWorld::cliff_walking(0.0, 1);
        assert_eq!((env.width, env.height), (12, 4));
        assert_eq!(env.num_states(), 48);
        assert_eq!(env.cell(37), Cell::Cliff);
        assert_eq!(env.cell(47), Cell::Goal);
    }

    #[test]
    fn rejects_bad_maps() {
        assert!(GridWorld::from_ascii("", 0.0, 0).is_err());
        assert!(GridWorld::from_ascii("S.\n.", 0.0, 0).is_err());
        assert!(GridWorld::from_ascii("..\n.G", 0.0, 0).is_err()); // no start
        assert!(GridWorld::from_ascii("S.\n..", 0.0, 0).is_err()); // no goal
        assert!(GridWorld::from_ascii("SS\n.G", 0.0, 0).is_err());
        assert!(GridWorld::from_ascii("S?\n.G", 0.0, 0).is_err());
        assert!(GridWorld::from_ascii("SG", 1.5, 0).is_err());
    }

    #[test]
    fn walls_and_edges_block_movement() {
        let mut env = GridWorld::from_ascii("S#G", 0.0, 0).unwrap();
        env.reset();
        assert_eq!(env.step(1).state, 0); // wall
        assert_eq!(env.step(3).state, 0); // left edge
        assert_eq!(env.step(0).state, 0); // top edge
    }

    #[test]
    fn cliff_teleports_to_start_with_penalty() {
        let mut env = GridWorld::cliff_walking(0.0, 1);
        let s = env.reset();
        let out = env.step(1); // step right into the cliff
        assert_eq!(out.reward, GridWorld::CLIFF_REWARD);
        assert_eq!(out.state, s);
        assert!(!out.done);
    }

    #[test]
    fn reaching_goal_terminates() {
        let mut env = GridWorld::from_ascii("SG", 0.0, 0).unwrap();
        env.reset();
        let out = env.step(1);
        assert!(out.done);
        assert_eq!(out.reward, GridWorld::STEP_REWARD);
    }

    #[test]
    fn episodes_are_truncated() {
        let mut env = GridWorld::from_ascii("S#G", 0.0, 0).unwrap();
        env.reset();
        let mut done = false;
        for _ in 0..100 {
            done = env.step(1).done;
            if done {
                break;
            }
        }
        assert!(done);
    }

    #[test]
    fn slip_changes_trajectories_but_is_seeded() {
        let run = |seed| {
            let mut env = GridWorld::cliff_walking(0.5, seed);
            env.reset();
            (0..30).map(|_| env.step(0).state).collect::<Vec<_>>()
        };
        assert_eq!(run(5), run(5));
        assert_ne!(run(5), run(6));
    }
}
