from state import State
from simpleLogger import SimpleLogger

logger = SimpleLogger()


# Reward for clearing 0..4 lines with one placement. Super-linear, so stacking
# for a tetris is worth more than clearing four singles.
LINE_REWARD   = [0.0, 1.0, 3.0, 6.0, 12.0]
SURVIVAL      = 0.01

# Largest cost a single placement may incur from the shaping term. One piece can
# create up to ~46 holes at once (an I laid across a deep valley - measured on a
# real buffer), which at HOLE_WEIGHT would be about -23. Left unbounded, ~20% of
# ordinary placements were punished harder than dying, so topping out on purpose
# became the best response. DEATH_PENALTY must stay strictly worse than this.
SHAPING_CLIP  = 4.0
DEATH_PENALTY = -5.0

# Weights for the shaping potential. Calibrated against LINE_REWARD: one new hole
# costs about half a line clear, and burying the stack four rows costs about
# three quarters of one.
HEIGHT_WEIGHT = 0.15
HOLE_WEIGHT   = 0.50
BUMP_WEIGHT   = 0.03


def board_potential(state: State) -> float:
    """Phi(s) - board quality, for potential-based shaping.

    Deliberately uses `max_height` and NOT the aggregate height that
    evaluate_placement() below uses. Aggregate height is the sum of the column
    heights, so it necessarily grows by ~4 with every piece that lands. As a
    *temporal* potential that charges roughly -2 per placement no matter how good
    the placement was, i.e. it penalises playing at all. It is only meaningful for
    comparing sibling placements at the same ply, where every candidate adds the
    same four cells.

    No line-clear term: this has to depend on the board alone, since
    `immedeate_lines_cleared` is None on the `state` half of a transition.
    """
    return -(
        HEIGHT_WEIGHT * state.max_height +
        HOLE_WEIGHT   * state.holes +
        BUMP_WEIGHT   * state.bumpiness
    )


def evaluate_placement(state: State) -> float:
    """One-ply scoring function for TetrisExpert - the original Dellacherie-style
    formula, unchanged.

    This is what the old calculate_reward() actually was, and ranking candidate
    placements is the correct use for it. What was wrong was also handing it to
    the learner as a per-step reward.
    """
    return (
        -0.51 * state.height +
        -0.36 * state.holes +
        -0.18 * state.bumpiness +
        0.76 * (state.immedeate_lines_cleared ** 2) * 300
    ) / 200.0


def calculate_reward(prev_state: State, next_state: State, done: bool) -> float:
    """Per-step reward for the RL agent.

    This used to return the absolute board evaluation on every step, so the same
    board was charged for again on every subsequent step and simply surviving cost
    more than clearing lines paid (measured: about -0.15/step against +1.14 once
    per line). The board heuristic now enters as reward shaping - the agent is
    charged for *making the board worse*, not for the board's absolute state.

    Note this is Phi(s') - Phi(s) rather than the gamma*Phi(s') - Phi(s) of Ng,
    Harada & Russell (1999). Their form is provably policy-invariant, but because
    Phi is negative it also pays out (1-gamma)*|Phi| on every step - a bonus that
    grows the worse the board gets, which is exactly backwards. The plain
    difference is 0 for a neutral placement and leaves the survival incentive to
    SURVIVAL alone; the cost is a bias of (1-gamma)*Phi(s'), a mild penalty
    proportional to board badness, which is a sane thing to want here anyway.
    """
    if done:
        return DEATH_PENALTY

    lines = next_state.immedeate_lines_cleared or 0
    reward = SURVIVAL + LINE_REWARD[min(lines, 4)]

    shaping = board_potential(next_state) - board_potential(prev_state)
    reward += max(-SHAPING_CLIP, min(SHAPING_CLIP, shaping))
    return reward


def calculate_reward_tetris_expert(next_state: State):
    return 0.0
