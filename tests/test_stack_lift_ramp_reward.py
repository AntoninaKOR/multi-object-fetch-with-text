"""Tests for lift_ramp_stack_reward, the Stack tasks' LiftRamp reward as a function of the stack's state (no
simulation): Shaped's stages, but grasping on the table pays little and the first 3 cm of lift pay most."""
import itertools

import numpy as np
import pytest

from multi_object_fetch.env import (LIFT_RAMP_CARRY, LIFT_RAMP_GRASPED, LIFT_RAMP_HEIGHT, LIFT_RAMP_LIFT,
                                    LIFT_RAMP_REACH, LIFT_RAMP_SEAT, SHAPED_OVER_LIFT, SHAPED_OVER_TOLERANCE,
                                    SHAPED_PLACED, SHAPED_RELEASED, lift_ramp_stack_reward)
from test_stack_shaped_reward import CARRY_RANGE, GRIP, HEIGHT, LIFT, RADIUS, XY, XY_BESIDE

CLEARED = LIFT_RAMP_GRASPED + LIFT_RAMP_LIFT  # Grasped and lifted at least LIFT_RAMP_HEIGHT.


def reward(placed=False, released_on_base=False, grasped=True, grip_dist=0.0, lift=0.0, lift_height=0.0, xy_dist=0.3,
           height=0.1):
    return lift_ramp_stack_reward(placed=placed, released_on_base=released_on_base, grasped=grasped,
                                  grip_dist=grip_dist, lift=lift, lift_height=lift_height, xy_dist=xy_dist,
                                  height=height, carry_range=CARRY_RANGE, centre_radius=RADIUS)


LIFT_HEIGHT = [-0.05, 0.0, 0.005, 0.015, 0.03, 0.05, 0.2]  # m


def grasped_rewards():
    return [reward(lift=lift, lift_height=lh, xy_dist=xy, height=h)
            for lift, lh, xy, h in itertools.product(LIFT, LIFT_HEIGHT, XY, HEIGHT)]


def reach_rewards():
    beside = [reward(grasped=False, grip_dist=g, lift=lift, lift_height=0.1, xy_dist=xy, height=h)
              for g, lift, xy, h in itertools.product(GRIP, LIFT, XY_BESIDE, HEIGHT)]
    low = [reward(grasped=False, grip_dist=g, lift=lift, lift_height=0.1, xy_dist=xy, height=h)  # Below the stacked
           for g, lift, xy, h in itertools.product(GRIP, LIFT, XY, [-0.05, -0.02])]  # position ...
    knocked = [reward(grasped=False, grip_dist=g, lift=lift, lift_height=0.05, xy_dist=xy, height=h)  # ... or on a
               for g, lift, xy, h in itertools.product(GRIP, [0.0, 0.5, 0.79], XY, HEIGHT)]  # knocked-over base.
    return beside + low + knocked


def test_stage_values():
    assert LIFT_RAMP_REACH == 0.1 and LIFT_RAMP_GRASPED == 0.15 and LIFT_RAMP_LIFT == 0.25
    assert LIFT_RAMP_HEIGHT == 0.03
    assert LIFT_RAMP_GRASPED + LIFT_RAMP_LIFT + LIFT_RAMP_CARRY + LIFT_RAMP_SEAT == pytest.approx(0.6)
    assert LIFT_RAMP_REACH < LIFT_RAMP_GRASPED


def test_corner_values():
    assert reward(placed=True, grasped=False) == 1.0
    assert reward(released_on_base=True, grasped=False) == 0.9
    assert reward(grasped=False, grip_dist=0.0) == pytest.approx(0.1)
    assert reward(grasped=False, grip_dist=0.1) == pytest.approx(0.1 * (1 - np.tanh(0.5)))
    assert reward(grasped=False, grip_dist=10.0) == pytest.approx(0.0, abs=1e-9)
    assert reward(lift=0.0, lift_height=0.0, xy_dist=0.0, height=-0.09) == pytest.approx(0.15)  # On the table.
    assert reward(lift_height=0.015) == pytest.approx(0.275)  # Half of the ramp.
    assert reward(lift_height=0.03) == pytest.approx(0.4)  # The whole ramp ...
    assert reward(lift_height=0.06) == pytest.approx(0.4)  # ... and no more from it.
    assert reward(lift=1.0, lift_height=0.09, xy_dist=0.0, height=0.0) == pytest.approx(0.6)  # On the base's centre.
    assert reward(lift=1.0, lift_height=0.09, xy_dist=CARRY_RANGE, height=0.0) == pytest.approx(0.4)  # Far away.
    assert reward(lift=1.0, lift_height=0.09, xy_dist=0.0, height=0.1) == pytest.approx(
        0.5 + 0.1 * (1 - np.tanh(1.0)))
    assert reward(lift=0.5, lift_height=0.045, xy_dist=CARRY_RANGE / 2, height=0.1) == pytest.approx(
        0.4 + 0.1 * 0.25 * 0.5)
    assert reward(lift=1.0, lift_height=0.09, xy_dist=RADIUS / 2, height=0.0) == pytest.approx(
        0.4 + 0.1 * (1 - RADIUS / 2 / CARRY_RANGE) + 0.05)


def test_returns_a_float():
    for value in (reward(placed=True), reward(released_on_base=True), reward(grasped=False),
                  reward(lift=0.5, lift_height=0.02)):
        assert type(value) is float


def test_the_ramp_rises_over_the_first_3_cm_then_stays():
    heights = np.linspace(0.0, 0.06, 61)
    rewards = [reward(lift_height=h) for h in heights]  # lift 0 and far from the base: the ramp alone.
    rising, top = heights <= LIFT_RAMP_HEIGHT + 1e-12, heights >= LIFT_RAMP_HEIGHT - 1e-12
    assert all(np.diff(np.array(rewards)[rising]) > 0)
    assert np.array(rewards)[top] == pytest.approx(CLEARED)
    assert rewards == pytest.approx(LIFT_RAMP_GRASPED + LIFT_RAMP_LIFT * np.minimum(heights / LIFT_RAMP_HEIGHT, 1.0))


def test_clearing_the_table_pays_far_more_than_grasping_on_it():
    on_table = reward(lift_height=0.0)
    assert reward(lift_height=0.03) / on_table == pytest.approx(0.4 / 0.15)
    assert reward(lift_height=0.02) >= 2 * on_table
    assert reward(lift_height=0.01) - on_table > 0.08  # A 1 cm lift already pays much (Shaped: about 0.01).


def test_the_ramp_counts_metres_not_the_tower_height():
    """The ramp reads lift_height (m), not the lift fraction (which only scales carry and seat credit): far from
    the base, the same 2 cm pay the same for any tower height."""
    for lift in [0.1, 0.3]:
        assert reward(lift=lift, lift_height=0.02, xy_dist=CARRY_RANGE) == pytest.approx(reward(lift_height=0.02))


def test_negative_lift_height_is_clipped():
    assert reward(lift_height=-0.05) == reward(lift_height=0.0) == pytest.approx(LIFT_RAMP_GRASPED)


def test_stage_order():
    reach, grasped = reach_rewards(), grasped_rewards()
    assert max(reach) <= LIFT_RAMP_REACH < LIFT_RAMP_GRASPED <= min(grasped)
    assert max(grasped) <= 0.6 + 1e-12 < SHAPED_RELEASED < SHAPED_PLACED


def test_precedence():
    """placed over released_on_base over grasped over reaching, whatever the other inputs say."""
    for grasped, released in itertools.product([False, True], repeat=2):
        assert reward(placed=True, released_on_base=released, grasped=grasped, lift=1.0, xy_dist=0.0) == 1.0
    # Still held against the base: no release credit.
    assert reward(released_on_base=True, grasped=True, lift=1.0, lift_height=0.09, xy_dist=0.0,
                  height=0.0) == pytest.approx(0.6)
    # Not grasped and not over the base: lift and position of the block do not matter, only the gripper's distance.
    assert len({reward(grasped=False, grip_dist=0.05, lift=lift, lift_height=lh, xy_dist=xy, height=h)
                for lift, lh, xy, h in itertools.product(LIFT, LIFT_HEIGHT, XY_BESIDE, HEIGHT)}) == 1


@pytest.mark.parametrize('name, values', [('lift', LIFT), ('lift_height', LIFT_HEIGHT), ('xy_dist', XY[::-1]),
                                          ('height', HEIGHT[::-1])])
def test_monotone_while_grasped(name, values):
    """More lift, less horizontal distance to the base or less height above the stacked position never lowers it."""
    others = {'lift': LIFT, 'lift_height': LIFT_HEIGHT, 'xy_dist': XY, 'height': HEIGHT}
    del others[name]
    names = list(others)
    for point in itertools.product(*others.values()):
        rewards = [reward(**{name: v}, **dict(zip(names, point))) for v in values]
        assert all(later >= earlier - 1e-12 for earlier, later in zip(rewards, rewards[1:])), (point, rewards)


def test_monotone_while_reaching():
    rewards = [reward(grasped=False, grip_dist=g) for g in GRIP[::-1]]
    assert all(later > earlier for earlier, later in zip(rewards, rewards[1:]))


@pytest.mark.parametrize('point, name', [(dict(lift=1.0, lift_height=0.09, xy_dist=RADIUS, height=0.0), 'xy_dist'),
                                         (dict(lift_height=LIFT_RAMP_HEIGHT), 'lift_height'),  # The ramp's top.
                                         (dict(lift_height=0.0), 'lift_height'),  # Its foot.
                                         (dict(lift=0.0, xy_dist=0.0, height=0.0), 'lift'),
                                         (dict(lift=1.0, lift_height=0.09, xy_dist=0.0, height=0.0), 'lift'),
                                         (dict(lift=1.0, lift_height=0.09, xy_dist=CARRY_RANGE, height=0.0),
                                          'xy_dist'),
                                         (dict(lift=1.0, lift_height=0.09, xy_dist=0.0, height=0.0), 'height')])
def test_no_jumps(point, name):
    eps = 1e-5
    values = [reward(**{**point, name: point[name] + d}) for d in (-eps, 0.0, eps)]
    steepest = (LIFT_RAMP_LIFT / LIFT_RAMP_HEIGHT + 2 * LIFT_RAMP_CARRY + LIFT_RAMP_CARRY / CARRY_RANGE
                + 2 * LIFT_RAMP_SEAT + LIFT_RAMP_SEAT / RADIUS + 10 * LIFT_RAMP_SEAT)  # Per m (or unit of lift).
    assert max(values) - min(values) <= 2 * eps * steepest


@pytest.mark.parametrize('xy, height', [(0.0, 0.0), (0.02, 0.0), (0.0, 0.02), (0.035, 0.005), (0.0, -0.005)])
def test_released_over_the_base_pays_as_held(xy, height):
    """Letting go over the top face (the block falls or settles onto it) never pays less than holding it there."""
    for lift in [SHAPED_OVER_LIFT, 0.9, 1.0]:
        held = reward(lift=lift, lift_height=0.09 * lift, xy_dist=xy, height=height)
        assert reward(grasped=False, grip_dist=0.08, lift=lift, lift_height=0.09 * lift, xy_dist=xy,
                      height=height) == held > CLEARED


@pytest.mark.parametrize('lift, xy, height', [(1.0, RADIUS, 0.0),  # beside the top face
                                              (1.0, 0.0, -SHAPED_OVER_TOLERANCE),  # below the stacked position
                                              (SHAPED_OVER_LIFT - 0.01, 0.0, 0.0)])  # on a knocked-over base
def test_released_elsewhere_pays_as_reaching(lift, xy, height):
    assert reward(grasped=False, grip_dist=0.08, lift=lift, lift_height=0.09 * lift, xy_dist=xy,
                  height=height) == reward(grasped=False, grip_dist=0.08, xy_dist=1.0)


def test_negative_grip_dist_is_clipped():
    assert reward(grasped=False, grip_dist=-0.2) == reward(grasped=False, grip_dist=0.0) == pytest.approx(
        LIFT_RAMP_REACH)


def test_clipping():
    assert reward(lift=-0.5) == reward(lift=0.0)
    assert reward(lift=1.5, lift_height=0.09, xy_dist=0.01, height=0.02) == reward(lift=1.0, lift_height=0.09,
                                                                                   xy_dist=0.01, height=0.02)
    assert reward(lift=1.0, lift_height=0.09, xy_dist=0.6) == reward(lift=1.0, lift_height=0.09,
                                                                     xy_dist=CARRY_RANGE) == pytest.approx(CLEARED)
    assert reward(lift=1.0, lift_height=0.09, xy_dist=0.0, height=-0.05) == reward(lift=1.0, lift_height=0.09,
                                                                                   xy_dist=0.0, height=0.0)


def test_dragging_on_the_table_earns_no_carry_credit():
    for xy, height in itertools.product(XY, HEIGHT):
        assert reward(lift=0.0, lift_height=0.0, xy_dist=xy, height=height) == pytest.approx(LIFT_RAMP_GRASPED)


def test_carry_credit_is_linear_in_the_distance():
    """The carry term pulls as much per centimetre far from the base as near it (beside the top face)."""
    offsets = np.linspace(RADIUS, CARRY_RANGE, 20)
    rewards = [reward(lift=1.0, lift_height=0.09, xy_dist=x, height=0.0) for x in offsets]
    assert np.diff(rewards) == pytest.approx(-LIFT_RAMP_CARRY * np.diff(offsets) / CARRY_RANGE)


def test_lowered_beside_the_base_earns_no_seat_credit():
    for xy in [RADIUS, 0.05, 0.1]:
        near = 1 - xy / CARRY_RANGE
        assert reward(lift=1.0, lift_height=0.09, xy_dist=xy, height=0.0) == pytest.approx(CLEARED + 0.1 * near)


def test_holding_pays_most_over_the_centre():
    """While held at the stacked height, the reward falls with the offset from the base's centre, fastest over the
    top face: holding where a release tips the block is worth less than holding where it does not."""
    offsets = np.linspace(0.0, 0.08, 17)
    rewards = [reward(lift=1.0, lift_height=0.09, xy_dist=x, height=0.0) for x in offsets]
    assert all(later < earlier for earlier, later in zip(rewards, rewards[1:]))
    slopes = -np.diff(rewards) / np.diff(offsets)
    assert min(slopes[offsets[1:] <= RADIUS]) > 2 * max(slopes[offsets[:-1] >= RADIUS])


def test_bounds():
    """placed and released_on_base pay constants (test_corner_values, test_precedence)."""
    for grasped in [False, True]:
        for g, lift, lh, xy, h in itertools.product(GRIP[::2], LIFT, LIFT_HEIGHT + [10.0], XY, HEIGHT):
            assert 0.0 <= reward(False, False, grasped, g, lift, lh, xy, h) <= 0.6 + 1e-12


@pytest.mark.parametrize('carry_range, centre_radius', [(0.0, 0.04), (-1.0, 0.04), (0.42, 0.0), (0.42, -0.01),
                                                         (float('nan'), 0.04), (0.42, float('nan'))])
@pytest.mark.parametrize('placed', [False, True])
def test_ranges_must_be_positive(carry_range, centre_radius, placed):
    with pytest.raises(ValueError, match='positive'):
        lift_ramp_stack_reward(placed=placed, released_on_base=False, grasped=True, grip_dist=0.0, lift=0.5,
                               lift_height=0.02, xy_dist=0.1, height=0.0, carry_range=carry_range,
                               centre_radius=centre_radius)
