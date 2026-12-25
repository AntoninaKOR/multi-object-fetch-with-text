"""Tests for shaped_stack_reward, the Stack tasks' Shaped reward as a function of the stack's state (no simulation)."""
import itertools

import numpy as np
import pytest

from multi_object_fetch.env import (SHAPED_CARRY, SHAPED_GRASPED, SHAPED_LIFT, SHAPED_OVER_LIFT, SHAPED_OVER_TOLERANCE,
                                    SHAPED_PLACED, SHAPED_REACH, SHAPED_RELEASED, SHAPED_SEAT, shaped_stack_reward)

CARRY_RANGE = 0.42  # m
RADIUS = 0.04  # m


def reward(placed=False, released_on_base=False, grasped=True, grip_dist=0.0, lift=0.0, xy_dist=0.3, height=0.1):
    return shaped_stack_reward(placed=placed, released_on_base=released_on_base, grasped=grasped,
                               grip_dist=grip_dist, lift=lift, xy_dist=xy_dist, height=height,
                               carry_range=CARRY_RANGE, centre_radius=RADIUS)


GRIP = [0.0, 0.01, 0.05, 0.1, 0.3, 1.0]
LIFT = [-0.5, 0.0, 0.1, 0.5, 0.9, 1.0, 1.5]
XY = [0.0, 0.01, 0.03, 0.04, 0.06, 0.2, 0.42, 0.6]
XY_BESIDE = [xy for xy in XY if xy >= RADIUS]  # Not over the base's top face.
HEIGHT = [-0.05, 0.0, 0.005, 0.02, 0.1, 0.3]


def grasped_rewards():
    return [reward(lift=lift, xy_dist=xy, height=height) for lift, xy, height in itertools.product(LIFT, XY, HEIGHT)]


def reach_rewards():
    beside = [reward(grasped=False, grip_dist=g, lift=lift, xy_dist=xy, height=h)
              for g, lift, xy, h in itertools.product(GRIP, LIFT, XY_BESIDE, HEIGHT)]
    low = [reward(grasped=False, grip_dist=g, lift=lift, xy_dist=xy, height=h)  # Below the stacked position ...
           for g, lift, xy, h in itertools.product(GRIP, LIFT, XY, [-0.05, -0.02])]
    knocked = [reward(grasped=False, grip_dist=g, lift=lift, xy_dist=xy, height=h)  # ... or on a knocked-over base.
               for g, lift, xy, h in itertools.product(GRIP, [0.0, 0.5, 0.79], XY, HEIGHT)]
    return beside + low + knocked


def test_stage_values():
    assert SHAPED_PLACED == 1.0 and SHAPED_RELEASED == 0.9
    assert SHAPED_GRASPED + SHAPED_LIFT + SHAPED_CARRY + SHAPED_SEAT == pytest.approx(0.6)
    assert SHAPED_REACH < SHAPED_GRASPED


def test_corner_values():
    assert reward(placed=True, grasped=False) == 1.0
    assert reward(released_on_base=True, grasped=False) == 0.9
    assert reward(grasped=False, grip_dist=0.0) == pytest.approx(0.15)
    assert reward(grasped=False, grip_dist=0.1) == pytest.approx(0.15 * (1 - np.tanh(0.5)))
    assert reward(grasped=False, grip_dist=10.0) == pytest.approx(0.0, abs=1e-9)
    assert reward(lift=0.0, xy_dist=0.0, height=-0.09) == pytest.approx(0.25)  # Grasped on the table.
    assert reward(lift=1.0, xy_dist=0.0, height=0.0) == pytest.approx(0.6)  # Held on the base's centre.
    assert reward(lift=1.0, xy_dist=CARRY_RANGE, height=0.0) == pytest.approx(0.35)  # Lifted, far away.
    assert reward(lift=1.0, xy_dist=0.0, height=0.1) == pytest.approx(0.5 + 0.1 * (1 - np.tanh(1.0)))
    assert reward(lift=0.5, xy_dist=CARRY_RANGE / 2, height=0.1) == pytest.approx(0.25 + 0.05 + 0.15 * 0.125)
    assert reward(lift=1.0, xy_dist=RADIUS / 2, height=0.0) == pytest.approx(
        0.25 + 0.1 + 0.15 * (1 - RADIUS / 2 / CARRY_RANGE) + 0.05)


def test_returns_a_float():
    for value in (reward(placed=True), reward(released_on_base=True), reward(grasped=False), reward(lift=0.5)):
        assert type(value) is float


def test_stage_order():
    reach, grasped = reach_rewards(), grasped_rewards()
    assert max(reach) <= SHAPED_REACH < SHAPED_GRASPED <= min(grasped)
    assert max(grasped) <= 0.6 + 1e-12 < SHAPED_RELEASED < SHAPED_PLACED


def test_precedence():
    """placed over released_on_base over grasped over reaching, whatever the other inputs say."""
    for grasped, released in itertools.product([False, True], repeat=2):
        assert reward(placed=True, released_on_base=released, grasped=grasped, lift=1.0, xy_dist=0.0) == 1.0
    # Still held against the base: no release credit.
    assert reward(released_on_base=True, grasped=True, lift=1.0, xy_dist=0.0, height=0.0) == pytest.approx(0.6)
    # Not grasped and not over the base: lift and position of the block do not matter, only the gripper's distance.
    assert len({reward(grasped=False, grip_dist=0.05, lift=lift, xy_dist=xy, height=h)
                for lift, xy, h in itertools.product(LIFT, XY_BESIDE, HEIGHT)}) == 1


@pytest.mark.parametrize('name, values', [('lift', LIFT), ('xy_dist', XY[::-1]), ('height', HEIGHT[::-1])])
def test_monotone_while_grasped(name, values):
    """More lift, less horizontal distance to the base or less height above the stacked position never lowers it."""
    others = {'lift': LIFT, 'xy_dist': XY, 'height': HEIGHT}
    del others[name]
    (first, first_values), (second, second_values) = others.items()
    for a, b in itertools.product(first_values, second_values):
        rewards = [reward(**{name: v, first: a, second: b}) for v in values]
        assert all(later >= earlier - 1e-12 for earlier, later in zip(rewards, rewards[1:])), (a, b, rewards)


def test_monotone_while_reaching():
    rewards = [reward(grasped=False, grip_dist=g) for g in GRIP[::-1]]
    assert all(later > earlier for earlier, later in zip(rewards, rewards[1:]))


@pytest.mark.parametrize('point, name', [(dict(lift=1.0, xy_dist=RADIUS, height=0.0), 'xy_dist'),  # top face's rim
                                         (dict(lift=0.0, xy_dist=0.0, height=0.0), 'lift'),
                                         (dict(lift=1.0, xy_dist=0.0, height=0.0), 'lift'),
                                         (dict(lift=1.0, xy_dist=CARRY_RANGE, height=0.0), 'xy_dist'),
                                         (dict(lift=1.0, xy_dist=0.0, height=0.0), 'height')])
def test_no_jumps(point, name):
    eps = 1e-4
    values = [reward(**{**point, name: point[name] + d}) for d in (-eps, 0.0, eps)]
    steepest = SHAPED_CARRY / CARRY_RANGE + SHAPED_SEAT / RADIUS + 10 * SHAPED_SEAT  # Per m (or per unit of lift).
    assert max(values) - min(values) <= 2 * eps * steepest


@pytest.mark.parametrize('xy, height', [(0.0, 0.0), (0.02, 0.0), (0.0, 0.02), (0.035, 0.005), (0.0, -0.005)])
def test_released_over_the_base_pays_as_held(xy, height):
    """Letting go over the top face (the block falls or settles onto it) never pays less than holding it there."""
    for lift in [SHAPED_OVER_LIFT, 0.9, 1.0]:
        held = reward(lift=lift, xy_dist=xy, height=height)
        assert reward(grasped=False, grip_dist=0.08, lift=lift, xy_dist=xy, height=height) == held > SHAPED_REACH


@pytest.mark.parametrize('lift, xy, height', [(1.0, RADIUS, 0.0),  # beside the top face
                                              (1.0, 0.0, -SHAPED_OVER_TOLERANCE),  # below the stacked position
                                              (SHAPED_OVER_LIFT - 0.01, 0.0, 0.0)])  # on a knocked-over base
def test_released_elsewhere_pays_as_reaching(lift, xy, height):
    assert reward(grasped=False, grip_dist=0.08, lift=lift, xy_dist=xy, height=height) == reward(
        grasped=False, grip_dist=0.08, xy_dist=1.0)


def test_negative_grip_dist_is_clipped():
    assert reward(grasped=False, grip_dist=-0.2) == reward(grasped=False, grip_dist=0.0) == pytest.approx(SHAPED_REACH)


def test_carrying_low_pays_less_than_lifting():
    """Half lifted right beside the tower pays less than fully lifted far from it: lift before carrying."""
    assert reward(lift=0.5, xy_dist=0.09, height=-0.09) < reward(lift=1.0, xy_dist=CARRY_RANGE, height=0.2)


def test_clipping():
    assert reward(lift=-0.5) == reward(lift=0.0)
    assert reward(lift=1.5, xy_dist=0.01, height=0.02) == reward(lift=1.0, xy_dist=0.01, height=0.02)
    assert reward(lift=1.0, xy_dist=0.6) == reward(lift=1.0, xy_dist=CARRY_RANGE) == pytest.approx(0.35)
    assert reward(lift=1.0, xy_dist=0.0, height=-0.05) == reward(lift=1.0, xy_dist=0.0, height=0.0)


def test_dragging_on_the_table_earns_no_carry_credit():
    for xy, height in itertools.product(XY, HEIGHT):
        assert reward(lift=0.0, xy_dist=xy, height=height) == pytest.approx(SHAPED_GRASPED)


def test_lowered_beside_the_base_earns_no_seat_credit():
    for xy in [RADIUS, 0.05, 0.1]:
        near = 1 - xy / CARRY_RANGE
        assert reward(lift=1.0, xy_dist=xy, height=0.0) == pytest.approx(0.35 + 0.15 * near)


def test_holding_pays_most_over_the_centre():
    """While held at the stacked height, the reward falls with the offset from the base's centre, fastest over the
    top face: holding where a release tips the block is worth less than holding where it does not."""
    offsets = np.linspace(0.0, 0.08, 17)
    rewards = [reward(lift=1.0, xy_dist=x, height=0.0) for x in offsets]
    assert all(later < earlier for earlier, later in zip(rewards, rewards[1:]))
    slopes = -np.diff(rewards) / np.diff(offsets)
    assert min(slopes[offsets[1:] <= RADIUS]) > 2 * max(slopes[offsets[:-1] >= RADIUS])


def test_bounds():
    for placed, released, grasped in itertools.product([False, True], repeat=3):
        for g, lift, xy, h in itertools.product(GRIP[::2], LIFT, XY, HEIGHT):
            value = reward(placed, released, grasped, g, lift, xy, h)
            assert 0.0 <= value <= 1.0


@pytest.mark.parametrize('carry_range, centre_radius', [(0.0, 0.04), (-1.0, 0.04), (0.42, 0.0), (0.42, -0.01),
                                                         (float('nan'), 0.04), (0.42, float('nan'))])
def test_ranges_must_be_positive(carry_range, centre_radius):
    with pytest.raises(ValueError, match='positive'):
        shaped_stack_reward(placed=False, released_on_base=False, grasped=True, grip_dist=0.0, lift=0.5, xy_dist=0.1,
                            height=0.0, carry_range=carry_range, centre_radius=centre_radius)
