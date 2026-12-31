"""The standard-step method: water surfaces linked along the stream network (Standard_Step).

Without it, each cross section's rating curve is its own: the water is at normal depth for the cross section's
geometry and slope, whatever the cross sections around it are like. With it, the water surfaces come from the energy
equation between neighbouring cross sections instead, marched upstream from the network's outlets, as in a
one-dimensional hydraulic model (Chow, 1959). Between a cross section u and the one below it, d, L metres apart along
the stream:

    WSE_u + h_u = WSE_d + h_d + L Sf + C |h_u - h_w| / n,    h = a V^2 / 2g

with Sf = ((Q_u + Q_d) / ((K_u + K_d) f))^2, the average-conveyance friction slope (K the conveyance, f the
slope_adjustment_factor), a the velocity-head coefficient of the channel and the overbanks, and C 0.1 where the flow
speeds up going downstream and 0.3 where it slows. The eddy loss (the last term) is reckoned on the change in velocity
head from u to the cross section w, the first EDDY_LENGTH (300 m, Standard_Step_Eddy_Length) or more downstream in the
reach (or its last), n cross sections below u, and each step takes 1/n of it. A steady widening or narrowing is charged
in full that way, but not the cross sections' differences from their neighbours: with cross sections a cell apart, those
come and go over tens of metres, and charging each step's change (n = 1, as HEC-RAS does with cross sections hundreds of
metres apart) added up to half the friction on a big braided river, and raised its water metres above normal depth. The
window has its own cost: a real change in velocity head, as where the water draws down to critical depth above a steep
reach, is charged over the window above it, raising the water there. On Chow's (1959) channel drawn down to critical
depth (testing/test_benchmarks.py), a window of 300 m puts the water up to 0.03 m above the exact profile, as 1 km
does, but 0.002 m above normal depth upstream of the drawdown, where 1 km put it 0.006 m above; on a channel whose width
varies by a fifth from cell to cell, the eddy loss raises the water 0.07 m (1 km: 0.02 m; each step's own: 0.46 m).

The upstream water surface is the subcritical root, the lowest above critical depth and above the cross section's water
at the flow before (so that it never falls as the flow rises, which the lowest root can in a compound channel), or
critical depth where there's none (where the water below is supercritical, or the cross section above needs more energy
even at critical depth).

Where the water speeds up going downstream, the eddy loss (the contraction loss, C 0.1) is reckoned at the velocity
head the water would have without it, the root with the expansion loss alone, and the water then raised from there to
make it up. Reckoned at the water's own velocity head, the loss would grow with the water faster than its energy near
critical depth, where (1 + C / n) Fr^2 > 1: the energy equation's root near the one without the loss then only touches
zero, or isn't there, and the step landed on a root far above it, as if critical depth were at a Froude number of
0.95 (uniform flow at 0.986, n 1, stood 0.02 m above normal depth). Reckoned so, the loss in a steady drawdown is
C (1 - Fr^2) / (1 - (1 - C) Fr^2) of the gain in velocity head: C where the water is slow, falling to nothing at
critical depth, so that the water draws down to the energy equation's own critical depth. The expansion loss falls as
the water rises, so it's the water's own: its root is the lowest above the root without it, and below the water surface
whose velocity head is the far end's.

Each reach's rated cells are put in order along the stream (arc.bathymetry.smoothing.order_reach): by the reaches next
to it in the network, on the stream raster if they have no rating curves, or else by where its line ends, and only
failing those by its stream cells' elevations. A march from the wrong end piles water up from there, and the
elevations, the carved beds above all, are noisy where the water is flat. Their rating curves are then worked out
again at flows common to the reach (flows_for): N flows (VDT_Database_NumIterations), N - 1 of them shares of each
cell's maximum flow, (j / (N - 1))^FLOW_POWER for j = 1 to N - 1, and its baseflow, however small, so that what is read
at the baseflow is the held water below, not a line from the flows either side. The shares crowd towards the small flows,
where the water rises fastest and the baseflow's held water gives way to the step's, and a march's water at a flow is
the floor for the next (see _march), so the march can only find where the water jumps from one root to another as
closely as its flows are spaced there. With the flows j/N of the maximum, the first at or above the baseflow in its
place, the gap above the baseflow was as wide as any: water read between the flows there was as much as metres low.
A reach starts from the water surface of the first rated cell of the reach below it at the same share of that reach's
maximum flow (interpolated between its flows, which are shares of its own maximum flow but for its baseflow), and an
outlet from its last cell's normal depth (arc.hydraulics.wse_for_discharge), or where it ends at the sea (Sea_Level),
from the sea's level, both at least critical depth. The sea stands where it does whatever the river brings, and normal
depth at a mouth, metres of water between the banks of a big river on flat ground, backed up over the land for tens of
kilometres. Where the
reaches below have no rated cells (one in
a lake, or one the flow file leaves out), the reach starts as an outlet does, but no higher than the water at the top of the first reach further down that has
them, risen by the reach's median slope over the straight distance between them: normal depth at one cross section, a
choke as like as not on flat water, could otherwise stand the whole reach metres above the river below it. The water
below isn't passed on in full, as it is from a reach next to it, as the gap's fall is only an estimate. Each
increment's velocity, top width and wetted perimeter are then the cell's own cross section's at its water surface.

The baseflow stays in the channel. The bathymetry carves each channel to carry its baseflow, by Manning's equation,
with its water at a level (its bank elevation with Bathy_Use_Banks, and otherwise its stream cell's, or that of the
ground just past its banks where it is lower: arc.bathymetry.channel.held_level), by the hydraulics
the rating curves use (arc.bathymetry.channel.carved_depth), so normal depth puts the baseflow there. The step
needn't: where a channel was carved for a steeper slope than the levels fall, its water loses more to friction than
the banks drop, and rises over them going upstream. So at every flow up to its baseflow,
a cell whose channel's depth came from its baseflow (not a drainage-area depth) has its water held at most at its
level (baseflow_levels), the energy above that taken as lost there, as over a riffle, and the march goes on upstream
from the held water. A steep section is held there too where its critical depth is higher: supercritical water is below
critical depth. With the baseflow one of the flows, curve2flood reads the held water at it, not a line from the flows
either side of it.

Each cross section has a table of LEVELS water surfaces, from its bed to well above the top of its own rating curve:
it brackets each step's water surface (or, where the water below stands higher than the table reaches, the search goes
on above it), and gives the critical depth, and an outlet's normal depth where wse_for_discharge has none. The march
works a table's hydraulics out only as far up as it looks, which is seldom near the table's top (_fill). Each water
surface is then found with the exact hydraulics, so that no interpolation error builds up from one step to the next.
Where the energy jumps across what's needed instead, as where the water tops a high point of a cross section and the
low ground beyond joins it at once (arc.hydraulics), its area, conveyance and velocity head jumping, the water surface
is the high point's level for a range of water below, and it's taken on the side with energy enough, so that the step
above always gets the same hydraulics from it.
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from typing import NamedTuple

import networkx as nx
import numpy as np
from numba import njit

from arc.bathymetry.larger_rivers import without_reaches
from arc.bathymetry.smoothing import order_reach
from arc.hydraulics import (
    DepthRoughness,
    _check_slope_factor,
    _parameters,
    hydraulic_connect,
    hydraulic_profile,
    wse_for_discharge,
)
from arc.outputs.rating_curves import RatingCurves
from arc.rating_curve import (
    WSE,
    P,
    Q,
    T,
    V,
    _banks,
    section_hydraulics,
    section_hydraulics_at,
)
from arc.xsection.xsection import XSection

G = 9.81 # m/s^2: the acceleration of gravity, for the velocity head
LEVELS = 240  # water surfaces in each cross section's table
FILLED_AHEAD = 24  # and how many of them past what a march has needed yet have their hydraulics worked out at a time
_LEVEL_STEPS = np.arange(LEVELS, dtype=np.float64)
_NO_CONNECT = np.empty(0)  # connection levels for a cross section without threads (arc.hydraulics)
TOLERANCE = 1e-6  # metres: how closely each step's water surface is found
CONTRACTION = 0.1  # loss coefficients on the change in velocity head, where the flow speeds up going downstream...
EXPANSION = 0.3  # ...and where it slows
EDDY_LENGTH = 300.0  # metres: the eddy loss is reckoned on the change in velocity head over this far downstream
OUTLET_REACH = 3.0  # cells: how near an outlet's last cross section a water surface given for it must be
OUTLET_FALL = 1.0  # m: or, further away, how little its slope may fall on the way there
FLOW_POWER = 1.5  # the flows are (j / (N - 1))^FLOW_POWER of the maximum flow, crowded towards the small flows


@njit(cache=True, error_model="numpy")
def _alpha(area, conveyance, channel_area, channel_conveyance):
    """The velocity-head coefficient of the channel and the overbanks taken together:
    sum(K_i^3 / A_i^2) A^2 / K^3, over the channel and the two overbanks lumped as one."""
    terms = 0.0
    if channel_area > 0.0:
        terms += channel_conveyance ** 3 / channel_area ** 2

    overbank_area, overbank_conveyance = area - channel_area, conveyance - channel_conveyance
    if overbank_area > 1e-9 and overbank_conveyance > 0.0:
        terms += overbank_conveyance ** 3 / overbank_area ** 2

    return area * area * terms / conveyance ** 3 if conveyance > 0.0 else 1.0


@njit(cache=True, error_model="numpy")
def _hydraulics(stations, elevations, mannings_n, center, left_bank, right_bank, wse, k_decay, shallow_factor,
                deep_factor, connect=None):
    """The area (at least 1e-9), conveyance and velocity-head coefficient at a water surface, exactly, then the
    wetted perimeter and top width. connect: the profile's connection levels (arc.hydraulics), empty for none."""
    a, p, t, k, a_channel, k_channel = section_hydraulics(stations, elevations, mannings_n, center, left_bank,
                                                          right_bank, wse, k_decay, shallow_factor, deep_factor,
                                                          connect)
    return max(a, 1e-9), k, _alpha(a, k, a_channel, k_channel), p, t


@njit(cache=True, error_model="numpy")
def _excess(wse, area, conveyance, alpha, q_up, energy_down, eddy_head, eddy_steps, conveyance_down, flow_sum, length,
            slope_factor, extra):
    """The energy at a water surface of the upstream cross section, whose area, conveyance and alpha are these, less
    what the energy equation needs there: with the expansion loss where the water slows going downstream, and extra,
    the contraction loss (see _step_up)."""
    head = alpha * (q_up / area) ** 2 / (2.0 * G)
    friction = (flow_sum / max((conveyance_down + conveyance) * slope_factor, 1e-9)) ** 2
    return wse + head - (energy_down + length * friction + EXPANSION * max(head - eddy_head, 0.0) / eddy_steps
                         + extra)


@njit(cache=True, error_model="numpy")
def _root(stations, elevations, mannings_n, center, left_bank, right_bank, k_decay, shallow_factor, deep_factor,
          low, high, f_low, f_high, state_low, state_high, q_up, energy_down, eddy_head, eddy_steps, conveyance_down,
          flow_sum, length, slope_factor, extra, connect=None):
    """The water surface between low (energy short) and high (enough) where the energy equation holds, by the
    Illinois variant of the false position method, to TOLERANCE, given the excess (_excess) and the state (_hydraulics)
    at both; and the state at the water surface."""
    if f_low >= 0.0:
        return low, state_low

    if f_high <= 0.0:
        return high, state_high

    wse = high
    side = 0
    for _ in range(100):
        wse = (low * f_high - high * f_low) / (f_high - f_low)
        state = _hydraulics(stations, elevations, mannings_n, center, left_bank, right_bank, wse, k_decay,
                            shallow_factor, deep_factor, connect)
        f = _excess(wse, state[0], state[1], state[2], q_up, energy_down, eddy_head, eddy_steps, conveyance_down,
                    flow_sum, length, slope_factor, extra)
        if f > 0.0:
            high, f_high, state_high = wse, f, state
            if side == -1:
                f_low *= 0.5
            side = -1
        else:
            low, f_low, state_low = wse, f, state
            if side == 1:
                f_high *= 0.5
            side = 1

        if abs(f) < 1e-12:
            return wse, state

        if high - low < TOLERANCE:
            break

    # The side with energy enough: where the energy jumps across what's needed, as where the water tops a high point
    # of the cross section and the low ground beyond joins it, the bracket closes on the jump, and the side its last
    # guess fell on would decide the hydraulics the next step up takes from it
    return high, state_high


@njit(cache=True, error_model="numpy")
def _velocity_head(alpha, area, q):
    """a V^2 / 2g of q through an area."""
    return alpha * (q / area) ** 2 / (2.0 * G)


@njit(cache=True, error_model="numpy")
def _critical_index(levels, alpha, area, q, ordered=False):
    """The index of the level of a table whose water surface plus velocity head is least, carrying q: critical depth.
    The first such level, or the first whose energy is NaN, as np.argmin picks. ordered says the table is (_ordered),
    so that the search can stop at the first level at or above the least energy so far: no energy is NaN or below its
    level."""
    best = 0
    least = levels[0] + _velocity_head(alpha[0], area[0], q)
    stop = ordered and abs(q) < 1e100  # and so is every velocity head finite
    for i in range(1, levels.size):
        if stop and levels[i] >= least:
            break

        energy = levels[i] + _velocity_head(alpha[i], area[i], q)
        if energy < least or (energy != energy and least == least):  # noqa: PLR0124
            best, least = i, energy

    return best


@njit(cache=True, error_model="numpy")
def _critical(levels, alpha, area, q, ordered=False):
    """The level of least energy carrying q (_critical_index)."""
    return levels[_critical_index(levels, alpha, area, q, ordered)]


@njit(cache=True, error_model="numpy")
def _ordered(levels, alpha, area, first=0):
    """Whether a table's levels ascend, all finite, with its alpha finite and at least 0 and its area finite, from
    row first on."""
    for i in range(first, levels.size):
        if not (np.isfinite(levels[i]) and np.isfinite(alpha[i]) and alpha[i] >= 0.0 and np.isfinite(area[i])):
            return False

        if i > first and not levels[i] > levels[i - 1]:
            return False

    return True


@njit(cache=True, error_model="numpy")
def _fill(levels, alpha, area, conveyance, filled, count, stations, elevations, mannings_n, center, left_bank,
          right_bank, k_decay, shallow_factor, deep_factor, connect=None):
    """Work out a table's rows (alpha, area and conveyance at its levels, all of which it has) up to its count'th.
    filled[0] is how many it has, from the lowest up, and filled[1] whether those are in order (_ordered): once they
    aren't, all of them are worked out, as the searches then look at them all."""
    first = filled[0]
    count = min(max(count, first), levels.size)
    while first < count:
        rows = _table(stations, elevations, mannings_n, center, left_bank, right_bank, levels[first:count], k_decay,
                      shallow_factor, deep_factor, connect)
        for i in range(first, count):
            area[i], conveyance[i], alpha[i] = max(rows[0, i - first], 1e-9), rows[3, i - first], rows[4, i - first]

        filled[0] = count
        if filled[1] and not _ordered(levels[:count], alpha[:count], area[:count], max(first - 1, 0)):
            filled[1] = 0

        first = count
        if not filled[1]:
            count = levels.size


@njit(cache=True, error_model="numpy")
def _filled_critical_index(levels, alpha, area, conveyance, filled, q, stations, elevations, mannings_n, center,
                           left_bank, right_bank, k_decay, shallow_factor, deep_factor, connect=None):
    """_critical_index over the whole of a table worked out so far up (_fill), working it out further only while a
    level above could have less energy: no energy is below its level, where the table is in order."""
    if not abs(q) < 1e100:
        _fill(levels, alpha, area, conveyance, filled, levels.size, stations, elevations, mannings_n, center,
              left_bank, right_bank, k_decay, shallow_factor, deep_factor, connect)

    while True:
        rows = filled[0]
        index = _critical_index(levels[:rows], alpha[:rows], area[:rows], q, filled[1] != 0)
        if rows == levels.size or (filled[1]
                                   and levels[rows - 1] >= levels[index] + _velocity_head(alpha[index], area[index], q)):
            return index

        _fill(levels, alpha, area, conveyance, filled, rows + FILLED_AHEAD, stations, elevations, mannings_n, center,
              left_bank, right_bank, k_decay, shallow_factor, deep_factor, connect)


@njit(cache=True, error_model="numpy")
def _lowest_root(levels, alpha, area, conveyance, stations, elevations, mannings_n, center, left_bank, right_bank,
                 k_decay, shallow_factor, deep_factor, q_up, length, slope_factor, lowest, lowest_state, energy_down,
                 flow_sum, conveyance_down, eddy_head, eddy_steps, extra, filled, connect=None):
    """The lowest water surface at or above lowest where the energy is enough (_excess, with extra), and whether
    that is lowest itself, and the highest water surface the search worked the hydraulics out at; and the state at the
    water surface, given lowest's (lowest_state). The table's levels are where the hydraulics are known already: at
    each, its row is what _hydraulics gives there. filled is the table's (_fill)."""
    nan = math.nan
    f_lowest = _excess(lowest, lowest_state[0], lowest_state[1], lowest_state[2], q_up, energy_down, eddy_head,
                       eddy_steps, conveyance_down, flow_sum, length, slope_factor, extra)
    if f_lowest >= 0.0:
        return lowest, True, lowest, lowest_state

    # The first level above lowest with energy enough, by the table, brackets the root with the level below it
    first = -1
    start = 0
    if filled[1]:
        # The levels up to lowest, by bisection
        high_index = levels.size
        while start < high_index:
            middle = (start + high_index) // 2
            if levels[middle] > lowest:
                high_index = middle
            else:
                start = middle + 1

    f_first = f_before = 0.0
    before = -2  # the last level whose excess the search worked out, short of enough
    for i in range(start, levels.size):
        if levels[i] > lowest:
            if i >= filled[0]:
                _fill(levels, alpha, area, conveyance, filled, i + FILLED_AHEAD, stations, elevations, mannings_n,
                      center, left_bank, right_bank, k_decay, shallow_factor, deep_factor, connect)

            head = _velocity_head(alpha[i], area[i], q_up)
            loss = EXPANSION * max(head - eddy_head, 0.0) / eddy_steps
            friction = (flow_sum / max((conveyance_down + conveyance[i]) * slope_factor, 1e-9)) ** 2
            f = levels[i] + head - (energy_down + length * friction + loss + extra)
            if f >= 0.0:
                first, f_first = i, f
                break

            before, f_before = i, f

    if first >= 0:
        low, high = max(levels[first - 1], lowest), levels[first]
        state_high, f_high = (area[first], conveyance[first], alpha[first], nan, nan), f_first
        if low == lowest:
            state_low, f_low = lowest_state, f_lowest
        else:
            i = first - 1 if first > 0 else levels.size - 1
            state_low = (area[i], conveyance[i], alpha[i], nan, nan)
            f_low = f_before if before == i else _excess(low, state_low[0], state_low[1], state_low[2], q_up,
                                                         energy_down, eddy_head, eddy_steps, conveyance_down,
                                                         flow_sum, length, slope_factor, extra)
    else:
        # The water below stands higher than the table reaches, backing water up beyond it: look higher
        low = max(levels[levels.size - 1], lowest)
        if low == lowest:
            state_low, f_low = lowest_state, f_lowest
        else:
            i = levels.size - 1
            state_low = (area[i], conveyance[i], alpha[i], nan, nan)
            f_low = _excess(low, state_low[0], state_low[1], state_low[2], q_up, energy_down, eddy_head, eddy_steps,
                            conveyance_down, flow_sum, length, slope_factor, extra)
            
        rise = max(energy_down - low, 0.0) + 0.5
        high = low + rise
        enough = False
        f_high = 0.0
        state_high = lowest_state
        for _ in range(60):
            state_high = _hydraulics(stations, elevations, mannings_n, center, left_bank, right_bank, high,
                                     k_decay, shallow_factor, deep_factor, connect)
            f_high = _excess(high, state_high[0], state_high[1], state_high[2], q_up, energy_down, eddy_head,
                             eddy_steps, conveyance_down, flow_sum, length, slope_factor, extra)
            if f_high >= 0.0:
                enough = True
                break

            low, rise, state_low, f_low = high, 2.0 * rise, state_high, f_high
            high = low + rise

        if not enough:
            return lowest, True, high, lowest_state

    wse, state = _root(stations, elevations, mannings_n, center, left_bank, right_bank, k_decay, shallow_factor,
                       deep_factor, low, high, f_low, f_high, state_low, state_high, q_up, energy_down, eddy_head,
                       eddy_steps, conveyance_down, flow_sum, length, slope_factor, extra, connect)
    return wse, False, high, state


@njit(cache=True, error_model="numpy")
def _step_up(levels, alpha, area, conveyance, stations, elevations, mannings_n, center, left_bank, right_bank, k_decay,
             shallow_factor, deep_factor, q_up, length, slope_factor, floor, floor_state, wse_down, q_down,
             critical_down, conveyance_down, head_down, eddy_head, eddy_steps, filled, connect=None):
    """step_up, given the upstream cross section's table and profile, and the downstream one's water surface, its
    critical depth, and its conveyance and velocity head there. Also returns the upstream critical depth, which the
    next step up takes as its critical_down, the highest water surface it worked out the upstream cross section's
    hydraulics at, beyond its table's levels, and the state (_hydraulics) at the water surface, the wetted perimeter
    and top width NaN where they weren't worked out. floor_state is the state at floor, if its area isn't NaN.
    filled is how far up the table is worked out and whether it's ordered, which it works out further as it needs
    (_fill).

    The water surface is the lowest root with the expansion loss alone (which is the root with the eddy loss where the
    water slows going downstream); where the water there speeds up going downstream instead, the contraction loss is
    reckoned at its velocity head, and the water raised from there to make it up (see the notes above)."""
    index = _filled_critical_index(levels, alpha, area, conveyance, filled, q_up, stations, elevations, mannings_n,
                                   center, left_bank, right_bank, k_decay, shallow_factor, deep_factor, connect)
    critical = levels[index]
    nan = math.nan
    if wse_down < critical_down:
        # The water below is supercritical, and no subcritical water surface steps up from it
        return max(critical, floor), True, critical, max(critical, floor), (nan, nan, nan, nan, nan)

    energy_down = wse_down + head_down
    flow_sum = q_up + q_down
    lowest = max(critical, floor)
    if lowest == critical:
        lowest_state = (area[index], conveyance[index], alpha[index], nan, nan)
    elif lowest == floor and floor_state[0] == floor_state[0]:
        lowest_state = floor_state
    else:
        lowest_state = _hydraulics(stations, elevations, mannings_n, center, left_bank, right_bank, lowest,
                                   k_decay, shallow_factor, deep_factor, connect)
        
    wse, at_lowest, top, state = _lowest_root(levels, alpha, area, conveyance, stations, elevations, mannings_n,
                                              center, left_bank, right_bank, k_decay, shallow_factor, deep_factor,
                                              q_up, length, slope_factor, lowest, lowest_state, energy_down, flow_sum,
                                              conveyance_down, eddy_head, eddy_steps, 0.0, filled, connect)
    head = _velocity_head(state[2], state[0], q_up)
    if eddy_head > head:
        # The water speeds up going downstream: the contraction loss at this velocity head, made up from here
        contraction = CONTRACTION * (eddy_head - head) / eddy_steps
        wse, raised_none, raised_top, state = _lowest_root(levels, alpha, area, conveyance, stations, elevations,
                                                           mannings_n, center, left_bank, right_bank, k_decay,
                                                           shallow_factor, deep_factor, q_up, length, slope_factor,
                                                           wse, state, energy_down, flow_sum, conveyance_down,
                                                           eddy_head, eddy_steps, contraction, filled, connect)
        at_lowest, top = at_lowest and raised_none, max(top, raised_top)

    return wse, at_lowest and wse == critical, critical, top, state


@njit(cache=True, error_model="numpy")
def _march(levels, alpha, area, conveyance, stations, elevations, mannings_n, starts, centers, left_banks, right_banks,
           k_decay, shallow_factor, deep_factor, flows, start_wse, holds, hold_levels, lengths, far, slope_factor, out,
           connects=None, connect_starts=None, threaded=None, filled=None):
    """A reach's water surfaces at each of its flows (see apply_standard_step), its cross sections in order downstream:
    each one's table (levels, alpha, area and conveyance, a row each) and profile (cross section m's from starts[m] to
    starts[m + 1]), the last one's water surface at each flow before the checks (start_wse), the flows each one holds
    its water at most at its hold level, the lengths from each to the next and its eddy loss's far end (far). Also the
    number of steps, and for each cross section how many of its water surfaces are at critical depth and how many are
    held, and the highest water surface its hydraulics were worked out at (with filled, its table's too). Each increment, its own cross section's
    hydraulics at its water surface, goes in out (cross sections by flows by Q, V, T, WSE and P).

    The hydraulics a step has worked out already are taken as they are, not worked out again: the table's at its
    levels, the water surface's for the step above and the increment, and each cross section's at its water at the
    flow before, the next flow's floor. connects holds the profiles' connection levels end to end, each from
    connect_starts[m], where threaded says a cross section has threads (arc.hydraulics), or None for none. filled has
    a row for each table, how far up it's worked out and whether it's in order (_fill), or is None for tables worked out
    all the way up."""
    size, increments = flows.shape
    no_connect = np.empty(0)
    wse = np.empty((size, increments))
    heads = np.empty((size, increments))
    steps = 0
    critical_at = np.zeros(size, np.int64)
    held_at = np.zeros(size, np.int64)
    highest = np.full(size, -np.inf)
    last = size - 1
    if filled is None:
        rows = np.full((size, 2), levels.shape[1], np.int64)
        for m in range(size):
            rows[m, 1] = _ordered(levels[m], alpha[m], area[m])
    else:
        rows = filled

    states = np.full((size, 5), np.nan)  # each cross section's state at its water at the flow before (NaN for none)
    for j in range(increments):
        # No cross section's water falls as the flow rises
        floor = wse[last, j - 1] if j > 0 else -np.inf
        a, b = starts[last], starts[last + 1]
        connect = _connect_of(connects, connect_starts, threaded, last, no_connect)
        critical = levels[last][_filled_critical_index(
            levels[last], alpha[last], area[last], conveyance[last], rows[last], flows[last, j], stations[a:b],
            elevations[a:b], mannings_n[a:b], centers[last], left_banks[last], right_banks[last], k_decay,
            shallow_factor, deep_factor, connect)]
        w = max(start_wse[j], critical, floor)
        if holds[last, j] and w > hold_levels[last]:
            w = max(hold_levels[last], floor)
            held_at[last] += 1

        wse[last, j] = w
        highest[last] = max(highest[last], w)
        state = _hydraulics(stations[a:b], elevations[a:b], mannings_n[a:b], centers[last], left_banks[last],
                            right_banks[last], w, k_decay, shallow_factor, deep_factor, connect)
        conveyance_down = state[1]
        q = flows[last, j]
        heads[last, j] = _velocity_head(state[2], state[0], q)
        out[last, j, Q], out[last, j, V], out[last, j, T], out[last, j, WSE], out[last, j, P] = \
            q, q / state[0], state[4], w, state[3]
        for m in range(size - 2, -1, -1):
            floor = wse[m, j - 1] if j > 0 else -np.inf
            end = far[m]
            a, b = starts[m], starts[m + 1]
            connect = _connect_of(connects, connect_starts, threaded, m, no_connect)
            w, at_critical, critical, top, state = _step_up(
                levels[m], alpha[m], area[m], conveyance[m], stations[a:b], elevations[a:b], mannings_n[a:b],
                centers[m], left_banks[m], right_banks[m], k_decay, shallow_factor, deep_factor, flows[m, j],
                lengths[m], slope_factor, floor, (states[m, 0], states[m, 1], states[m, 2], states[m, 3], states[m, 4]),
                wse[m + 1, j], flows[m + 1, j], critical, conveyance_down, heads[m + 1, j], heads[end, j],
                float(end - m), rows[m], connect)
            held = holds[m, j] and w > hold_levels[m]
            if held:
                # The baseflow stays in its channel: the energy over its level is lost here
                w, at_critical = max(hold_levels[m], floor), False
                held_at[m] += 1

            wse[m, j] = w
            highest[m] = max(highest[m], top, w)
            if held or state[3] != state[3]:
                # Not the root's, or the table's, without the wetted perimeter and top width
                state = _hydraulics(stations[a:b], elevations[a:b], mannings_n[a:b], centers[m], left_banks[m],
                                    right_banks[m], w, k_decay, shallow_factor, deep_factor, connect)

            conveyance_down = state[1]
            states[m, 0], states[m, 1], states[m, 2], states[m, 3], states[m, 4] = state
            q = flows[m, j]
            heads[m, j] = _velocity_head(state[2], state[0], q)
            out[m, j, Q], out[m, j, V], out[m, j, T], out[m, j, WSE], out[m, j, P] = \
                q, q / state[0], state[4], w, state[3]
            steps += 1
            critical_at[m] += int(at_critical)

    if filled is not None:
        for m in range(size):
            highest[m] = max(highest[m], levels[m, rows[m, 0] - 1])

    return wse, steps, critical_at, held_at, highest


@njit(cache=True, error_model="numpy")
def _connect_of(connects, connect_starts, threaded, m, none):
    """Cross section m's connection levels from _march's connects, or none (empty) for a cross section without
    threads."""
    if connects is None:
        return none
    if not threaded[m]:
        return none
    return connects[connect_starts[m]:connect_starts[m + 1]]


@njit(cache=True, error_model="numpy")
def _table(stations, elevations, mannings_n, center, left_bank, right_bank, levels, k_decay, shallow_factor,
           deep_factor, connect=None):
    """Area, wetted perimeter, top width, conveyance and velocity-head coefficient at each level: a row of each, in one
    array, which Python takes apart into its rows without a new array for each (HydraulicTable)."""
    m = levels.size
    out = np.empty((5, m))
    area, perimeter, width, conveyance, alpha = out[0], out[1], out[2], out[3], out[4]
    ascending = True
    for i in range(1, m):
        ascending = ascending and levels[i] > levels[i - 1]

    if ascending:
        # All at once, which gives the same numbers in half the time
        rows = section_hydraulics_at(stations, elevations, mannings_n, center, left_bank, right_bank, levels, k_decay,
                                     shallow_factor, deep_factor, connect)
        for i in range(m):
            area[i], perimeter[i], width[i], conveyance[i] = rows[i, 0], rows[i, 1], rows[i, 2], rows[i, 3]
            alpha[i] = _alpha(rows[i, 0], rows[i, 3], rows[i, 4], rows[i, 5])

        return out

    for i in range(m):
        a, p, t, k, a_channel, k_channel = section_hydraulics(stations, elevations, mannings_n, center, left_bank,
                                                              right_bank, levels[i], k_decay, shallow_factor,
                                                              deep_factor, connect)
        area[i], perimeter[i], width[i], conveyance[i] = a, p, t, k
        alpha[i] = _alpha(a, k, a_channel, k_channel)

    return out


class HydraulicTable:
    """A cross section's area, top width, wetted perimeter, conveyance and velocity-head coefficient at LEVELS water
    surfaces, from just above its bed to `top` and some way beyond: a metre for each two metres of depth, and at
    least three metres."""

    def __init__(self, xs: XSection, top: float, roughness: DepthRoughness | None = None):
        profile = hydraulic_profile(xs)
        # The cross section as the compiled functions take it: its profile and banks, then the roughness parameters;
        # and its profile's connection levels, empty without threads
        self.section = (*profile, *_banks(xs))
        connect = hydraulic_connect(xs, profile)
        self.connect = _NO_CONNECT if connect is None else connect
        self.parameters = _parameters(roughness)
        self.bed = float(profile.elevations[profile.center])
        self.levels = _table_levels(np.array([self.bed]), np.array([top], dtype=np.float64))[0]
        area, self.perimeter, self.width, self.conveyance, self.alpha = _table(*self.section, self.levels,
                                                                               *self.parameters, self.connect)
        self.area = np.maximum(area, 1e-9)

    def filled(self) -> np.ndarray:
        """The table's rows and whether they're in order, as _fill keeps them: all of them."""
        return np.array([self.levels.size, _ordered(self.levels, self.alpha, self.area)], dtype=np.int64)

    def state(self, wse: float) -> tuple[float, float, float]:
        """The area, conveyance and velocity-head coefficient at a water surface, worked out exactly."""
        return _hydraulics(*self.section, float(wse), *self.parameters, self.connect)[:3]

    def normal(self, q: float, slope: float, slope_factor: float = 1.0) -> float:
        """The lowest water surface carrying q by Manning's equation, or the top level if none does."""
        discharges = self.conveyance * math.sqrt(max(slope, 0.0)) * slope_factor
        above = np.flatnonzero(discharges >= q)
        if above.size == 0:
            return float(self.levels[-1])
        
        i = int(above[0])
        if i == 0:
            return float(self.levels[0])
        
        share = (q - discharges[i - 1]) / (discharges[i] - discharges[i - 1])
        return float(self.levels[i - 1] + share * (self.levels[i] - self.levels[i - 1]))

    def specific_energy(self, q: float) -> np.ndarray:
        """The water surface plus the velocity head at each level, carrying q."""
        return self.levels + self.alpha * (q / self.area) ** 2 / (2.0 * G)

    def critical(self, q: float) -> float:
        """The water surface of least energy for q: critical depth."""
        return float(_critical(self.levels, self.alpha, self.area, float(q)))


def velocity_head(table: HydraulicTable, wse: float, q: float) -> float:
    """The velocity head, a V^2 / 2g, of q at a water surface, worked out exactly."""
    area, _, alpha = table.state(wse)
    return float(_velocity_head(alpha, area, float(q)))


def step_up(down: HydraulicTable, wse_down: float, q_down: float, up: HydraulicTable, q_up: float, length: float,
            slope_factor: float = 1.0, floor: float = -math.inf, eddy_head: float | None = None,
            eddy_steps: int = 1) -> tuple[float, bool]:
    """The water surface at the cross section `up`, `length` metres upstream of `down`, by the energy equation (see
    the notes above), and whether it is critical depth for want of a subcritical root. up's table brackets the root,
    and the exact hydraulics then find it.

    The water surface is the lowest root at or above floor (the cross section's water at a smaller flow), or floor
    itself if the energy there is already enough: a compound channel can have more than one root, and the lowest can
    otherwise drop as the flow rises.

    The eddy loss is C |h_up - eddy_head| / eddy_steps: with eddy_head the velocity head eddy_steps cross sections
    downstream, the step's share of the change over them (see apply_standard_step). By default, the change from down
    alone, as the energy equation above has it. Where the water speeds up going downstream, h_up is the velocity head
    without the loss (see the notes above)."""
    area_d, conveyance_d, alpha_d = down.state(wse_down)
    head_d = _velocity_head(alpha_d, area_d, float(q_down))
    if eddy_head is None:
        eddy_head, eddy_steps = head_d, 1

    unknown = (math.nan,) * 5
    wse, critical, _, _, _ = _step_up(up.levels, up.alpha, up.area, up.conveyance, *up.section, *up.parameters,
                                      float(q_up), float(length), float(slope_factor), float(floor), unknown,
                                      float(wse_down), float(q_down), down.critical(q_down), conveyance_d, head_d,
                                      float(eddy_head), float(max(int(eddy_steps), 1)), up.filled(), up.connect)
    return float(wse), bool(critical)


class StepSummary(NamedTuple):
    """What apply_standard_step did: the cells it rewrote, how many steps it took and went critical, and how many
    water surfaces (a cell at a flow) it held at the baseflow level. critical_at and held_at give the last two for
    each cell, in the order of the sections it was given."""
    cells: int
    steps: int
    critical: int
    held: int = 0
    given: int = 0  # outlets started from the water surfaces given for them (outlet_wse)
    at_sea: int = 0  # and those started from the sea's level (mouths)
    critical_at: np.ndarray | None = None
    held_at: np.ndarray | None = None


def flows_for(max_flow: float, baseflow: float, increments: int) -> np.ndarray:
    """A cell's N flows, in order, the last its maximum flow (see the notes above): (j / (N - 1))^FLOW_POWER of its
    maximum flow, j = 1 to N - 1, and its baseflow, however small. Without a baseflow below the maximum flow (or with a
    single flow), the N flows are all shares, (j / N)^FLOW_POWER."""
    n = max(int(increments), 0)
    node = baseflow
    inserted = n > 1 and 0.0 < node < max_flow
    shares = n - 1 if inserted else n
    flows = max_flow * (np.arange(1, shares + 1) / max(shares, 1)) ** FLOW_POWER
    if inserted:
        flows = np.insert(flows, int(np.searchsorted(flows, node)), node)

    return flows


def flows_for_cells(max_flow: np.ndarray, baseflow: np.ndarray, increments: int) -> np.ndarray:
    """flows_for of each cell, a row each, all at once: the same numbers (each the same shares, worked out once, times
    the cell's maximum flow, with its baseflow node put in among them), without a few small arrays for every cell."""
    max_flow = np.asarray(max_flow, dtype=np.float64)
    baseflow = np.asarray(baseflow, dtype=np.float64)
    n = max(int(increments), 0)
    flows = np.empty((max_flow.size, n))
    if n == 0 or max_flow.size == 0:
        return flows

    node = baseflow
    inserted = (n > 1) & (node > 0.0) & (node < max_flow)
    plain = ~inserted
    flows[plain] = max_flow[plain, None] * ((np.arange(1, n + 1) / n) ** FLOW_POWER)
    if inserted.any():
        shares = max_flow[inserted, None] * ((np.arange(1, n) / (n - 1)) ** FLOW_POWER)
        nodes = node[inserted, None]
        # np.searchsorted's place for each node among its row's shares, which rise
        at = (shares < nodes).sum(axis=1, keepdims=True)
        j = np.arange(n)
        taken = np.take_along_axis(shares, np.minimum(j - (j > at), n - 2), axis=1)
        flows[inserted] = np.where(j == at, nodes, taken)

    return flows


def apply_standard_step(network: nx.DiGraph, rows: np.ndarray, cols: np.ndarray, reaches: np.ndarray, sections: list,
                        slopes: np.ndarray, max_flow: np.ndarray, baseflow: np.ndarray, curves: RatingCurves,
                        dx: float, dy: float, *, roughness: DepthRoughness | None = None,
                        slope_factor: float = 1.0, eddy_length: float = EDDY_LENGTH, stream_cells=None, outlets=None,
                        left_out=None,
                        elevations: np.ndarray | None = None,
                        baseflow_levels: np.ndarray | None = None,
                        ensure_level: Callable[[int, float], bool] | None = None,
                        outlet_wse: dict | None = None,
                        mouths: dict[int, tuple[int, int]] | None = None, sea_level: float | None = None,
                        reach_done: Callable[[np.ndarray], None] | None = None) -> StepSummary:
    """Rewrite the rating curves of the cells that have them (see the notes above), in place.

    `rows`, `cols` and `reaches` are each cell's stream cell and reach, and `sections` its cross section (anything with an
    `xs` and a `usable` flag, or None). `network` runs from each reach to the one downstream (reach_network), and must
    hold every reach with a rated cell. `eddy_length` is how far downstream the eddy loss looks (see the notes above);
    0 charges each step the change from the cross section below alone. `baseflow_levels` is each cell's baseflow
    level, the water surface its channel was carved to carry its baseflow at, or NaN (and None) for none: at every
    flow up to its baseflow, its water is held at most there.

    A reach whose neighbours have no rated cells is ordered by their cells on the stream raster (`stream_cells`, each
    reach's rows and columns), or by the cell where its line ends (`outlets`, each reach's (row, col)), and failing
    both with its higher end upstream, by `elevations` (each cell's stream cell's, NaN for none) or else its cross
    sections' beds (see order_reach). `left_out` holds the cells of each reach that lie in a larger river and so have no
    cross section (arc.bathymetry.larger_rivers): they keep their place in the order, and past a reach with no cross
    section left, those above it flow into the reach below it.

    `outlet_wse` gives the water surfaces to start some outlets from instead of normal depth, as a neighbouring tile's
    rating curves do where the reach leaves this one: by reach, a list of points (row, col, flows, wse), each a place
    on the raster (rows and columns, fractional) and its water surface at increasing flows. An outlet takes the point
    nearest its last cross section, if one is within OUTLET_REACH cells, or past its end and so near that its slope falls
    no more than OUTLET_FALL metres on the way (_given_wse): its water at the flows within the point's, and beyond them normal depth as far above or below as at the nearest of those.

    `mouths` gives the outlets that end at the sea, and the cell (row, col) where each one's line does: they start from
    `sea_level` at every flow, or critical depth where that is higher, rather than from normal depth or outlet_wse. One
    whose last cross section is more than OUTLET_REACH cells short of that cell starts from normal depth, no higher than
    the sea risen by its slope over the rest, and no lower than the sea.

    `ensure_level(k, level)`, if given, makes cell k's cross section reach above the water surface level on both sides
    (a trimmed one, see arc.pipeline), and says whether it changed it. It is asked for the level each table is worked
    out up to before the march, and for the highest water surface the march worked each cross section out at after it,
    which is marched again if any changed; not where the cross section's profile rises above the level already.

    `reach_done(ks)`, if given, is called with each reach's cells once their curves are rewritten, before the next
    reach is stepped; nothing after reads them or their cross sections.
    """
    slope_factor = _check_slope_factor(slope_factor)
    increments = curves.number_of_increments
    rated = [k for k, section in enumerate(sections)
             if section is not None and section.usable and increments and np.isfinite(curves.increments[k, -1, Q])]
    by_reach: dict[int, list[int]] = {}
    for k in rated:
        by_reach.setdefault(int(reaches[k]), []).append(k)

    missing = sorted(reach for reach in by_reach if reach not in network)
    if missing:
        raise ValueError("These reaches have rating curves but aren't in the stream network: "
                         + ", ".join(map(str, missing[:10])) + ("..." if len(missing) > 10 else "") + ".")
    
    try:
        downstream_first = [reach for reach in nx.topological_sort(network) if reach in by_reach][::-1]
    except nx.NetworkXUnfeasible:
        raise ValueError("The stream network has a loop, so it has no outlet to start the standard step from.") from None

    # The network the water is marched up: without the reaches that lie in a larger river all along
    have = {int(reaches[k]) for k, section in enumerate(sections) if section is not None} if left_out else set()
    linked = without_reaches(network, sorted(set(left_out) - have)) if left_out else network
    cells = {reach: (np.asarray(rows)[ks].astype(np.int64), np.asarray(cols)[ks].astype(np.int64)) for reach, ks in by_reach.items()}
    # A cell with a cross section but no rating curve keeps its place in its reach's order (at the end of its list here).
    # Where the stream bends back on itself, the gap without it is jumped to the nearest cell left, which can be round
    # the bend, and the cells between are taken out of order.
    placed = {reach: list(ks) for reach, ks in by_reach.items()}
    for k in np.setdiff1d(np.arange(len(sections)), rated):
        if sections[k] is not None and int(reaches[k]) in placed:
            placed[int(reaches[k])].append(int(k))
    on_line = {reach: (np.asarray(rows)[ks].astype(np.int64), np.asarray(cols)[ks].astype(np.int64))
               for reach, ks in placed.items()}
    upstream_wse: dict[int, np.ndarray] = {}  # each reach's first cell's water surface at each of its flows
    upstream_shares: dict[int, np.ndarray] = {}  # and those flows as shares of its maximum flow
    first_cell: dict[int, tuple[int, int]] = {}  # and that cell
    worked_out: dict[int, tuple] = {}  # each reach's cells, and their water surfaces and shares, for those above it
    levels_all = np.full(len(sections), math.nan) if baseflow_levels is None else np.asarray(baseflow_levels, dtype=np.float64)
    steps = given = at_sea = 0
    critical_at, held_at = np.zeros(len(sections), np.int64), np.zeros(len(sections), np.int64)
    for reach in downstream_first:
        ks = np.array(by_reach[reach])
        heights = np.asarray(elevations, dtype=np.float64)[placed[reach]] if elevations is not None else \
            np.array([float(sections[k].xs.elevations[sections[k].xs.elevations.size // 2]) for k in placed[reach]])
        order, stations = order_reach(network, reach, *on_line[reach], dx, dy, on_line, heights,
                                      stream_cells=stream_cells, outlets=outlets, left_out=left_out)
        has_curve = order < ks.size
        order, stations = order[has_curve], np.asarray(stations, dtype=np.float64)[has_curve]
        ks, stations = ks[order], stations - stations[0]
        tops = np.nanmax(curves.increments[ks, :, WSE], axis=1)
        crosses = _ReachSections([sections[k].xs for k in ks], ks, ensure_level)
        table_levels = _table_levels(crosses.beds, tops)
        # How far up each table is worked out to begin with, past its cross section's own rating curve
        filled = np.minimum((table_levels <= tops[:, None]).sum(axis=1) + FILLED_AHEAD // 2, LEVELS)
        crosses.reach_above(table_levels[np.arange(ks.size), filled - 1])
        flows = flows_for_cells(np.asarray(max_flow, dtype=np.float64)[ks],
                                np.asarray(baseflow, dtype=np.float64)[ks], increments)
        shares = flows / np.asarray(max_flow, dtype=np.float64)[ks, None]
        # Each cell's level and the flows it holds the water at most at it: those up to its baseflow
        levels = levels_all[ks]
        holds = (flows <= np.asarray(baseflow, dtype=np.float64)[ks, None]) & np.isfinite(levels)[:, None]
        below, cap = _reach_below(linked, reach, upstream_wse), np.full(increments, math.inf)
        if below is not None:
            # The water below at the shares of its maximum flow that the last cell's flows are of its own
            shares_below, wse_below = _where_it_joins(worked_out[below], int(rows[ks[-1]]), int(cols[ks[-1]]), dx, dy) \
                if linked.has_edge(reach, below) else (upstream_shares[below], upstream_wse[below])
            water_below = np.interp(shares[-1], shares_below, wse_below)
        if below is not None and not linked.has_edge(reach, below):
            # Past reaches without rated cells: an outlet, its water no higher than the water below risen by the slope
            row, col = first_cell[below]
            gap = math.hypot((int(rows[ks[-1]]) - row) * dy, (int(cols[ks[-1]]) - col) * dx)
            cap = water_below + float(np.median(np.asarray(slopes)[ks])) * gap
            below = None

        if below is not None:
            start = water_below
        elif mouths and reach in mouths:
            row, col = mouths[reach]
            gap = math.hypot((int(rows[ks[-1]]) - row) * dy, (int(cols[ks[-1]]) - col) * dx) - OUTLET_REACH * max(dx, dy)
            start = np.full(increments, float(sea_level))
            if gap > 0.0:
                # Some way up from it: at normal depth, no higher than the sea risen by the slope, and no lower than it
                risen = sea_level + float(np.median(np.asarray(slopes)[ks])) * gap
                start = np.array([max(sea_level, _outlet_wse(crosses, float(tops[-1]), q, float(slopes[ks[-1]]),
                                                             roughness, slope_factor, risen)) for q in flows[-1]])
            at_sea += 1
        else:
            start = np.array([_outlet_wse(crosses, float(tops[-1]), flows[-1, j], float(slopes[ks[-1]]),
                                          roughness, slope_factor, cap[j]) for j in range(increments)])
            if outlet_wse and reach in outlet_wse:
                wse_given = _given_wse(outlet_wse[reach], float(rows[ks[-1]]), float(cols[ks[-1]]), flows[-1], dx, dy,
                                       float(slopes[ks[-1]]), cells[reach])
                inside = np.flatnonzero(np.isfinite(wse_given))
                if inside.size:
                    # The given water, and beyond its flows, normal depth as far above or below as at the nearest
                    start = start + np.interp(np.arange(increments), inside, (wse_given - start)[inside])
                    given += 1
            
        far = _eddy_ends(stations, eddy_length)
        out = curves.increments[ks]
        parameters = _parameters(roughness)
        while True:
            tables = _started_tables(table_levels, filled, *crosses.packed, *parameters, *crosses.connects)
            wse, reach_steps, reach_critical, reach_held, highest = _march(
                table_levels, *tables[:3], *crosses.packed, *parameters, flows, start, holds, levels,
                np.abs(np.diff(stations)), far, slope_factor, out, *crosses.connects, tables[3])
            # If the march worked a cross section out above where it reached, again, with it reaching further
            if not crosses.reach_above(highest):
                break

        steps += reach_steps
        critical_at[ks], held_at[ks] = reach_critical, reach_held
        upstream_wse[reach], upstream_shares[reach] = wse[0], shares[0]
        first_cell[reach] = (int(rows[ks[0]]), int(cols[ks[0]]))
        if linked.in_degree(reach):
            worked_out[reach] = cells[reach][0][order], cells[reach][1][order], np.array(wse), shares
        curves.increments[ks] = out
        if reach_done is not None:
            reach_done(ks)

    return StepSummary(len(rated), steps, int(critical_at.sum()), int(held_at.sum()), given, at_sea, critical_at, held_at)


def _where_it_joins(below: tuple, row: int, col: int, dx: float, dy: float) -> tuple[np.ndarray, np.ndarray]:
    """The shares and water surfaces of the cell of the reach below that a reach whose last cell is at (row, col) meets:
    its first, unless the reach joins it partway down, more than OUTLET_REACH cells nearer another of its cells."""
    rows, cols, wse, shares = below
    away = np.hypot((rows - row) * dy, (cols - col) * dx)
    j = int(np.argmin(away))
    if not away[j] + OUTLET_REACH * max(dx, dy) < away[0]:
        j = 0
    return shares[j], wse[j]


def _given_wse(points: list, row: float, col: float, flows: np.ndarray, dx: float, dy: float,
               slope: float = math.inf, cells: tuple[np.ndarray, np.ndarray] | None = None) -> np.ndarray:
    """The water surface at each flow given for an outlet whose last cross section is at (row, col): that of the point
    nearest it, if one is within OUTLET_REACH cells, interpolated by flow at the flows within the point's, NaN at the
    others (and at all, without a point near enough). A large river's last cross sections that the raster's edge
    doesn't cut off can be further than that from the neighbour's, so with its slope, a point is also near enough if
    the slope falls no more than OUTLET_FALL metres over the distance, unless it is OUTLET_REACH cells nearer another of
    the reach's cross sections (`cells`, their rows and columns): that one is where the reach comes in from the
    neighbour, whose water there may be far above where it ends, on the level floor of a closed basin."""
    reach_m = OUTLET_REACH * max(dx, dy)
    nearest, best = None, math.inf
    for point in points:
        distance = math.hypot((point[0] - row) * dy, (point[1] - col) * dx)
        if distance > best or (distance > reach_m and not distance * slope <= OUTLET_FALL):
            continue

        if distance > reach_m and cells is not None and \
                float(np.hypot((cells[0] - point[0]) * dy, (cells[1] - point[1]) * dx).min()) + reach_m < distance:
            continue

        nearest, best = point, distance

    out = np.full(flows.size, math.nan)
    if nearest is not None:
        q, w = nearest[2], nearest[3]
        inside = (flows >= q[0]) & (flows <= q[-1])
        out[inside] = np.interp(flows[inside], q, w)
        
    return out


def _outlet_wse(crosses: _ReachSections, top: float, q: float, slope: float, roughness: DepthRoughness | None,
                slope_factor: float, cap: float) -> float:
    """An outlet's water surface at a flow, before the checks: the normal depth of its reach's last cross section, by its
    table (up from its rating curve's top) where wse_for_discharge has none, and no higher than cap."""
    xs = crosses.sections[-1]
    wse = wse_for_discharge(xs, q, slope, roughness=roughness, slope_factor=slope_factor)
    if not math.isfinite(wse):
        levels = _table_levels(crosses.beds[-1:], np.array([top]))[0]
        if crosses.ensure_level is not None and crosses.ensure_level(int(crosses.ks[-1]), float(levels[-1])):
            crosses.pack()
        wse = HydraulicTable(xs, top, roughness).normal(q, slope, slope_factor)

    return min(wse, cap)


class _ReachSections:
    """A reach's cross sections, in order downstream, as _march takes them (packed and connects), packed again when one
    has to reach higher (ensure_level: see apply_standard_step)."""

    def __init__(self, sections: list[XSection], ks: np.ndarray, ensure_level: Callable[[int, float], bool] | None):
        self.sections, self.ks, self.ensure_level = sections, ks, ensure_level
        self.pack()
        _, elevations, _, starts, centers, _, _ = self.packed
        self.beds = elevations[starts[:-1] + centers]

    def pack(self) -> None:
        profiles = [hydraulic_profile(xs) for xs in self.sections]
        self.packed = _packed_sections([(*profile, *_banks(xs)) for profile, xs in zip(profiles, self.sections)])
        connects = [None if xs.threads is None else hydraulic_connect(xs, profile)
                    for profile, xs in zip(profiles, self.sections)]
        self.connects = _packed_connect_levels([_NO_CONNECT if connect is None else connect for connect in connects])

    def reach_above(self, levels: np.ndarray) -> bool:
        """Make each cross section reach above its water surface of levels on both sides, and say whether any grew.
        Those that rise above it as they are need no asking, but for those with threads, whose water spreads from
        them too."""
        if self.ensure_level is None:
            return False

        _, elevations, _, starts, centers, _, _ = self.packed
        ask = ~_rise_above(elevations, starts, centers, levels)
        if self.connects[2] is not None:
            ask |= self.connects[2]
        grew = [self.ensure_level(int(self.ks[m]), float(levels[m])) for m in np.flatnonzero(ask)]
        if any(grew):
            self.pack()
            return True
        return False


@njit(cache=True, error_model="numpy")
def _rise_above(elevations, starts, centers, levels):
    """Whether each profile (from starts[m] to starts[m + 1]) has a vertex above levels[m] on both sides of its
    centre."""
    out = np.zeros(levels.size, np.bool_)
    for m in range(levels.size):
        center = starts[m] + centers[m]
        j = center - 1
        while j >= starts[m] and not elevations[j] > levels[m]:
            j -= 1
        if j < starts[m]:
            continue

        j = center + 1
        while j < starts[m + 1] and not elevations[j] > levels[m]:
            j += 1
        out[m] = j < starts[m + 1]

    return out


def _table_levels(beds: np.ndarray, tops: np.ndarray) -> np.ndarray:
    """The levels of tables with these beds, up from these tops: a row for each, as HydraulicTable has them."""
    span = np.maximum(tops - beds, 0.5)
    stop = span + np.maximum(3.0, 0.5 * span)
    # same as np.linspace(0.005, stop, LEVELS), without its overhead
    heights = _LEVEL_STEPS * ((stop - 0.005) / (LEVELS - 1))[:, None]
    heights += 0.005
    heights[:, -1] = stop
    return beds[:, None] + heights


@njit(cache=True, error_model="numpy")
def _started_tables(levels, counts, stations, elevations, mannings_n, starts, centers, left_banks, right_banks, k_decay,
                    shallow_factor, deep_factor, connects, connect_starts, threaded):
    """A reach's tables (alpha, area and conveyance, a row each) worked out up to their counts'th levels, and how far
    that is and whether each is in order, as _march takes them (_fill)."""
    alpha, area, conveyance = np.empty(levels.shape), np.empty(levels.shape), np.empty(levels.shape)
    filled = np.empty((counts.size, 2), np.int64)
    no_connect = np.empty(0)
    for m in range(counts.size):
        a, b = starts[m], starts[m + 1]
        filled[m, 0], filled[m, 1] = 0, 1
        _fill(levels[m], alpha[m], area[m], conveyance[m], filled[m], counts[m], stations[a:b], elevations[a:b],
              mannings_n[a:b], centers[m], left_banks[m], right_banks[m], k_decay, shallow_factor, deep_factor,
              _connect_of(connects, connect_starts, threaded, m, no_connect))

    return alpha, area, conveyance, filled


def _packed(tables: list[HydraulicTable]) -> tuple:
    """A reach's tables and cross sections as _march takes them: the tables' levels, alpha, area and conveyance, a row
    for each, then the cross sections (_packed_sections)."""
    return (np.array([table.levels for table in tables]), np.array([table.alpha for table in tables]),
            np.array([table.area for table in tables]), np.array([table.conveyance for table in tables]),
            *_packed_sections([table.section for table in tables]))


def _packed_sections(sections: list[tuple]) -> tuple:
    """Cross sections (each its profile and banks, HydraulicTable.section) as _march takes them: the profiles' stations,
    elevations and Manning's n end to end, where each starts, and each one's centre and banks."""
    starts = np.zeros(len(sections) + 1, dtype=np.int64)
    np.cumsum([section[0].size for section in sections], out=starts[1:])
    return (*(np.concatenate([section[i] for section in sections]).astype(np.float64, copy=False) for i in range(3)),
            starts, np.array([section[3] for section in sections], dtype=np.int64),
            np.array([section[4] for section in sections], dtype=np.float64),
            np.array([section[5] for section in sections], dtype=np.float64))


def _packed_connect_levels(connects: list[np.ndarray]) -> tuple:
    """Cross sections' connection levels, empty for those without threads, as _march takes them: end to end, where
    each starts, and which have any; or None for each where none has threads, which _march then never looks for."""
    threaded = np.array([connect.size > 0 for connect in connects], dtype=np.bool_)
    if not threaded.any():
        return None, None, None

    starts = np.zeros(len(connects) + 1, dtype=np.int64)
    np.cumsum([connect.size for connect in connects], out=starts[1:])
    return (np.concatenate(connects).astype(np.float64, copy=False), starts, threaded)


def _reach_below(network: nx.DiGraph, reach: int, worked_out) -> int | None:
    """The nearest reach downstream whose water surfaces are worked out, past any that have no rated cells, or None
    for an outlet."""
    seen, queue = {reach}, deque(network.successors(reach))
    while queue:
        below = queue.popleft()
        if below in worked_out:
            return below
        
        if below not in seen:
            seen.add(below)
            queue.extend(network.successors(below))

    return None


@njit(cache=True, error_model="numpy")
def _eddy_ends(stations, eddy_length):
    """For each of a reach's cross sections, in order downstream, the first below it at least eddy_length metres
    away along the stream, or the reach's last; at least the next one."""
    size = stations.size
    ends = np.empty(size, dtype=np.int64)
    for m in range(size):
        i = min(m + 1, size - 1)
        while i < size - 1 and abs(stations[i] - stations[m]) < eddy_length:
            i += 1
        ends[m] = i
        
    return ends
