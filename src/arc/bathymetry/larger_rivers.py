"""Stream cells inside a larger river's channel, which get no cross section of their own.

A stream network's lines run on to the middle of the river they flow into, to show that they join it. Over that last
stretch a creek's stream cells lie in the river's water: a cross section there is the river's, not the creek's, and
its banks are the river's far shore. Carved for the creek's flow it spoiled the river's bed, and its width set the
creek's (see arc.bathymetry.smoothing). The water there is the river's, whose own cross sections have it.

So a stream cell has no cross section where it lies between the banks of a river with over LARGER times its flow, its
ground no more than ABOVE_BANK above the lower of them, and neither do the reach's cells from there down to its end
that are as low. At most one of the reaches meeting at a junction can carry half the flow below it or more, so the main
stem is never taken for a creek inside the river it becomes. A reach none of whose cells drains to a reach with cross
sections, an outlet, keeps all of its own, as its last one is where its water starts from.

The river's channel is the ground between its banks from each of its stream cells to the next, so that nothing is
missed where its cross sections fan out round a bend. A cross section beside a creek's mouth can run up the creek, with
its bank far up it; its channel goes no further to each side than the median over the reach's cross sections within
a channel width of it (own_channels), which a mouth narrower than the river can't move.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from numba import njit

from arc.xsection.stream_path import downstream_order, stream_row_starts

LARGER = 2.0  # how many times a reach's flow a river has to carry to be the larger river its cells lie in
ABOVE_BANK = 0.1  # metres: how far above the river's lower bank the ground of a cell in its channel can be


def own_channels(reaches, x, y, cos, sin, left, right) -> tuple[np.ndarray, np.ndarray]:
    """How far each cross section's own river reaches to its left and right, in metres: the medians of its reach's
    banks' distances (`left` and `right`, NaN for a cross section without banks) over the cross sections within the
    reach's median width of it, NaN where none has any. x and y are the centres, in metres, and cos and sin the cross
    sections' own directions, by which the neighbours' left and right are told apart."""
    reaches = np.asarray(reaches)
    order = np.argsort(reaches, kind="stable")
    starts = np.r_[np.flatnonzero(np.r_[True, np.diff(reaches[order]) != 0]), order.size].astype(np.int64)
    arrays = [np.asarray(a, dtype=np.float64)[order] for a in (x, y, cos, sin, left, right)]
    own = np.empty((2, order.size))
    own[:, order] = _own_channels(starts, *arrays)
    return own[0], own[1]


@njit(cache=True, error_model="numpy")
def _own_channels(starts, x, y, cos, sin, left, right):
    own = np.full((2, x.size), np.nan)
    for g in range(starts.size - 1):
        first, last = starts[g], starts[g + 1]
        widths = left[first:last] + right[first:last]
        widths = widths[~np.isnan(widths)]
        if widths.size == 0:
            continue

        window = np.median(widths)
        lefts, rights = np.empty(last - first), np.empty(last - first)
        for i in range(first, last):
            n = 0
            for j in range(first, last):
                if np.isnan(left[j] + right[j]) or (x[j] - x[i]) ** 2 + (y[j] - y[i]) ** 2 > window ** 2:
                    continue
                same = cos[i] * cos[j] + sin[i] * sin[j] >= 0.0
                lefts[n], rights[n] = (left[j], right[j]) if same else (right[j], left[j])
                n += 1

            if n:
                own[0, i], own[1, i] = np.median(lefts[:n]), np.median(rights[:n])

    return own


def inside_larger_rivers(rows, cols, reaches, x, y, cos, sin, left, right, ceilings, ground, flows,
                         network: nx.DiGraph, dx: float, dy: float) -> np.ndarray:
    """Which stream cells lie in a larger river's channel (see the notes above).

    Each stream cell has its row, column and reach, its cross section's centre (x and y, in metres) and direction, how
    far its channel goes to the left and right (own_channels, and no further than its own banks; NaN without banks),
    its ceiling (the highest ground in its channel), its ground's elevation and its flow. `network` runs from each
    reach to the one downstream.
    """
    rows, cols, reaches = (np.asarray(a, dtype=np.int64) for a in (rows, cols, reaches))
    order = np.lexsort((cols, rows))
    arrays = [np.asarray(a, dtype=np.float64)[order]
              for a in (x, y, cos, sin, left, right, ceilings, ground, flows)]
    starts = stream_row_starts(rows[order], int(rows.max(initial=-1)) + 1).astype(np.int64)
    levels = np.empty(rows.size)
    levels[order] = _river_ceilings(rows[order], cols[order], starts, *arrays, float(dx), float(dy))
    inside = np.isfinite(levels)
    ground = np.asarray(ground, dtype=np.float64)
    by_reach = {int(reach): np.flatnonzero(reaches == reach) for reach in np.unique(reaches[inside])}
    have = set(np.unique(reaches).tolist())
    for reach, ks in by_reach.items():
        below = [r for r in (network.successors(reach) if reach in network else ()) if r in have]
        if not below:
            inside[ks] = False  # an outlet
            continue

        # From the first cell inside down to its end, those as low
        at = np.flatnonzero(np.isin(reaches, below))
        path, _ = downstream_order(rows[ks], cols[ks], dx, dy, downstream_cells=(rows[at], cols[at]))
        path = ks[path]
        first = int(np.argmax(inside[path]))
        highest = np.maximum.accumulate(np.where(inside[path], levels[path], -np.inf)[first:])
        inside[path[first:]] |= ground[path[first:]] <= highest

    return inside


@njit(cache=True, error_model="numpy")
def _river_ceilings(rows, cols, starts, x, y, cos, sin, left, right, ceilings, ground, flows, dx, dy):
    """For each stream cell (in order of row and column, each row's from starts[row]), the ceiling of the largest river
    whose channel it lies in, or NaN for none: the channel from each stream cell to each of its eight neighbours whose
    flow is like its own, whichever reaches they're in."""
    found = np.full(rows.size, np.nan)
    largest = np.zeros(rows.size)
    for i in range(rows.size):
        if np.isnan(left[i] + right[i]):
            continue

        for row in range(rows[i], min(rows[i] + 2, starts.size - 1)):
            for j in range(max(starts[row], i + 1), starts[row + 1]):
                flow = min(flows[i], flows[j])
                if abs(cols[j] - cols[i]) > 1 or np.isnan(left[j] + right[j]) or \
                        max(flows[i], flows[j]) > LARGER * flow:
                    continue

                # The neighbour's cross section, turned round if need be to have its left on the same side
                side = 1.0 if cos[i] * cos[j] + sin[i] * sin[j] >= 0.0 else -1.0
                cos_j, sin_j = side * cos[j], side * sin[j]
                left_j, right_j = (left[j], right[j]) if side > 0.0 else (right[j], left[j])
                xs = (x[i] - left[i] * cos[i], x[i] + right[i] * cos[i], x[j] - left_j * cos_j, x[j] + right_j * cos_j)
                ys = (y[i] - left[i] * sin[i], y[i] + right[i] * sin[i], y[j] - left_j * sin_j, y[j] + right_j * sin_j)
                ceiling = max(ceilings[i], ceilings[j])
                low, high = np.floor(min(xs) / dx), np.ceil(max(xs) / dx)
                top, bottom = int(np.floor(min(ys) / dy)), int(np.ceil(max(ys) / dy))
                for r in range(max(top, 0), min(bottom + 1, starts.size - 1)):
                    k = starts[r] + np.searchsorted(cols[starts[r]:starts[r + 1]], low)
                    while k < starts[r + 1] and cols[k] <= high:
                        if flow > LARGER * flows[k] and flow > largest[k] and ground[k] <= ceiling:
                            px, py = cols[k] * dx, r * dy
                            # How far the cell is along the stream from each cross section's line, and across it
                            along_i = (py - y[i]) * cos[i] - (px - x[i]) * sin[i]
                            along_j = (py - y[j]) * cos_j - (px - x[j]) * sin_j
                            if along_i * along_j <= 0.0:
                                t = abs(along_i) / (abs(along_i) + abs(along_j)) if along_i != along_j else 0.0
                                across = (1.0 - t) * ((px - x[i]) * cos[i] + (py - y[i]) * sin[i]) + \
                                    t * ((px - x[j]) * cos_j + (py - y[j]) * sin_j)
                                if -((1.0 - t) * left[i] + t * left_j) <= across <= (1.0 - t) * right[i] + t * right_j:
                                    found[k], largest[k] = ceiling, flow
                        k += 1

    return found


def without_reaches(network: nx.DiGraph, reaches) -> nx.DiGraph:
    """The network with each of these reaches taken out, and those that flow into it flowing on into those below it."""
    network = network.copy()
    for reach in reaches:
        network.add_edges_from([(above, below) for above in list(network.predecessors(reach))
                                for below in list(network.successors(reach)) if above != below])
        network.remove_node(reach)

    return network
