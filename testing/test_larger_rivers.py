"""Stream cells inside a larger river's channel (arc.bathymetry.larger_rivers), and the bathymetry raster where rivers
of different sizes overlap.

The river is flat water 41 cells of 10 m across along a row, in four reaches, and a creek comes down a notch in the
plain beside it, its line running on over the water to the middle of the river, where its last two reaches meet.
"""
from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pytest
from osgeo import osr
from test_pipeline import write_inputs

from arc import pipeline
from arc.bathymetry import Burns
from arc.bathymetry.larger_rivers import inside_larger_rivers, own_channels, without_reaches
from arc.bathymetry.smoothing import order_reach
from arc.config import Configs
from arc.outputs.decisions import QA, decision_log_dataframe
from arc.outputs.rating_curves import WSE

ROWS, COLS, RIVER, JUNCTION, HALF = 170, 300, 50, 150, 20
SHORE = RIVER + HALF  # the last row of the river's water


def write_river_and_creek(folder: Path, creek: str = "one reach", **extra) -> Configs:
    """creek: "none", "one reach" (13), or "two reaches", the lower of which (13) is all in the river's water and the
    upper (14) all on land."""
    rows, cols = np.mgrid[0:ROWS, 0:COLS]
    out = np.abs(rows - RIVER) - HALF  # cells from the water's edge
    level = 100.0 - 0.001 * cols
    dem = level + np.where(out <= 0, 0.0, np.minimum(out, 5) + 0.02 * np.maximum(out - 5, 0))
    notch = (rows > SHORE) & (np.abs(cols - JUNCTION) <= 1)
    dem[notch] = (level + 0.02 * out)[notch] + np.where(cols == JUNCTION, 0.0, 0.5)[notch]
    streams = np.zeros((ROWS, COLS), dtype=np.int32)
    streams[RIVER, 10:50], streams[RIVER, 50:100], streams[RIVER, 100:JUNCTION], streams[RIVER, JUNCTION:290] = 9, 10, 11, 12
    # More reaches than the creek has, which make it the main stem
    reaches = {reach: {"start": (RIVER, start), "end": (RIVER, end - 1), "downstream": reach + 1, "baseflow": 300.0,
                       "q_max": 3000.0} for reach, start, end in ((9, 10, 50), (10, 50, 100), (11, 100, JUNCTION))}
    reaches = {**reaches,
               12: {"start": (RIVER, JUNCTION), "end": (RIVER, 289), "downstream": -1, "baseflow": 301.0, "q_max": 3010.0}}
    if creek != "none":
        streams[RIVER + 1:160, JUNCTION] = 13
        reaches[13] = {"start": (159, JUNCTION), "end": (RIVER + 1, JUNCTION), "downstream": 12, "baseflow": 1.0, "q_max": 20.0}
    if creek == "two reaches":
        streams[SHORE + 1:160, JUNCTION] = 14
        reaches[14] = {**reaches[13], "end": (SHORE + 1, JUNCTION), "downstream": 13}
        reaches[13]["start"] = (SHORE, JUNCTION)
    srs = osr.SpatialReference()
    srs.ImportFromEPSG(32616)
    inputs = write_inputs(folder, dem, streams, srs, (500000.0, 10.0, 0.0, 3800000.0, 0.0, -10.0), reaches)
    return Configs.from_mapping({**inputs, "BATHY_Out_File": str(folder / "bathy.tif"), "Standard_Step": True, **extra})


def reach_cells(results, reach: int) -> np.ndarray:
    return np.flatnonzero(results.cells.reaches == reach)


@pytest.mark.parametrize("use_banks", [False, True])
def test_a_creek_has_no_cross_sections_in_the_river_it_flows_into(tmp_path: Path, use_banks: bool) -> None:
    """Its cells in the river's water have none, flagged so, and the rest have theirs, as wide as the creek. With
    Bathy_Use_Banks the river's channel goes up to its bank tops, 5 cells beyond the water."""
    results = pipeline.run(write_river_and_creek(tmp_path, Bathy_Use_Banks=use_banks), quiet=True)
    creek = reach_cells(results, 13)
    edge = SHORE + 5 if use_banks else SHORE
    wet = results.cells.rows[creek] <= edge
    assert wet.sum() == edge - RIVER
    assert [results.sections[k] is None for k in creek] == wet.tolist()
    assert all(results.sections[k] is not None for reach in (9, 10, 11, 12) for k in reach_cells(results, reach))
    assert max(s.carve_banks.top_width for k in creek if (s := results.sections[k]) is not None) <= 40.0
    log = decision_log_dataframe(results).iloc[creek[wet]]
    flags = log.QA_Flag.to_numpy()
    assert (flags & int(QA.IN_LARGER_RIVER) > 0).all() and not (flags & int(QA.NO_CROSS_SECTION) > 0).any()
    assert set(log.Rating_Curve) == {"in_larger_river"}


@pytest.mark.parametrize("creek", ["one reach", "two reaches"])
def test_a_creek_leaves_the_river_s_bed_as_it_is_without_it(tmp_path: Path, creek: str) -> None:
    alone = pipeline.run(write_river_and_creek(tmp_path / "alone", "none"), quiet=True).bathymetry
    both = pipeline.run(write_river_and_creek(tmp_path / "both", creek), quiet=True).bathymetry
    water = np.s_[RIVER - HALF:SHORE, 20:280]
    assert np.isfinite(alone[water]).all()
    np.testing.assert_array_equal(both[water], alone[water])


def test_past_a_reach_all_in_the_river_the_creek_starts_from_the_river_s_water(tmp_path: Path) -> None:
    """The river's water backs up the creek above as it does where the creek is one reach."""
    one = pipeline.run(write_river_and_creek(tmp_path / "one"), quiet=True)
    two = pipeline.run(write_river_and_creek(tmp_path / "two", "two reaches"), quiet=True)
    assert all(two.sections[k] is None for k in reach_cells(two, 13))
    on_land = [k for k in reach_cells(one, 13) if one.sections[k] is not None]
    np.testing.assert_allclose(two.curves.increments[reach_cells(two, 14)][:, :, WSE],
                               one.curves.increments[on_land][:, :, WSE], atol=0.005)
    river = two.curves.increments[reach_cells(two, 12)[0], -1, WSE]
    mouth = min(reach_cells(two, 14), key=lambda k: two.cells.rows[k])
    assert two.curves.increments[mouth, -1, WSE] >= river - 0.01


@pytest.mark.parametrize("use_banks", [False, True])
def test_cells_left_out_lie_within_the_width_the_larger_river_is_carved_to(tmp_path: Path, use_banks: bool) -> None:
    """At a real site, whose bank tops as found can run hundreds of metres over the floodplain (Bathy_Use_Banks)."""
    from test_decisions import site_inputs
    results = pipeline.run(Configs.from_mapping({**site_inputs(tmp_path), "Bathy_Use_Banks": use_banks}), quiet=True)
    cells, dx, dy = results.cells, 25.7, 30.8
    for k in np.flatnonzero(results.in_larger_river):
        river = [i for i, s in enumerate(results.sections)
                 if s is not None and results.max_flow[i] > 2 * results.max_flow[k]]
        away = np.hypot((cells.cols[river] - cells.cols[k]) * dx, (cells.rows[river] - cells.rows[k]) * dy)
        reach = np.array([max(results.sections[i].carve_banks[1:3]) for i in river])
        assert (away <= reach + 2 * dy).any()


def test_without_the_stream_network_every_cell_keeps_its_cross_section(tmp_path: Path) -> None:
    configs = write_river_and_creek(tmp_path, Standard_Step=False, BATHY_Out_File=None, reach_id=None,
                                    downstream_reach_id=None)
    results = pipeline.run(configs, quiet=True)
    assert results.in_larger_river is None and all(s is not None for s in results.sections)


# --- The steps ----------------------------------------------------------------------------------------------------


def joined(flow: float = 1.0, ground: float = 0.0, outlet: bool = False) -> np.ndarray:
    """Which cells of a reach (2) are inside a river (1) along row 20, 5 cells to either bank, as it runs down column
    30 from row 5 to it. The river carries 10."""
    rows = np.r_[np.full(61, 20), np.arange(5, 20)]
    cols = np.r_[np.arange(61), np.full(15, 30)]
    reaches = np.r_[np.full(61, 1), np.full(15, 2)]
    river = reaches == 1
    cos, sin = np.where(river, 0.0, 1.0), np.where(river, 1.0, 0.0)
    bank = np.where(river, 5.0, 0.5)
    network = nx.DiGraph([(1, 3)] if outlet else [(2, 1)])
    network.add_node(2)
    inside = inside_larger_rivers(rows, cols, reaches, cols * 1.0, rows * 1.0, cos, sin, bank, bank,
                                  np.full(76, 1.0), np.where(river, 0.0, ground), np.where(river, 10.0, flow), network,
                                  1.0, 1.0)
    assert not inside[river].any()
    return rows[inside]


def test_cells_between_a_larger_river_s_banks_are_inside_it() -> None:
    assert joined().tolist() == [15, 16, 17, 18, 19]
    assert joined(flow=4.9).size == 5


def test_a_river_with_half_the_flow_or_ground_above_the_banks_isnt() -> None:
    assert joined(flow=5.0).size == 0
    assert joined(ground=1.1).size == 0


def test_an_outlet_keeps_its_cross_sections() -> None:
    assert joined(outlet=True).size == 0


def test_a_river_s_own_channel_doesnt_run_up_a_creek_s_mouth() -> None:
    """Three of a river's cross sections look 60 cells up a creek's mouth; its own channel stays 5 cells to that
    side, whichever way round each cross section is."""
    x = np.arange(41.0)
    left = np.where(np.abs(x - 20) <= 1, 60.0, 5.0)
    right = np.full(41, 6.0)
    turned = x % 2 == 1
    own = own_channels(np.ones(41), x, np.zeros(41), np.zeros(41), np.where(turned, -1.0, 1.0),
                       np.where(turned, right, left), np.where(turned, left, right))
    np.testing.assert_array_equal(np.where(turned, own[1], own[0]), 5.0)
    np.testing.assert_array_equal(np.where(turned, own[0], own[1]), 6.0)


def test_reaches_above_one_taken_out_flow_into_those_below() -> None:
    network = nx.DiGraph([(1, 2), (5, 2), (2, 3), (3, 4)])
    assert set(without_reaches(network, [2, 3]).edges) == {(1, 4), (5, 4)}
    assert network.number_of_nodes() == 5


def test_a_creek_keeps_its_order_when_its_lower_cells_are_left_out() -> None:
    """A creek that starts 3 cells from its river, swings away and comes back into it: without its cells in the river
    its upper end is the nearer to the river, which would turn it round."""
    rows = np.concatenate((np.arange(3, 13), np.full(30, 13), np.arange(12, 0, -1)))
    cols = np.concatenate((np.zeros(10), np.arange(1, 31), np.full(12, 31))).astype(int)
    river = np.zeros(60, dtype=int), np.arange(-10, 50)
    network = nx.DiGraph([(1, 2)])
    whole, stations = order_reach(network, 1, rows, cols, 30.0, 30.0, {1: (rows, cols), 2: river}, np.zeros(rows.size))
    assert whole.tolist() == list(range(rows.size))
    n = rows.size - 7  # its last 7 cells lie in the river, and the one above them is 8 cells from the river's line
    kept, inside = (rows[:n], cols[:n]), (rows[n:], cols[n:])
    cells = {1: kept, 2: river}
    turned, _ = order_reach(network, 1, *kept, 30.0, 30.0, cells, np.zeros(n))
    assert turned.tolist() == list(range(n))[::-1]
    order, along = order_reach(network, 1, *kept, 30.0, 30.0, cells, np.zeros(n), left_out={1: inside})
    assert order.tolist() == list(range(n))
    np.testing.assert_allclose(along, stations[:n])
    # A creek above one all in the river takes its order from that one's cells
    order, _ = order_reach(nx.DiGraph([(1, 3), (3, 2)]), 1, *kept, 30.0, 30.0, cells, np.zeros(n), left_out={3: inside})
    assert order.tolist() == list(range(n))


def burned(*sections) -> np.ndarray:
    """The raster of cross sections along one row of 9 cells: each one's centre, elevation, flow and own channel."""
    burns = Burns((1, 9))
    for centre, elevation, flow, own in sections:
        cols = np.arange(centre - 8, centre + 9)
        burns.add(np.zeros(17, int), cols, np.full(17, elevation), np.abs(cols - centre) <= 3, flow, own)
    return burns.burned().to_array()[0]


def test_a_cell_two_rivers_channels_share_is_the_larger_one_s() -> None:
    """Even at the smaller one's centre; rivers of like size still take their mean."""
    river, creek = (3, 90.0, 100.0, (3, 3)), (5, 98.0, 1.0, (3, 3))
    np.testing.assert_array_equal(burned(river, creek), [90.0] * 7 + [98.0, 98.0])
    np.testing.assert_array_equal(burned(creek, river), [90.0] * 7 + [98.0, 98.0])
    alike = burned(river, (5, 98.0, 60.0, (3, 3)))
    assert alike[4] == 94.0 and alike[5] == 98.0


def test_beyond_its_own_channel_a_river_leaves_a_creek_s_cells_alone() -> None:
    river, creek = (3, 90.0, 100.0, (3, 1)), (6, 98.0, 1.0, (1, 1))
    np.testing.assert_array_equal(burned(river, creek), [90.0] * 5 + [98.0] * 4)
