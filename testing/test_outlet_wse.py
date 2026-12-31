"""Outlet_WSE_File: the water surface the standard step starts outlets from, instead of normal depth."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import networkx as nx
import numpy as np
import pandas as pd
import pytest
import test_pipeline as channel
from osgeo import gdal
from test_pipeline import write_channel
from test_standard_step import normal_wse

from arc import pipeline
from arc.config import Configs
from arc.outputs.rating_curves import WSE, Q
from arc.standard_step import OUTLET_FALL, OUTLET_REACH, _given_wse, _where_it_joins

RAISED = 0.5  # metres the given water stands above reach 12's normal depth


def outlet_inputs(folder: Path, *, cols_off: float = 0.0, flows=None) -> tuple[dict, int]:
    """The synthetic channel with the standard step, and an Outlet_WSE_File giving reach 12's last cell (or a point
    cols_off columns downstream of it) its normal depth raised by RAISED at its flows (or at these). Also that
    cell's column."""
    inputs = {**write_channel(folder), "Stream_Slope_Method": "reach_average", "Standard_Step": True}
    plain = pipeline.run(Configs.from_mapping(inputs), quiet=True, write=False)
    reach_12 = np.flatnonzero(plain.cells.reaches == 12)
    last = reach_12[np.argmax(plain.cells.cols[reach_12])]
    col, row = int(plain.cells.cols[last]), int(plain.cells.rows[last])
    if flows is None:
        flows = plain.curves.increments[last, :, Q]
    x0, width, _, y0, _, height = gdal.Open(inputs["DEM_File"]).GetGeoTransform()
    table = pd.DataFrame({"reach_id": 12, "x": x0 + (col + cols_off + 0.5) * width, "y": y0 + (row + 0.5) * height,
                          "flow": flows, "wse": [normal_wse(col, q) + RAISED for q in flows]})
    table.to_csv(folder / "outlet_wse.csv", index=False)
    return {**inputs, "Outlet_WSE_File": str(folder / "outlet_wse.csv")}, col


def run(inputs: dict) -> pipeline.Results:
    return pipeline.run(Configs.from_mapping(inputs), quiet=True, write=False)


def by_column(results: pipeline.Results, reach: int) -> np.ndarray:
    ks = np.flatnonzero(results.cells.reaches == reach)
    return ks[np.argsort(results.cells.cols[ks])]


def test_an_outlet_starts_from_the_water_given_for_it_and_backs_it_up(tmp_path: Path) -> None:
    """Reach 12, the outlet, starts at its last cell from the water given there, half a metre over its normal depth,
    instead of normal depth; the water above it backs up, less so further upstream, and so does reach 11's."""
    inputs, col = outlet_inputs(tmp_path)
    given = run(inputs)
    plain = run({k: v for k, v in inputs.items() if k != "Outlet_WSE_File"})

    reach_12 = by_column(given, 12)
    increments = given.curves.increments
    np.testing.assert_allclose(increments[reach_12[-1], :, WSE],
                               [normal_wse(col, q) + RAISED for q in increments[reach_12[-1], :, Q]], atol=1e-6)
    top = channel.INCREMENTS - 1
    excess = increments[reach_12, top, WSE] - plain.curves.increments[reach_12, top, WSE]
    assert excess[-1] == pytest.approx(RAISED, abs=0.01)
    assert np.all(np.diff(excess) >= -1e-6)  # never more backed up further upstream
    reach_11 = by_column(given, 11)
    assert np.all(increments[reach_11, top, WSE] > plain.curves.increments[reach_11, top, WSE])


def test_a_point_too_far_from_the_outlet_is_not_taken(tmp_path: Path) -> None:
    """Too far: past OUTLET_REACH cells, and so far that the river falls over OUTLET_FALL metres on the way."""
    inputs, col = outlet_inputs(tmp_path, cols_off=1.1 * OUTLET_FALL / channel.SLOPE)
    given = run(inputs)

    last = by_column(given, 12)[-1]
    np.testing.assert_allclose(given.curves.increments[last, :, WSE],
                               [normal_wse(col, q) for q in given.curves.increments[last, :, Q]], atol=0.001)


def test_beyond_the_given_flows_an_outlet_starts_as_far_from_normal_depth_as_at_the_nearest(tmp_path: Path) -> None:
    """Given water only from a twentieth of the maximum flow to half of it, the flows beyond start at normal depth
    raised as much as the given water is at the nearest flow given: so that the water rises with the flow, with no
    step down where the given water ends."""
    flows = channel.Q_MAX[12] * np.linspace(0.05, 0.5, 10)
    inputs, col = outlet_inputs(tmp_path, flows=flows)
    given = run(inputs)

    last = by_column(given, 12)[-1]
    q, wse = given.curves.increments[last, :, Q], given.curves.increments[last, :, WSE]
    inside, under, over_top = (q >= flows[0]) & (q <= flows[-1]), q < flows[0], q > flows[-1]
    assert inside.any() and under.any() and over_top.any()
    over = wse - np.array([normal_wse(col, flow) for flow in q])
    assert np.all(over[inside] > RAISED - 0.1)  # the given water, up to the interpolation between its flows
    np.testing.assert_allclose(over[under], over[inside][0], atol=1e-6)
    np.testing.assert_allclose(over[over_top], over[inside][-1], atol=1e-6)
    assert np.all(np.diff(wse) > 0.0)


def test_a_point_further_down_a_flat_river_is_taken(tmp_path: Path) -> None:
    """The Mississippi's last cross sections that the raster's edge doesn't cut off were 18 cells from the nearest
    water given for it, and it started 23 m too high."""
    inputs, col = outlet_inputs(tmp_path, cols_off=5 * OUTLET_REACH)
    given = run(inputs)

    last = by_column(given, 12)[-1]
    np.testing.assert_allclose(given.curves.increments[last, :, WSE],
                               [normal_wse(col, q) + RAISED for q in given.curves.increments[last, :, Q]], atol=1e-6)


def test_the_nearest_point_within_reach_gives_the_water_by_flow() -> None:
    flows = np.array([10.0, 20.0, 30.0])
    near = (5.0, 7.0, np.array([10.0, 30.0]), np.array([1.0, 3.0]))
    nearer = (5.0, 6.0, np.array([10.0, 30.0]), np.array([2.0, 4.0]))
    far = (5.0, 5.0 + OUTLET_REACH + 1.0, np.array([10.0, 30.0]), np.array([9.0, 9.0]))

    np.testing.assert_allclose(_given_wse([near, nearer], 5.0, 5.0, flows, 30.0, 30.0), [2.0, 3.0, 4.0])
    np.testing.assert_allclose(_given_wse([near], 5.0, 5.0, np.array([5.0, 20.0, 40.0]), 30.0, 30.0),
                               [np.nan, 2.0, np.nan])
    assert np.isnan(_given_wse([far], 5.0, 0.0, flows, 30.0, 30.0)).all()
    # A river as flat as the Mississippi falls next to nothing over the distance, and a steep one doesn't
    assert np.isfinite(_given_wse([far], 5.0, 0.0, flows, 30.0, 30.0, slope=5e-5)).any()
    assert np.isnan(_given_wse([far], 5.0, 0.0, flows, 30.0, 30.0, slope=0.05)).all()


def test_water_where_a_reach_comes_in_isn_t_where_it_ends() -> None:
    """A river from the next tile ended on the level floor of a closed basin, 60 m below where it crossed the tiles' edge,
    and stood at the water there, over the whole basin."""
    flows = np.array([10.0, 20.0, 30.0])
    cells = np.full(100, 5), np.arange(100)[::-1]  # it runs west, from the edge at column 99
    upstream = (5.0, 98.0, np.array([10.0, 30.0]), np.array([60.0, 61.0]))
    past_its_end = (5.0, -20.0, np.array([10.0, 30.0]), np.array([1.0, 3.0]))
    assert np.isnan(_given_wse([upstream], 5.0, 0.0, flows, 30.0, 30.0, 5e-5, cells)).all()
    np.testing.assert_allclose(_given_wse([upstream, past_its_end], 5.0, 0.0, flows, 30.0, 30.0, 5e-5, cells), [1.0, 2.0, 3.0])


def test_the_file_needs_the_standard_step_and_its_columns(tmp_path: Path) -> None:
    inputs, _ = outlet_inputs(tmp_path)
    with pytest.raises(ValueError, match="needs Standard_Step"):
        Configs.from_mapping({**inputs, "Standard_Step": False})
    pd.read_csv(inputs["Outlet_WSE_File"]).drop(columns="wse").to_csv(inputs["Outlet_WSE_File"], index=False)
    with pytest.raises(ValueError, match="no column wse"):
        run(inputs)


def write_mouth(folder: Path) -> dict:
    """The synthetic channel cut off by the sea (no data) from column 200 on, and by its shore on both sides of the last
    four cells before it, so that those have only their own cell to carry the river."""
    inputs = {**write_channel(folder), "Stream_Slope_Method": "reach_average", "Standard_Step": True}
    dataset = gdal.Open(inputs["DEM_File"], gdal.GA_Update)
    band = dataset.GetRasterBand(1)
    dem = band.ReadAsArray()
    dem -= dem[channel.CENTER_ROW, 199]  # the river's bed meets the sea's level at its mouth
    dem[:, 200:] = -9999.0
    dem[:channel.CENTER_ROW, 196:] = dem[channel.CENTER_ROW + 1:, 196:] = -9999.0
    band.SetNoDataValue(-9999.0)
    band.WriteArray(dem)
    dataset = band = None
    return inputs


def test_a_river_s_last_cells_open_to_the_sea_and_not_onto_walls(tmp_path: Path) -> None:
    """Between walls a cell wide, the river stood 773 m deep at Olympia's Capitol Lake, and backed up over the city.
    Opened to the sea, it meets it near its level, and far up the river the water is the same."""
    inputs = write_mouth(tmp_path)
    walls, sea = run(inputs), run({**inputs, "Sea_Level": 0.0})
    top = channel.INCREMENTS - 1
    last = by_column(walls, 12)
    last = last[walls.cells.cols[last] <= 199]
    walled, opened = walls.curves.increments[last, top, WSE], sea.curves.increments[last, top, WSE]
    assert walled[-1] > 20.0
    assert 0.0 <= opened[-1] < 1.0
    assert np.all(opened <= walled + 1e-6)


def test_without_cells_without_data_the_sea_changes_nothing(tmp_path: Path) -> None:
    inputs = {**write_channel(tmp_path), "Stream_Slope_Method": "reach_average", "Standard_Step": True}
    np.testing.assert_array_equal(run(inputs).curves.increments, run({**inputs, "Sea_Level": 0.0}).curves.increments)


def test_a_reach_that_joins_another_partway_down_starts_from_the_water_where_they_meet() -> None:
    """A reach two cells long joined one that comes down a mountain at its foot, and stood 440 m deep from the water at
    its head. One that joins at the head, or within OUTLET_REACH cells of it, still starts from there."""
    rows, cols = np.arange(40), np.zeros(40, dtype=np.int64)
    wse = np.linspace(440.0, 0.0, 40)[:, None] + np.array([1.0, 2.0])
    shares = np.tile([0.5, 1.0], (40, 1))
    below = rows, cols, wse, shares
    np.testing.assert_allclose(_where_it_joins(below, 39, 1, 30.0, 30.0)[1], [1.0, 2.0])
    np.testing.assert_allclose(_where_it_joins(below, 0, 1, 30.0, 30.0)[1], [441.0, 442.0])
    np.testing.assert_allclose(_where_it_joins(below, 2, 1, 30.0, 30.0)[1], [441.0, 442.0])


def write_flat_mouth(folder: Path, below: float | None) -> dict:
    """The synthetic channel, its floodplain with it, falling to 0.5 m above the sea at its last cell, column 219, past
    which the DEM stands at `below` (no data for None)."""
    inputs = {**write_channel(folder), "Stream_Slope_Method": "reach_average", "Standard_Step": True}
    dataset = gdal.Open(inputs["DEM_File"], gdal.GA_Update)
    band = dataset.GetRasterBand(1)
    dem = band.ReadAsArray()
    dem -= dem[channel.CENTER_ROW, 219] - 0.5
    dem[:, 220:] = -9999.0 if below is None else below
    band.SetNoDataValue(-9999.0)
    band.WriteArray(dem)
    dataset = band = None
    return inputs


def mouth_levels(inputs: dict, monkeypatch: pytest.MonkeyPatch, end: tuple[int, int]) -> tuple[np.ndarray, pipeline.Results]:
    """The water along reach 12 with Sea_Level 0, its line ending at this cell."""
    monkeypatch.setattr(pipeline, "line_outlets", lambda *args: {12: end})
    results = run({**inputs, "Sea_Level": 0.0})
    return results.curves.increments[by_column(results, 12)], results


@pytest.mark.parametrize("below", [None, 0.0])
def test_a_river_that_ends_at_the_sea_starts_from_its_level(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, below) -> None:
    """At the sea (no data) or a bay the DEM has at its level, the water starts from the sea's level or critical depth,
    not normal depth, and up the river the water comes back towards what it was."""
    inputs = write_flat_mouth(tmp_path, below)
    increments, results = mouth_levels(inputs, monkeypatch, (channel.CENTER_ROW, 219))
    assert results.step.at_sea == 1
    normal, inland = mouth_levels(inputs, monkeypatch, (channel.CENTER_ROW, 150))  # its line ends inland
    assert inland.step.at_sea == 0
    lower = normal[:, channel.INCREMENTS - 1, WSE] - increments[:, channel.INCREMENTS - 1, WSE]
    assert np.all(increments[-1, :, WSE] < normal[-1, :, WSE] - 0.1)
    assert np.all(increments[-1, :, WSE] > 0.5)  # the river's bed, above the sea: critical depth over it
    assert lower[-1] > 0.5 and lower[0] < 0.5 * lower[-1]
    assert np.all(np.diff(lower) >= -1e-3)


def test_a_river_rated_only_far_above_its_mouth_starts_no_higher_than_normal_depth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sea risen by the river's slope over the kilometres to its last cross section stood metres above it at every
    flow. Its normal depth there is as high as the water can stand."""
    inputs = write_flat_mouth(tmp_path, None)
    normal, _ = mouth_levels(inputs, monkeypatch, (channel.CENTER_ROW, 150))
    monkeypatch.setattr(pipeline, "river_mouths", lambda *args: {12: (channel.CENTER_ROW, 50000)})
    far, results = mouth_levels(inputs, monkeypatch, (channel.CENTER_ROW, 219))
    assert results.step.at_sea == 1
    np.testing.assert_allclose(far[:, :, WSE], normal[:, :, WSE], atol=1e-6)


def test_the_mouths_are_the_ends_at_the_sea_and_not_in_a_basin_below_it_or_at_the_raster_s_edge() -> None:
    dem = np.full((60, 60), 5.0)
    dem[:10], dem[20:30], dem[40:] = 1e10, 0.05, -70.0  # the sea, a bay and a basin below the sea
    grid, configs = SimpleNamespace(dem=dem), SimpleNamespace(sea_level=0.0)
    ends = {1: (12, 30), 2: (25, 30), 3: (50, 30), 4: (15, 30), 5: (25, 1), 6: (12, 40)}
    network = nx.DiGraph([(6, 7)])
    network.add_nodes_from(ends)
    assert pipeline.river_mouths(configs, grid, network, ends) == {1: (12, 30), 2: (25, 30)}
    assert pipeline.river_mouths(SimpleNamespace(sea_level=None), grid, network, ends) == {}


@pytest.mark.parametrize(("dx", "dy"), [(30.0, 30.0), (10.0, 10.0), (20.0, 30.0)])
def test_the_sea_goes_as_many_metres_from_land_whatever_the_cells_size(dx: float, dy: float) -> None:
    """Land along the west and north edges: the sea reaches SEA_REACH metres from either, and past that are walls."""
    rows, cols = int(pipeline.SEA_REACH / dy) + 20, int(pipeline.SEA_REACH / dx) + 20
    dem = np.full((rows, cols), 1e10)
    dem[0], dem[:, 0] = 5.0, 5.0
    grid = pipeline.Grid(reference=None, dem=dem, streams=None, land_cover=None, dx=dx, dy=dy)
    sea = pipeline.with_the_sea(SimpleNamespace(sea_level=0.0), grid).dem == 0.0
    assert sea[1:, 1:].any(axis=0).all() and sea[1, 1:].all() and sea[1:, 1].all()
    assert sea[-1].sum() == int(pipeline.SEA_REACH / dx) and sea[:, -1].sum() == int(pipeline.SEA_REACH / dy)
