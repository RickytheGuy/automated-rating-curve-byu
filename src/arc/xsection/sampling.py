"""Sampling a cross section from rasters: the values at evenly spaced points (ordinates) across the stream, centred
on a stream cell.

ARC's convention for directions and sides, used throughout the code, is:

- A direction is an angle on the raster's grid, in radians from the +column axis towards the +row axis. 0 runs along a
  row towards the higher columns (east), and pi / 2 along a column towards the higher rows (south on a north-up
  raster, north on a south-up one), so on a north-up raster the angle turns clockwise from east.
- A cross section runs from its left end to its right, as seen looking back along the stream direction on the grid
  drawn with row 0 at the top (on a north-up raster, as on the map), so its right end lies in the direction
  stream direction - pi / 2. That is looking upstream when the direction is the way the water flows, but
  arc.pipeline's stream directions run from 0 up to pi (the angle search can turn them a little past either end) and
  don't say which way that is, so its left and right aren't the river's. The outputs use sides instead: side 1 of the cross-section file is the half towards the
  higher rows.

The ordinates step one cell along whichever axis the cross section crosses fastest, so every ordinate lands on a row or
column of cell centres and consecutive ordinates are in different cells. Values are interpolated linearly between the
four cells around each ordinate, as scipy.ndimage.map_coordinates does with order=1. Ordinates beyond the raster's edge
get OFF_RASTER_ELEVATION (9999), which the hydraulics treat as a wall.
"""
import numpy as np
from numba import njit, types
from numba.extending import overload

from arc.portable import cos_sin

from .xsection import XSection

OFF_RASTER_ELEVATION = 9999.0  # the value of an ordinate off the raster, a wall that water can't spread past


def sample_cross_section(
        dem: np.ndarray,
        manning_n: np.ndarray,
        row: int,
        col: int,
        stream_direction: float,
        cross_section_length: float,
        dx: float,
        dy: float) -> XSection:
    """
    Sample a cross section from a DEM and a Manning's n raster.

    The cross section is centred on cell (row, col) and runs square to the stream, cross_section_length metres long.
    stream_direction is the stream's direction (see the notes above for the convention). dx and dy are the cells'
    width and height in metres. The values run from the left end of the cross section to the right, with the
    stream cell in the middle. They are float32 for a float32 raster and float64 for any other.
    """
    elevations, mannings_n_values, ordinate_distance = _sample(
        dem, manning_n, int(row), int(col), float(stream_direction), float(cross_section_length), float(dx), float(dy))
    return XSection(elevations, mannings_n_values, ordinate_distance)

def _values_like(raster, like=None):
    """An empty array of the type a raster's sampled values take: float32 for a float32 raster and float64 for any
    other, or like's type, if like (an array) is given. Compiled code gets the type when it compiles, so it samples an
    integer raster without copying it. The values are worked out in float64 whatever the raster's type, so a float32
    raster sampled like a float64 array gives what the float64 copy of it would, without the copy."""
    if like is not None:
        return like[:0]
    return np.empty(0, np.float32 if raster.dtype == np.float32 else np.float64)


@overload(_values_like)
def _compiled_values_like(raster, like=None):
    if like is not None and not isinstance(like, (types.NoneType, types.Omitted)):
        return lambda raster, like=None: like[:0]
    
    if raster.dtype == types.float32:
        return lambda raster, like=None: np.empty(0, np.float32)
    
    return lambda raster, like=None: np.empty(0, np.float64)


@njit(cache=True, error_model="numpy")
def _ordinates(stream_direction, cross_section_length, dx, dy):
    """The cross section's direction as a cosine and sine, rounded alike on every system (arc.portable), the spacing of
    its ordinates and how many go out to each side."""
    xs_direction = stream_direction - np.pi / 2
    cos, sin = cos_sin(xs_direction)
    spacing = 1 / max(abs(cos) / dx, abs(sin) / dy)
    return cos, sin, spacing, int(cross_section_length / 2 / spacing)


@njit(cache=True, error_model="numpy")
def _corners(rows, cols, x, y):
    """The four cells around column x and row y of a raster rows by cols, which must be on it, and their weights."""
    # The cells either side along each axis (x and y aren't negative, so int() is floor), and like map_coordinates,
    # the last two on the last cell
    c, r = min(int(x), max(cols - 2, 0)), min(int(y), max(rows - 2, 0))
    fx, fy = x - c, y - r
    c1, r1 = min(c + 1, cols - 1), min(r + 1, rows - 1)
    wy0, wx0 = 1.0 - fy, 1.0 - fx
    wy1, wx1 = 1.0 - wy0, 1.0 - wx0  # scipy's second weights, which aren't always fy and fx
    return r, c, r1, c1, wy0, wx0, wy1, wx1


@njit(cache=True, error_model="numpy")
def _interpolate(raster, x, y):
    """The raster's value at column x and row y, or OFF_RASTER_ELEVATION off the raster."""
    rows, cols = raster.shape
    if not (0.0 <= x <= cols - 1 and 0.0 <= y <= rows - 1):
        return OFF_RASTER_ELEVATION
    
    r, c, r1, c1, wy0, wx0, wy1, wx1 = _corners(rows, cols, x, y)
    value = raster[r, c] * wy0 * wx0
    value += raster[r, c1] * wy0 * wx1
    value += raster[r1, c] * wy1 * wx0
    value += raster[r1, c1] * wy1 * wx1
    return value


@njit(cache=True, error_model="numpy")
def on_raster(x0, y0, cos, sin, spacing, k, dx, dy, rows, cols):
    """Whether the ordinate k spacings along a line (sample_line) is on a raster rows by cols, as _interpolate tells."""
    distance = spacing * k
    x, y = x0 + cos * distance / dx, y0 + sin * distance / dy
    return 0.0 <= x <= cols - 1 and 0.0 <= y <= rows - 1


BLOCK = 64  # ordinates sampled together (sample_line)


@njit(cache=True, error_model="numpy")
def sample_line(raster, x0, y0, cos, sin, spacing, first, dx, dy, out):
    """Fill out with a raster's values (_interpolate's, bit for bit) at the ordinates first, first + 1, ... spacings
    along a line from column x0, row y0 in the direction (cos, sin). The line crosses the raster once, so only its ends
    are looked at for whether they're on it; the ordinates between are worked out a block at a time, in loops the
    compiler does several ordinates of at once, which takes a quarter of the time of one by one."""
    rows, cols = raster.shape
    begin, end = 0, out.size
    while begin < end and not on_raster(x0, y0, cos, sin, spacing, first + begin, dx, dy, rows, cols):
        out[begin] = OFF_RASTER_ELEVATION
        begin += 1
    while end > begin and not on_raster(x0, y0, cos, sin, spacing, first + end - 1, dx, dy, rows, cols):
        end -= 1
        out[end] = OFF_RASTER_ELEVATION
    if begin == end:
        return

    # As _corners has them: the cell above and left of each ordinate, but on the last two rows and columns, and weights
    last_c, last_r = np.int32(max(cols - 2, 0)), np.int32(max(rows - 2, 0))
    right, down = (1 if cols > 1 else 0), (cols if rows > 1 else 0)
    cells = raster.ravel()
    work = np.empty((6, BLOCK))
    wx, wy, a, b, c, d = work[0], work[1], work[2], work[3], work[4], work[5]
    at = np.empty((2, BLOCK), np.int32)
    at_c, at_r = at[0], at[1]
    for start in range(begin, end, BLOCK):
        values = out[start:min(start + BLOCK, end)]
        for i in range(values.size):
            distance = spacing * float(first + start + i)
            x, y = x0 + cos * distance / dx, y0 + sin * distance / dy
            at_c[i], at_r[i] = min(np.int32(x), last_c), min(np.int32(y), last_r)
            wx[i], wy[i] = 1.0 - (x - at_c[i]), 1.0 - (y - at_r[i])

        for i in range(values.size):
            k = np.int64(at_r[i]) * cols + np.int64(at_c[i])
            a[i], b[i], c[i], d[i] = cells[k], cells[k + right], cells[k + down], cells[k + down + right]

        for i in range(values.size):
            wx1, wy1 = 1.0 - wx[i], 1.0 - wy[i]
            values[i] = a[i] * wy[i] * wx[i] + b[i] * wy[i] * wx1 + c[i] * wy1 * wx[i] + d[i] * wy1 * wx1


@njit(cache=True, error_model="numpy")
def _class_value(classes, water, lookup, water_value, r, c):
    return water_value if water[r, c] else lookup[classes[r, c]]


@njit(cache=True, error_model="numpy")
def _interpolate_classes(classes, water, lookup, water_value, x, y):
    """As _interpolate, on the raster whose cells are lookup[classes], or water_value where water is set."""
    rows, cols = classes.shape
    if not (0.0 <= x <= cols - 1 and 0.0 <= y <= rows - 1):
        return OFF_RASTER_ELEVATION
    
    r, c, r1, c1, wy0, wx0, wy1, wx1 = _corners(rows, cols, x, y)
    value = _class_value(classes, water, lookup, water_value, r, c) * wy0 * wx0
    value += _class_value(classes, water, lookup, water_value, r, c1) * wy0 * wx1
    value += _class_value(classes, water, lookup, water_value, r1, c) * wy1 * wx0
    value += _class_value(classes, water, lookup, water_value, r1, c1) * wy1 * wx1
    return value


@njit(cache=True, error_model="numpy")
def sample_classes(classes, water, lookup, water_value, row, col, stream_direction, cross_section_length, dx, dy):
    """As sample_elevations, from the float64 raster whose cells are lookup[classes], or water_value where water is
    set, without making it: a Manning's n raster kept as its land cover classes."""
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    values = np.empty(2 * half + 1)
    for k in range(-half, half + 1):
        distance = spacing * k
        values[k + half] = _interpolate_classes(classes, water, lookup, water_value, col + cos * distance / dx,
                                                row + sin * distance / dy)
    return values


@njit(cache=True, error_model="numpy")
def ordinates_above(raster, row, col, stream_direction, cross_section_length, dx, dy, height, like=None):
    """How many ordinates either side of its centre the cross section sample_elevations takes with these arguments
    needs, to take in on each side an ordinate more than `height` above its centre (as stored; ordinates off the raster
    are), or all of them if it doesn't. like is as sample_elevations takes it."""
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    stored = np.empty(1, _values_like(raster, like).dtype)
    center = ordinate_value(raster, row, col, cos, sin, spacing, 0, dx, dy, stored)
    needed = 0
    for step in (-1, 1):
        k = 0
        while k < half:
            k += 1
            if ordinate_value(raster, row, col, cos, sin, spacing, step * k, dx, dy, stored) - center > height:
                break

        needed = max(needed, k)

    return needed


@njit(cache=True, error_model="numpy")
def sample_above(raster, row, col, stream_direction, cross_section_length, dx, dy, height, like=None,
                 lower_height=np.inf, lower_from=np.inf):
    """sample_elevations of the cross section cut to the ordinates either side ordinates_above says it needs (at least
    one): the same elevations and spacing, with each ordinate sampled once. From lower_from metres out, an ordinate more
    than lower_height above the centre is enough."""
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    room = max(half, 1)
    values = np.empty(2 * room + 1, _values_like(raster, like).dtype)
    x0, y0 = float(col), float(row)
    sample_line(raster, x0, y0, cos, sin, spacing, 0, dx, dy, values[room:room + 1])
    sampled = np.zeros(2, np.int64)  # out to where on each side
    needed = 1
    for side in range(2):
        step = 2 * side - 1
        k = 0
        enough = False
        while k < half and not enough:
            count = min(BLOCK, half - k)
            first = k + 1 if side else -k - count
            sample_line(raster, x0, y0, cos, sin, spacing, first, dx, dy, values[room + first:room + first + count])
            sampled[side] = k + count
            for _ in range(count):
                k += 1
                rise = values[room + step * k] - values[room]
                if rise > height or (rise > lower_height and spacing * k >= lower_from):
                    enough = True
                    break

        needed = max(needed, k)

    for side in range(2):
        count = needed - sampled[side]
        if count > 0:
            first = sampled[side] + 1 if side else -needed
            sample_line(raster, x0, y0, cos, sin, spacing, first, dx, dy, values[room + first:room + first + count])

    return values[room - needed:room + needed + 1].copy(), spacing


@njit(cache=True, error_model="numpy")
def ordinate_value(raster, row, col, cos, sin, spacing, k, dx, dy, stored):
    """Ordinate k (negative to the left) of the cross section with this direction (cos, sin) and spacing, as
    sample_elevations samples and stores it: stored is a one-element array of the stored type, which it goes
    through."""
    distance = spacing * k
    stored[0] = _interpolate(raster, col + cos * distance / dx, row + sin * distance / dy)
    return stored[0]


@njit(cache=True, error_model="numpy")
def sample_elevations(dem, row, col, stream_direction, cross_section_length, dx, dy, like=None):
    """The elevations and ordinate spacing of the cross section sample_cross_section takes with these arguments,
    for compiled code. like, an array, stores the elevations in its type instead of the DEM's (see _values_like)."""
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    elevations = np.empty(2 * half + 1, _values_like(dem, like).dtype)
    sample_line(dem, float(col), float(row), cos, sin, spacing, -half, dx, dy, elevations)
    return elevations, spacing


@njit(cache=True, error_model="numpy")
def sample_beyond(raster, row, col, stream_direction, cross_section_length, dx, dy, beyond, like=None):
    """The ordinates of sample_elevations more than `beyond` ordinates out from the centre: those on the left, then
    those on the right, each side's from left to right."""
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    added = max(half - beyond, 0)
    values = np.empty((2, added), _values_like(raster, like).dtype)
    for side in range(2):
        sample_line(raster, float(col), float(row), cos, sin, spacing, beyond + 1 if side else -half, dx, dy,
                    values[side])

    return values[0], values[1]


@njit(cache=True, error_model="numpy")
def _sample(dem, manning_n, row, col, stream_direction, cross_section_length, dx, dy):
    cos, sin, spacing, half = _ordinates(stream_direction, cross_section_length, dx, dy)
    elevations = np.empty(2 * half + 1, _values_like(dem).dtype)
    mannings_n = np.empty(2 * half + 1, _values_like(manning_n).dtype)
    for k in range(-half, half + 1):
        distance = spacing * k
        x, y = col + cos * distance / dx, row + sin * distance / dy
        elevations[k + half] = _interpolate(dem, x, y)
        mannings_n[k + half] = _interpolate(manning_n, x, y)
        
    return elevations, mannings_n, spacing
