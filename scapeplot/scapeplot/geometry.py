"""
Geometry of scape plots, independent of the plotting library.

A scape plot of resolution `n` divides time into `n` intervals and shows one value for each of the `n * (n + 1) / 2`
windows that start and end at interval boundaries. The values are stored in a flat array in one of two orders (shown for
`n = 3`):

::

    "top_down"          "start_end"
         0                   2
       1   2               1   4
     3   4   5           0   3   5

`"top_down"` is the default and the convention of the `triangularmap` package; `"start_end"` (iterating over start
points and, for each of them, over end points) is the convention of the `pitchscapes` package.

A window is drawn at its center on the horizontal axis and its width on the vertical axis.
"""
import numpy as np

ORDERS = ("top_down", "start_end")


def resolution(size):
    """Number of time intervals for a flat array with the given number of values."""
    n = int(round((np.sqrt(8 * size + 1) - 1) / 2))
    if n < 1 or n * (n + 1) // 2 != size:
        raise ValueError(f"{size} is not a valid number of values for a scape plot (has to be n * (n + 1) / 2)")
    return n


def windows(n, order="top_down"):
    """Integer arrays with start and end index of all windows for `n` time intervals."""
    if order not in ORDERS:
        raise ValueError(f"'order' has to be one of {ORDERS} but is '{order}'")
    start, end = np.triu_indices(n + 1, 1)
    if order == "top_down":
        # wide windows first, then from left to right
        idx = np.lexsort((start, start - end))
        start, end = start[idx], end[idx]
    return start, end


def reorder(values, source, target):
    """Convert an array with values along the first dimension from one order to another."""
    values = np.asarray(values)
    n = resolution(len(values))
    lookup = np.empty((n + 1, n + 1), dtype=int)
    lookup[windows(n, source)] = np.arange(len(values))
    return values[lookup[windows(n, target)]]


def interval_boundaries(n, times=None):
    """Check `times` (length `n + 1`) or return uniformly spaced boundaries in [0, 1] if it is None."""
    if times is None:
        return np.linspace(0, 1, n + 1)
    times = np.asarray(times, dtype=float)
    if times.shape != (n + 1,):
        raise ValueError(f"'times' has to contain the {n + 1} boundaries of {n} intervals but has shape {times.shape}")
    return times


def centers(n, times=None, order="top_down"):
    """Center and width of all windows; array of shape (n * (n + 1) / 2, 2)."""
    times = interval_boundaries(n, times)
    start, end = windows(n, order)
    start, end = times[start], times[end]
    return np.column_stack([start + (end - start) / 2, end - start])


def cells(n, times=None, order="top_down"):
    """
    Corners of the cell that represents each window; array of shape (n * (n + 1) / 2, 4, 2).

    The corners are (left, top, right, bottom). The top corner is the (center, width) coordinate of the window itself;
    the others are those of the windows that end one interval earlier, start one interval later, or both. The cells in the
    bottom row are triangles and their last corner is NaN.
    """
    times = interval_boundaries(n, times)
    start, end = windows(n, order)

    def corner(s, e):
        s, e = times[s], times[e]
        return np.column_stack([s + (e - s) / 2, e - s])

    bottom = corner(start + 1, end - 1)
    bottom[end - start == 1] = np.nan
    return np.stack([corner(start, end - 1), corner(start, end), corner(start + 1, end), bottom], axis=1)


def triangles(n, order="top_down"):
    """
    Point indices `i, j, k` of the `(n - 1) ** 2` triangles that connect neighbouring windows, for drawing a scape as a
    surface. All triangles have the same orientation.
    """
    lookup = np.full((n + 1, n + 1), -1)
    start, end = windows(n, order)
    lookup[start, end] = np.arange(len(start))
    start, end = windows(n)
    up = end - start > 1
    s, e = start[up], end[up]
    upward = np.column_stack([lookup[s, e], lookup[s + 1, e], lookup[s, e - 1]])
    down = end - start > 2
    s, e = start[down], end[down]
    downward = np.column_stack([lookup[s, e - 1], lookup[s + 1, e], lookup[s + 1, e - 1]])
    return tuple(np.concatenate([upward, downward]).T)


def border(n, order="top_down"):
    """Point indices of the border of the triangle: from the bottom left to the top, bottom right, and back."""
    lookup = np.full((n + 1, n + 1), -1)
    start, end = windows(n, order)
    lookup[start, end] = np.arange(len(start))
    idx = np.arange(n)
    return np.concatenate([lookup[0, idx + 1], lookup[idx, n], lookup[idx, idx + 1][::-1]])


def interpolate_rows(values, times, order="top_down"):
    """
    Values along a path from the top to the bottom of a scape for each of the given points in time.

    :param values: array of shape (n * (n + 1) / 2, ...)
    :param times: points in time in [0, 1]; each row of the scape is traversed from left (0) to right (1) with linear
     interpolation between its points
    :return: array of shape (len(times), n, ...)
    """
    values = reorder(values, order, "top_down").astype(float)
    times = np.asarray(times, dtype=float)
    n = resolution(len(values))
    out = np.empty((len(times), n) + values.shape[1:])
    for depth in range(n):
        row = values[depth * (depth + 1) // 2:][:depth + 1]
        position = times * depth
        left = np.clip(np.floor(position).astype(int), 0, max(depth - 1, 0))
        right = np.minimum(left + 1, depth)
        weight = (position - left).reshape((-1,) + (1,) * (values.ndim - 1))
        out[:, depth] = (1 - weight) * row[left] + weight * row[right]
    return out
