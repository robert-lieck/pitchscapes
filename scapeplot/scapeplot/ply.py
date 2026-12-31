"""
Scape plots with Plotly, as surfaces in 3D. Windows are drawn as points that are connected to a surface.

All functions take the coordinates `x, y, z` and RGB(A) colours in [0, 1] of the windows. Any mapping of windows to
coordinates can be used; :func:`flat` gives those of a conventional scape plot. The functions for the separate parts
return traces that can be added to any figure, :func:`scape_plot` combines them.

Adapted from MusicFlower.
"""
import numpy as np
import plotly.graph_objects as go

from .geometry import border as border_indices
from .geometry import centers, interpolate_rows, resolution, triangles


def flat(n, times=None, order="top_down"):
    """Coordinates of a conventional scape plot in the x-y-plane."""
    x, y = centers(n, times=times, order=order).T
    return x, y, np.zeros_like(x)


def points(x, y, z, colors, size=0.3, **kwargs):
    """One marker per window."""
    return go.Scatter3d(x=x, y=y, z=z, mode='markers', marker=dict(color=_rgb(colors), size=size, line_width=0),
                        **{**dict(hoverinfo='skip', showlegend=False), **kwargs})


def tip(x, y, z, colors, size=5, order="top_down", **kwargs):
    """A single marker for the window that covers the entire duration."""
    n = resolution(len(x))
    idx = [0 if order == "top_down" else n - 1]
    return points(np.asarray(x)[idx], np.asarray(y)[idx], np.asarray(z)[idx], np.asarray(colors)[idx], size=size,
                  **kwargs)


def surface(x, y, z, colors, order="top_down", **kwargs):
    """A surface with colours interpolated between windows."""
    i, j, k = triangles(resolution(len(x)), order=order)
    return go.Mesh3d(x=x, y=y, z=z, i=i, j=j, k=k, vertexcolor=_rgb(colors),
                     **{**dict(hoverinfo='skip', showlegend=False), **kwargs})


def border(x, y, z, colors, order="top_down", **kwargs):
    """A line around the border of the triangle."""
    idx = border_indices(resolution(len(x)), order=order)
    return go.Scatter3d(x=np.asarray(x)[idx], y=np.asarray(y)[idx], z=np.asarray(z)[idx], mode='lines',
                        line_color=_rgb(np.asarray(colors)[idx]),
                        **{**dict(hoverinfo='skip', showlegend=False), **kwargs})


def time_traces(x, y, z, colors, times, order="top_down", **kwargs):
    """
    For each of the given times in [0, 1], a line from the top to the bottom of the triangle. These can be used to show
    the current position, for instance with :func:`add_time_slider`.
    """
    xyz = interpolate_rows(np.column_stack([x, y, z]), times, order=order)
    colors = interpolate_rows(colors, times, order=order)
    return [go.Scatter3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], mode='lines', line_color=_rgb(c),
                         **{**dict(line_width=4, hoverinfo='skip', showlegend=False), **kwargs})
            for p, c in zip(xyz, colors)]


def add_time_slider(fig, traces, times, trace_index=None):
    """
    Add a slider that shows one of the traces at a time.

    :param traces: list of traces, one for each point in time (for instance from :func:`time_traces`)
    :param times: the corresponding times, used as labels
    :param trace_index: index of the trace in the figure that is replaced; by default, the first trace is added
    """
    if trace_index is None:
        fig.add_trace(traces[0])
        trace_index = len(fig.data) - 1
    # stating which trace to replace avoids that the animation replaces the first traces of the figure
    fig.update(frames=[go.Frame(data=[trace], traces=[trace_index], name=str(idx)) for idx, trace in enumerate(traces)])
    fig.update_layout(sliders=[dict(steps=[
        dict(method='animate', label=f"{t:.3g}",
             args=[[str(idx)], dict(mode='immediate', frame=dict(duration=0), transition=dict(duration=0))])
        for idx, t in enumerate(times)])])
    return fig


def figure(dark=False, axes_off=True):
    """An empty figure with equal scaling of the axes."""
    fig = go.Figure(layout=dict(scene=dict(aspectmode='data'), title=dict(x=0.5, xanchor='center')))
    if dark:
        fig.update_layout(template='plotly_dark', paper_bgcolor='black', plot_bgcolor='black')
    if axes_off:
        fig.update_scenes(**{f"{axis}axis": dict(visible=False) for axis in 'xyz'})
    return fig


def scape_plot(colors, xyz=None, order="top_down", fig=None, times=None):
    """
    Draw a scape as a surface.

    :param colors: RGB(A) colour per window
    :param xyz: tuple of coordinates (default: conventional scape plot)
    :param times: optional times in [0, 1] for adding a time slider
    :return: figure
    """
    if fig is None:
        fig = figure()
    if xyz is None:
        xyz = flat(resolution(len(colors)), order=order)
    fig.add_trace(surface(*xyz, colors, order=order))
    if times is not None:
        dark = np.zeros((len(colors), 3))
        add_time_slider(fig, time_traces(*xyz, dark, times, order=order), times)
    return fig


def _rgb(colors):
    """
    Convert to colour strings. Plotly understands arrays of RGB values only in some places and silently shows different
    colours in others (e.g. for `color` in plotly.express).
    """
    colors = np.asarray(colors, dtype=float)
    if colors.ndim != 2 or colors.shape[1] not in [3, 4] or np.any(colors < 0) or np.any(colors > 1):
        raise ValueError("Colours have to be an array of RGB(A) values in [0, 1]")
    return [f"rgb({','.join(str(int(round(255 * v))) for v in c[:3])})" if len(c) == 3 else
            f"rgba({','.join(str(int(round(255 * v))) for v in c[:3])},{c[3]:.4g})" for c in colors]
