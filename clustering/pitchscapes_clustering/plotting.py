"""Plots of the training progress and cluster assignments."""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as color_map

from scapeplot.mpl import hide_axes


def plot_loss(loss, ax=None):
    """
    Plot the loss for batch optimisation

    :param loss: nested list with loss for each batch per epoch
    :param ax: axis to plot to or None (default) to create new figure
    :return: figure and axis
    """
    if ax is None:
        fig, ax_ = plt.subplots(1, 1)
    else:
        ax_ = ax
    # plot progress
    ax_.set_xlabel("Iteration / Epoch")
    ax_.set_ylabel("Loss")
    # all iterations
    flat_loss = [l for ll in loss for l in ll]
    plot, = ax_.plot(range(1, len(flat_loss) + 1), flat_loss, '-o', markersize=2)
    color = plot.get_color()
    # epochs
    epoch_index = [len(loss[0])]
    epoch_value = [loss[0][-1]]
    for l in loss[1:]:
        epoch_index.append(epoch_index[-1] + len(l))
        epoch_value.append(l[-1])
    ax_.plot(epoch_index, epoch_value, 'o', markersize=5, color=color)
    if ax is None:
        return fig, ax_


def plot_piece_assignments(assignments, with_marginals=True, axes=None, size=5):
    """
    Plot the assignment of pieces to clusters and transpositions, with one plot per piece.

    :param assignments: as returned by :meth:`~pitchscapes_clustering.model.PitchScapeMixtureModel.assignments`
    :param with_marginals: whether to add a column with the sum over all transpositions
    :param axes: one axis per piece (default: create new figure)
    :param size: size of a new figure
    :return: figure and axes if a new figure was created, otherwise None
    """
    n_pieces, n_clusters, n_transpositions = assignments.shape
    # create axes
    if axes is None:
        fig, axes_ = plt.subplots(n_pieces, 1, figsize=(size * (n_transpositions + 1) / n_transpositions,
                                                        size * (n_pieces * (n_clusters + 1)) / n_transpositions))
    else:
        axes_ = axes
    # plot pieces
    for idx in range(n_pieces):
        # plot cluster assignments
        plot_assignment(assignments[idx, :, :],
                        axes_[idx],
                        add_marginal_col=with_marginals)
        # set labels
        axes_[idx].set_xlabel("transposition")
        axes_[idx].set_ylabel("cluster")
    if axes is None:
        return fig, axes_


def plot_cluster_assignments(assignments, with_marginals=True, axes=None, size=5):
    """
    Plot the assignment of pieces to clusters and transpositions, with one plot per cluster.

    :param assignments: as returned by :meth:`~pitchscapes_clustering.model.PitchScapeMixtureModel.assignments`
    :param with_marginals: whether to add a column with the sum over all transpositions
    :param axes: one axis per cluster (default: create new figure)
    :param size: size of a new figure
    :return: figure and axes if a new figure was created, otherwise None
    """
    n_pieces, n_clusters, n_transpositions = assignments.shape
    # create axes
    if axes is None:
        fig, axes_ = plt.subplots(n_clusters, 1, figsize=(size * (n_transpositions + 1) / n_transpositions,
                                                        size * (n_clusters * (n_pieces + 1)) / n_transpositions))
    else:
        axes_ = axes
    # plot clusters
    for idx in range(n_clusters):
        # plot assignment
        plot_assignment(assignments[:, idx, :],
                        axes_[idx],
                        add_marginal_col=with_marginals)
        # set labels
        axes_[idx].set_xlabel("transposition")
        axes_[idx].set_ylabel("piece")
    if axes is None:
        return fig, axes_


def plot_assignment(assignments, ax, add_marginal_row=False, add_marginal_col=False):
    """
    Plot a matrix of probabilities.

    :param assignments: two-dimensional array
    :param ax: axes to plot to
    :param add_marginal_row: whether to add a row with the sum over rows
    :param add_marginal_col: whether to add a column with the sum over columns
    """
    # get dimensions
    n_rows, n_cols = assignments.shape
    shape_height, shape_width = n_rows, n_cols
    # add row/column for marginals
    if add_marginal_row:
        shape_height += 1
    if add_marginal_col:
        shape_width += 1
    # assign data
    data = np.zeros((shape_height, shape_width))
    data[:n_rows, :n_cols] = assignments
    # compute marginals
    if add_marginal_row:
        data[n_rows, :n_cols] = data[:n_rows, :n_cols].sum(axis=0)
    if add_marginal_col:
        data[:n_rows, n_cols] = data[:n_rows, :n_cols].sum(axis=1)
    # show image
    ax.imshow(data,
              cmap=color_map.RdBu_r,
              vmin=-1,
              vmax=1,
              extent=(-0.5, shape_width - 0.5, -0.5, shape_height - 0.5),
              origin="lower")
    # remove frame
    hide_axes(ax, splines=True)
    # add separation lines for marginals
    if add_marginal_row:
        ax.plot([-0.5, shape_width - 0.5], [n_rows - 0.5, n_rows - 0.5], color='k')
    if add_marginal_col:
        ax.plot([n_cols - 0.5, n_cols - 0.5], [-0.5, shape_height - 0.5], color='k')
    # add tick labels
    ax.set_xticks(list(range(n_cols)))
    ax.set_yticks(list(range(n_rows)))
