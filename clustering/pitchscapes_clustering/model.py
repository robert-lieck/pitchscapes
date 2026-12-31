"""The pitch-scape mixture model."""
import numpy as np
from datetime import datetime

import torch
from torch.nn import Module, Parameter
from IPython.display import clear_output

from pitchscapes.scapes import Scape
from pitchscapes.util import sample_scape_grid, coords_from_times, start_end_to_center_width, safe_int

from .optimization import WarmAdam


def multi_sample_pitch_scapes(scapes, n_samples):
    """Sample several scapes on the same relative grid, see :func:`~pitchscapes.util.sample_scape_grid`"""
    if not scapes:
        raise ValueError("Please provide at least one scape")
    positions, samples, coords = zip(*[sample_scape_grid(s, n_samples) for s in scapes])
    return positions[0], np.array(samples), coords[0]


def random_batch_ids(n_data, n_batches):
    """Randomly assign data points to batches of (almost) the same size"""
    batch_ids = np.arange(n_data)
    np.random.shuffle(batch_ids)
    batch_ids %= n_batches
    return batch_ids


class ScapeWrapper(Scape):
    """
    A single cluster of a :class:`PitchScapeMixtureModel` as a scape with times in [0, 1], for instance for plotting it.
    """
    def __init__(self, model, cluster):
        super().__init__(0, 1)
        self.model = model
        self.cluster = cluster

    def __getitem__(self, item):
        with torch.no_grad():
            center, width = start_end_to_center_width(*item)
            val = self.model.f(positions=np.array([[center, width]]), positive=True, normalise=True, log_rep=False)
            return val[0, :, self.cluster].numpy()


class PitchScapeMixtureModel(Module):
    """
    Mixture model for clustering pitch scapes, independently of their transposition.

    Each cluster describes a typical pitch scape as a smooth function of time (center and width of the window) and pitch
    class, which is defined by a Fourier series. It specifies the parameters of a Dirichlet distribution for the pitch
    scapes of the pieces in the cluster. See the `paper <https://doi.org/10.5281/zenodo.4245558>`_ for details.

    The typical steps are :meth:`set_data`, :meth:`optimize`, and then looking at :meth:`clusters` and
    :meth:`assignments`. To get more clusters or a higher resolution, derive a new model from a trained one with
    :meth:`new`.
    """

    def __init__(self,
                 n_center=5,
                 n_width=5,
                 n_clusters=1,
                 n_pitch=12,
                 offset=0.,
                 init_noise=1e-8,
                 periodic=False,
                 c_major=1.):
        """
        :param n_center: order of the Fourier series along the center of the window; more allows for faster changes in time
        :param n_width: order of the Fourier series along the width of the window
        :param n_clusters: number of clusters
        :param n_pitch: number of pitch classes
        :param offset: constant that is added initially, before taking the exponential, to all values; larger values
         correspond to less variation between the pieces of a cluster
        :param init_noise: magnitude of the random initial values of the Fourier coefficients
        :param periodic: Whether the time dimensions are periodic. If False (default, as in the paper), wave vectors are
         scaled by 1 - 1 / (2 n), which avoids that the model has to take the same value at the start and the end.
         As the scaling depends on n, changing the resolution with :meth:`new` then changes the function slightly.
        :param c_major: strength of the initial bias towards C major, which determines the transposition of the clusters
        """
        super().__init__()
        if not n_pitch % 2 == 0:
            raise ValueError("Not implemented for uneven number of pitches")
        # basic parameters
        self.n_pitch = n_pitch
        self.n_clusters = n_clusters
        self.n_center = n_center
        self.n_width = n_width
        self.periodic = periodic

        # Fourier representations
        self.coefficients = np.random.uniform(-1, 1, (2 * n_center + 1,
                                                      2 * n_width + 1,
                                                      n_pitch,
                                                      n_clusters)) * init_noise
        # add bias towards C-major (Fourier coefficients from diatonic scale)
        cos_coeff = np.array([3.5, 0.1339, 0.5, 1, -0.5, 1.8660, -0.5]) / 3.5
        sin_coeff = np.array([-0.2320, 0.8660, 0., 0.8660, 3.2320]) / 3.5
        self.coefficients[0, 0, :, :] = c_major * np.concatenate((cos_coeff, sin_coeff))[:, None]
        self.coefficients[0, 0, 0, :] += offset
        self.coefficients = Parameter(torch.from_numpy(self.coefficients))
        self.wave_vectors = []
        self.phase_shifts = []
        # center and width dimensions
        for n in [n_center, n_width]:
            # first n+1 cos; second n sin (i.e. cos with phase shift)
            if self.periodic:
                wv = np.arange(0, n + 1)
            else:
                wv = np.arange(0, n + 1) * (1 - 1 / (2 * n))
            self.wave_vectors.append(np.concatenate((wv, wv[1:])))
            self.phase_shifts.append(np.concatenate((np.zeros(n + 1),
                                                     np.ones(n) / 4)))
        # pitch dimension (first n+1 cos; second n-1 sin; n = n_pitch / 2 for even n_pitch)
        self.wave_vectors.append(np.concatenate((np.arange(0, safe_int(n_pitch / 2) + 1) / n_pitch,
                                                 np.arange(1, safe_int(n_pitch / 2)) / n_pitch)))
        self.phase_shifts.append(np.concatenate((np.zeros(safe_int(n_pitch / 2) + 1),
                                                 np.ones(safe_int(n_pitch / 2) - 1) / 4)))
        # to torch
        self.wave_vectors = [torch.from_numpy(wv) for wv in self.wave_vectors]
        self.phase_shifts = [torch.from_numpy(ps) for ps in self.phase_shifts]

        # mixture model
        # log joint has shape (n_pieces, n_clusters, n_transpositions) and equals p(piece | cluster, transposition),
        # which is proportional to the joint p(piece, cluster, transposition) when assuming uniform priors over clusters
        # and transpositions; the probability for a piece is a DENSITY because it comes from an average Dirichlet, i.e.
        # it is not normalised and can be larger than one (positive log)
        self.log_joint = None
        self.positions = None
        self.log_samples = None
        self.coords = None
        self.piece_weights = None
        self.loss = None

    def set_data(self, scapes=None, n_samples=None, positions=None, samples=None, coords=None, piece_weights=None):
        """
        Set the pieces to use for training or for computing assignments. Provide either scapes and the resolution, or
        values that were already sampled from scapes.

        :param scapes: list of pitch scapes; they have to be normalised and non-zero, i.e. created with `prior_counts=1,
         normalise=True` (or another positive prior)
        :param n_samples: resolution, the number of points in time at which windows start and end
        :param positions: array of shape (N, 2) with center and width of N windows, relative to the duration of the piece
        :param samples: array of shape (number of pieces, N, number of pitch classes) with the corresponding distributions
        :param coords: coordinates for plotting (not used by the model)
        :param piece_weights: weight of each piece in training (default: all the same)
        """
        if not ((scapes is None) == (n_samples is None)) or \
                not ((positions is None) == (samples is None) == (coords is None)) or \
                ((scapes is None) == (positions is None)):
            raise ValueError("Please specify EITHER 'scapes' and 'n_samples' OR 'positions', 'samples' and 'coords'")
        if scapes is not None:
            positions, samples, coords = multi_sample_pitch_scapes(scapes=scapes, n_samples=n_samples)
        if not np.all(samples > 0) or not np.allclose(samples.sum(axis=2), 1):
            raise ValueError("The model describes pitch-class distributions, which have to be normalised and non-zero. "
                             "Create the pitch scapes with prior_counts=1 and normalise=True.")
        # get dimensions
        (n_positions, n_dims) = positions.shape
        (n_pieces, n_positions_, n_pitches) = samples.shape
        # store
        self.positions = torch.from_numpy(positions.copy())
        # check consistency
        assert n_dims == 2, f"{n_dims}"
        assert n_pitches == self.n_pitch, f"{n_pitches} | {self.n_pitch}"
        assert n_positions == n_positions_, f"{n_positions} | {n_positions_}"
        # check and assign weights
        if piece_weights is not None:
            assert piece_weights.shape == (n_pieces,), f"{piece_weights.shape} == {n_pieces}"
            self.piece_weights = torch.from_numpy(piece_weights.copy())
        else:
            self.piece_weights = None
        # results for previous data are not valid anymore
        self.log_joint = None
        # store log of samples (this is all that is needed for computing the likelihood)
        self.log_samples = torch.from_numpy(np.log(samples)).reshape(n_pieces, n_positions * n_pitches)

    def set_coefficients(self, cluster_idx, coefficients):
        """
        Set the Fourier coefficients of a cluster. They may have a different resolution than those of the model.

        :param cluster_idx: index of the cluster
        :param coefficients: array of shape (2 * n_center + 1, 2 * n_width + 1, number of pitch classes)
        """
        def shared_indices(n, other_n):
            """Indices of the cosine (0, ..., n) and sine (n + 1, ..., 2 n) terms that exist in both resolutions"""
            order = min(n, other_n)
            return [np.concatenate((np.arange(order + 1), k + np.arange(1, order + 1))) for k in [n, other_n]]

        other_n_center, other_n_width = [safe_int((size - 1) / 2) for size in coefficients.shape[:2]]
        center, other_center = shared_indices(self.n_center, other_n_center)
        width, other_width = shared_indices(self.n_width, other_n_width)
        with torch.no_grad():
            self.coefficients[center[:, None], width[None, :], :, cluster_idx] = torch.as_tensor(
                coefficients[other_center[:, None], other_width[None, :]])

    def new(self,
            clone=None,
            n_center=None,
            n_width=None,
            n_clusters=None,
            n_pitch=None,
            clone_noise=1e-8,
            **kwargs):
        """
        Create a new model from this one, for splitting clusters or increasing the resolution. The parameters are copied,
        data have to be provided again with :meth:`set_data`.

        :param clone: list with the number of copies of each cluster, for instance `[2, 1]` for splitting the first of two
         clusters into two and keeping the second (default: keep all)
        :param n_center: see :class:`PitchScapeMixtureModel` (default: as in this model)
        :param n_width: see :class:`PitchScapeMixtureModel` (default: as in this model)
        :param n_clusters: number of clusters (determined by `clone`)
        :param clone_noise: magnitude of random noise added to the parameters, so that copies can develop differently
        :param kwargs: passed on to :class:`PitchScapeMixtureModel`
        :return: new model
        """
        if n_pitch is not None and n_pitch != self.n_pitch:
            raise ValueError(f"Changing the number of pitches is not supported (n_pitch={n_pitch} does not match value "
                             f"of model: {self.n_pitch})")
        # new model is of the same kind, unless specified otherwise
        kwargs = {**dict(periodic=self.periodic), **kwargs}
        # initialise new model
        if n_center is None:
            n_center = self.n_center
        if n_width is None:
            n_width = self.n_width
        if n_pitch is None:
            n_pitch = self.n_pitch
        if clone is None:
            if n_clusters is None:
                n_clusters = self.n_clusters
            clone = np.ones(n_clusters, dtype=int)
        else:
            if n_clusters is None:
                n_clusters = safe_int(np.sum(clone))
            elif np.sum(clone) != n_clusters:
                raise ValueError(f"The total number of clusters to create by cloning (sum of 'clone') must equal the "
                                 f"number of initialised clusters. But we have n_clusters={n_clusters} and "
                                 f"clone={clone}")
        new_model = PitchScapeMixtureModel(n_center=n_center,
                                           n_width=n_width,
                                           n_clusters=n_clusters,
                                           n_pitch=n_pitch,
                                           **kwargs)
        # set coefficients
        clone_indices = [clone_index
                         for clone_index, clone_multiplicity in enumerate(clone)
                         for _ in range(clone_multiplicity)]
        assert len(clone_indices) == n_clusters, f"{n_clusters}, {clone_indices}"
        for to_idx, from_idx in enumerate(clone_indices):
            coef = self.coefficients[:, :, :, from_idx].data.numpy()
            new_model.set_coefficients(cluster_idx=to_idx,
                                       coefficients=coef + np.random.uniform(-clone_noise, clone_noise, coef.shape))
        return new_model

    def log_joint_pdf(self, log_samples, log_f):
        """
        Returns (the log of) p(piece | cluster, transposition); assuming uniform prior over clusters and transpositions,
        this is proportional to the joint p(piece, cluster, transposition).

        The log-density of a Dirichlet distribution with parameters a is sum_i (a_i - 1) log x_i + const(a). Summing over
        all positions thus is a matrix product. Instead of transposing the pieces, the model is transposed in the
        opposite direction.

        :param log_samples: array of shape (n_pieces, n_positions * n_pitches)
        :param log_f: array of shape (n_positions, n_pitches, n_clusters)
        :return: array of shape (n_pieces, n_clusters, n_transpositions)
        """
        alpha = log_f.exp()
        # normalisation does not depend on transposition
        const = (torch.lgamma(alpha.sum(dim=1)) - torch.lgamma(alpha).sum(dim=1)).sum(dim=0)
        # shape: (n_positions, n_pitches, n_clusters, n_transpositions)
        alpha = torch.stack([alpha.roll(shifts=-idx, dims=1) for idx in range(self.n_pitch)], dim=3)
        log_joint = log_samples @ (alpha - 1).reshape(log_samples.shape[1], self.n_clusters * self.n_pitch)
        return log_joint.reshape(-1, self.n_clusters, self.n_pitch) + const[None, :, None]

    def log_assignments(self):
        """Logarithm of :meth:`assignments`"""
        self._ensure_log_joint()
        # marginalise out cluster and transposition to get piece likelihood
        # (ignore constant priors fo cluster and transposition as they cancel out in the division below)
        piece_log_like = self.log_joint.logsumexp(dim=(1, 2), keepdim=True)
        # divide (log-minus) joint by piece likelihood to get assigment (cluster and transposition) probability
        # for each piece
        return (self.log_joint - piece_log_like).data.cpu().numpy()

    def _ensure_log_joint(self):
        """Evaluate the model if this was not done since the data were set"""
        if self.log_joint is None:
            with torch.no_grad():
                self.log_likelihood()

    def assignments(self):
        """
        Probability of each piece belonging to each cluster in each transposition. This can also be used for new pieces
        after providing them with :meth:`set_data`.

        :return: array of shape (number of pieces, number of clusters, number of transpositions), which sums to one for
         each piece. A transposition of t means that pitch class p of the piece corresponds to p + t in the cluster.
        """
        return np.exp(self.log_assignments())

    def piece_log_like(self):
        """
        Log-likelihood of each piece (normalised by the number of windows). This measures how well the model describes a
        piece and can be compared between models, also for pieces that were not used for training.
        """
        self._ensure_log_joint()
        # marginalise out cluster and transposition to get piece likelihood
        piece_log_like = self.log_joint.logsumexp(dim=(1, 2)).data.cpu().numpy() - np.log(self.n_clusters * self.n_pitch)
        return piece_log_like

    def cluster_entropy(self):
        """Entropy of the distribution over pieces for each cluster, which is higher for clusters with more pieces"""
        self._ensure_log_joint()
        # compute the expected piece log-likelihood per cluster, or cluster entropy:
        # sum p(piece | cluster) log p(piece | cluster)

        # only include pieces that have a non-zero weight
        if self.piece_weights is not None:
            include = np.logical_not(np.isclose(self.piece_weights.data.cpu().numpy(), 0, atol=1e-50))
            piece_weights = self.piece_weights[include]
            log_joint = self.log_joint[include]
        else:
            piece_weights = torch.ones(self.log_joint.shape[0])
            log_joint = self.log_joint
        # marginalise out transposition to get p(piece, cluster)
        piece_log_like = log_joint.logsumexp(dim=(2,)) - np.log(self.n_pitch)
        # multiply by piece weight
        piece_log_like = piece_log_like * piece_weights[:, None]
        # marginalise out piece to get p(cluster) and normalise to get p(piece | cluster)
        piece_log_like -= piece_log_like.logsumexp(dim=(0,)) - torch.log(piece_weights.sum())
        # compute entropy
        entropy = -(piece_log_like.exp() * piece_log_like).sum(dim=(0,))
        return entropy.data.cpu().numpy()

    def f(self, positions, positive=True, normalise=True, log_rep=False):
        """
        returns the function value described by Fourier coefficients of the model at the specified positions

        :param positions: array of shape (n_data, 2) or (n_data, n_pitch, 3)
        :param positive: whether to apply exp to make output positive (default: True)
        :param normalise: whether to normalise along pitch dimensions (default: True)
        :param log_rep: whether to return result in log representation (default: False)
        :return: array of shape (n_data, n_pitch, n_clusters) with function values
        """
        if len(positions.shape) == 2 and positions.shape[1] == 2:
            n_data = positions.shape[0]
            # add pitch dimension
            full_positions = np.empty((n_data, self.n_pitch, 3))
            full_positions[:, :, 0] = positions[:, None, 0]
            full_positions[:, :, 1] = positions[:, None, 1]
            full_positions[:, :, 2] = np.arange(self.n_pitch)[None, None, :]
            full_positions = torch.from_numpy(full_positions)
        elif len(positions.shape) == 3 and positions.shape[1] == self.n_pitch and positions.shape[2] == 3:
            # full positions
            n_data = positions.shape[0]
            full_positions = positions
        else:
            raise ValueError(
                f"Positions should have shape (n_data, 2) or (n_data, n_pitch, 3) with n_pitch={self.n_pitch}, but "
                f"found a shape of {positions.shape}.")
        # reshape from point_position x pitch_position x dimension to point_and_pitch_position x dimension
        full_positions = full_positions.view(n_data * self.n_pitch, 3)
        # compute phases
        phases = [full_positions[:, None, dim] * self.wave_vectors[dim][None, :] + self.phase_shifts[dim][None, :]
                  for dim in range(3)]
        # compute amplitudes
        amplitudes = [torch.cos(2 * np.pi * ph) for ph in phases]
        amplitudes = amplitudes[0][:, :, None, None] * amplitudes[1][:, None, :, None] * amplitudes[2][:, None,
                                                                                         None, :]
        # multiply coefficients and sum up
        amplitudes = (self.coefficients[None, ...] * amplitudes[..., None]).sum(dim=(1, 2, 3))
        # reshape
        amplitudes = amplitudes.view(n_data, self.n_pitch, self.n_clusters)
        # make positive and apply log (if requested)
        if positive and not log_rep:
            amplitudes = amplitudes.exp()
        if not positive and log_rep:
            amplitudes = amplitudes.log()
        # normalise (if requested)
        if normalise:
            if log_rep:
                amplitudes = amplitudes - amplitudes.logsumexp(dim=1, keepdim=True)
            else:
                amplitudes = amplitudes / amplitudes.sum(dim=1, keepdim=True)
        return amplitudes

    def log_likelihood(self, batch=None):
        """
        Compute the (cross-entropy normalised) log-likelihood of the data and update the log-joint of all pieces in the
        batch.

        :param batch: boolean array indicating the pieces to use (default: all)
        """
        n_pieces = self.log_samples.shape[0]
        n_positions = self.positions.shape[0]
        n_transpositions = self.n_pitch
        # use all data if batch was not provided
        if batch is None:
            batch = np.ones(n_pieces, dtype=bool)
        # exclude pieces with zero weight from batch
        if self.piece_weights is not None:
            batch = np.logical_and(batch, np.logical_not(np.isclose(self.piece_weights.data.cpu().numpy(),
                                                                    0,
                                                                    atol=1e-50)))
        eff_n_pieces = batch.sum()
        if eff_n_pieces == 0:
            raise ValueError("Cannot compute log-likelihood: empty batch and/or only zero weights")
        # allocate model log-joint if shape does not match
        if self.log_joint is None or self.log_joint.shape != (n_pieces, self.n_clusters, n_transpositions):
            self.log_joint = torch.from_numpy(np.full((n_pieces, self.n_clusters, n_transpositions), np.nan))
        # compute log joint for this batch
        log_f = self.f(self.positions, positive=True, normalise=False, log_rep=True)
        total_log_joint = self.log_joint_pdf(log_samples=self.log_samples[batch], log_f=log_f)
        # normalise by number of samples per piece
        total_log_joint = total_log_joint / n_positions
        # assign total log-joint (of this evaluation) to corresponding entries in model's log-joint
        self.log_joint[batch] = total_log_joint.detach()
        # marginalise out latent variables (cluster and tranposition) to get log likelihood per piece
        # take product (i.e. sum in log representation) for log likelihood;
        # normalise to get cross-entropy
        piece_log_like = total_log_joint.logsumexp(dim=(1, 2)) - np.log(self.n_clusters * n_transpositions)
        if self.piece_weights is None:
            eff_piece_weight_sum = eff_n_pieces
        else:
            # compute effective piece weight
            eff_piece_weight_sum = self.piece_weights.sum()
            # weight piece log-like (weighted cross-entropy)
            piece_log_like = piece_log_like * self.piece_weights[batch]
        # multiply piece likelihoods (log-sum) and normalise (log-divide; root in dirict representation)
        # by number of data points (effective number of pieces and positions per piece)
        data_log_like = piece_log_like.sum() / eff_piece_weight_sum
        if np.isnan(data_log_like.data.cpu().numpy()):
            raise RuntimeWarning("Encounterd nan in data log-likelihood")
        return data_log_like

    def closure(self, batch=None):
        """Compute the loss (negative log-likelihood) and its gradient for the optimiser"""
        self.zero_grad()
        loss = -self.log_likelihood(batch=batch)
        loss.backward()
        return loss

    def optimize(self, init_lr=0, final_lr=1e-2, lr_beta=0.99,
                 n_batches=1, max_epochs=np.inf, latency=100, delta=1.,
                 progress=True, same_line=True, restore_best=True):
        """
        Train the model on the data provided with :meth:`set_data`. Training stops when the loss improved by no more than
        `delta` during the last `latency` epochs.

        :param init_lr: initial learning rate (see :class:`~pitchscapes_clustering.optimization.WarmAdam`)
        :param final_lr: final learning rate
        :param lr_beta: how slowly to change from the initial to the final learning rate (between 0 and 1)
        :param n_batches: number of batches into which the pieces are divided
        :param max_epochs: maximum number of epochs
        :param latency: number of epochs over which the improvement is measured
        :param delta: minimum improvement for continuing; smaller values train longer
        :param progress: whether to print the progress
        :param same_line: whether to overwrite the progress of the previous epoch
        :param restore_best: whether to use the parameters with the lowest loss (True) or the last ones (False)
        """
        # initialise optimizer
        optimizer = WarmAdam(self.parameters(), init_lr=init_lr, lr=final_lr, lr_beta=lr_beta)
        # training
        self.loss = []
        batch_ids = random_batch_ids(n_data=self.log_samples.shape[0], n_batches=n_batches)
        epoch_idx = 0
        start_time = datetime.now()
        if same_line:
            def short(n, prec=5):
                return np.format_float_positional(n, precision=prec)
        else:
            def short(n):
                return n
        best_state_dict = None
        best_loss = np.inf
        while True:  # epoch loop
            epoch_idx += 1
            if max_epochs is not None and epoch_idx > max_epochs:
                break
            self.loss.append([])
            if restore_best:
                # The loss is evaluated before each update, so it belongs to the parameters at the start of the epoch
                # (exactly so for n_batches=1). Copy values, as state_dict() returns references that keep changing.
                epoch_state_dict = {key: val.clone() for key, val in self.state_dict().items()}
            if progress and not same_line:
                print(f"epoch {epoch_idx}")
            for batch_idx in range(n_batches):  # batch loop
                it = len(self.loss[-1]) + 1
                if progress and not same_line:
                    print(f"    batch {it}/{n_batches}")
                self.loss[-1].append(optimizer.step(closure=lambda: self.closure(batch_ids == batch_idx)).item())
                if progress and not same_line:
                    print(f"        batch loss: {short(self.loss[-1][-1])}")
                    print(f"        time elapsed {datetime.now()-start_time}")
                # same line output
                if progress and same_line:
                    clear_output(wait=True)
                    print(f"\repoch {epoch_idx} | "
                          f"batch {it}/{n_batches} | "
                          f"time elapsed {datetime.now()-start_time} | "
                          f"batch loss: {short(self.loss[-1][-1])}", end="")
            if progress:
                if same_line:
                    print(f" | epoch loss: {short(np.mean(self.loss[-1]))}", end="")
                else:
                    print(f"    epoch loss: {short(np.mean(self.loss[-1]))}")
            if restore_best:
                epoch_loss = np.mean(self.loss[-1])
                if epoch_loss < best_loss:
                    best_loss = epoch_loss
                    best_state_dict = epoch_state_dict
            if epoch_idx > latency:
                d = np.mean(self.loss[-1]) - np.mean(self.loss[-latency - 1])
                if progress:
                    if same_line:
                        print(f" | delta[{latency}]: {short(d)}", end="")
                    else:
                        print(f"    delta[{latency}]: {short(d)}")
                if -d <= delta:
                    break
        if restore_best:
            if best_state_dict is None:
                raise RuntimeError("Cannot restore the best parameters, because the loss was never a valid number.")
            self.load_state_dict(best_state_dict)
            # update assignments etc. to the restored parameters
            with torch.no_grad():
                self.log_likelihood()
        if progress and same_line:
            print("")

    def get_samples(self, n_samples, positive=True, normalise=True, log_rep=False):
        """
        Evaluate all clusters on a uniform grid, see :meth:`f` for the parameters.

        :param n_samples: resolution, the number of points in time at which windows start and end
        :return: array of shape (N, number of pitch classes, number of clusters) and coordinates for plotting
        """
        positions, coords = coords_from_times(np.linspace(0, 1, n_samples), center_width=True, coords=True)
        with torch.no_grad():
            samples = self.f(positions=positions, positive=positive, normalise=normalise, log_rep=log_rep)
        return samples.cpu().numpy(), coords

    def cluster(self, idx):
        """The cluster with the given index as a scape, for instance for a key-scape plot"""
        return ScapeWrapper(self, idx)

    def clusters(self):
        """Iterate over all clusters as scapes"""
        for idx in range(self.n_clusters):
            yield self.cluster(idx)
