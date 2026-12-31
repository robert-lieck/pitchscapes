# Changelog

## Unreleased

**Separate packages**

- The clustering model is now in the `pitchscapes-clustering` package, so that `pitchscapes` does not require PyTorch. Old imports such as `pitchscapes.PitchScapeMixtureModel` keep working if it is installed.
- Drawing scape plots is now in the `scapeplot` package, which works with any data. All functions in `pitchscapes.plotting` are still there.
- `multi_sample_pitch_scapes` and `random_batch_ids`, which are only used by the model, moved from `pitchscapes.util` to `pitchscapes_clustering.model`.

**Changed results**

- `key_scape_plot` and the clustering model use the values exactly as defined by the pitch scape. Before, a prior count was added to those the pitch scape already has. To plot the estimate from the paper, create the pitch scape with `prior_counts=1, normalise=True`. The model requires this (or another positive prior).
- Clusters are not periodic in time anymore by default, as in the paper. Use `periodic=True` for the previous behaviour.
- `optimize(restore_best=True)` now really restores the best parameters.

**New**

- `keyfinding.projection_score`, an optional scoring function that does not favour minor keys in short time windows.
- `util.sample_scape_grid`, which replaces `util.sample_pitch_scape` and `reader.sample_piece`. These are deprecated because they add another prior count.
- Colours of keys have their own module `keycolours`.
- Training is faster, with the same results.
- Each package has its own documentation and examples.

**Fixed**

- `PitchScape(scape=...)` always raised an error.
- `key_legend(location='centre')` always raised an error.
- `PitchScapeMixtureModel.new` failed or copied wrong parameters if `n_center` and `n_width` were different.
- `PitchScapeMixtureModel.assignments` returned results for the previous pieces after setting new ones.
- The `offset` parameter of `PitchScapeMixtureModel` had no effect.
