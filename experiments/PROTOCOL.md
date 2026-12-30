# Experiment plan (tentative)

Written before any of these experiments were run. Deviations are listed at the end, not edited in above.

**Data.** [Distant Listening Corpus v3.1](https://doi.org/10.5281/zenodo.15150283) (CC BY 4.0): notes and expert labels,
including the local key. Pieces need note and local-key tables and at least 16 quarter notes. *Baroque* means: corelli,
bach_en_fr_suites, bach_solo, couperin_concerts, couperin_clavecin, handel_keyboard, scarlatti_sonatas,
pergolesi_stabat_mater. First endings are left out, as in the `quarterbeats` column.

**Settings are fixed in advance** and are those of the paper or the library: prior count 1, time in quarter notes,
Albrecht profiles, Euclidean distance, 50 time points, 5 Fourier orders in both time dimensions. Nothing is tuned.
Uncertainty: 95% intervals from resampling works (all movements of a work together).

## E1. Does the definition of the pitch scape matter for key finding?

Windows that lie inside one annotated local key are compared with the estimated key (all corpora).
Definitions: (a) paper: pitch-class density with prior 1; (b) library default: raw note counts with prior 1;
(c) the paper's estimate passed through the old sampling function, i.e. prior applied twice.
*Expectation:* (a) and (b) similar, (c) clearly worse. *Measure:* accuracy per work, by window length.

## E2. Do key colours follow the circle of fifths?

Same method as the original "colour problem": 10 intervals per piece, Jensen-Shannon distance, Isomap with 10 neighbours
and 3 dimensions, J.S. Bach (bach_en_fr_suites, bach_solo), no transposed copies.
*Measure:* rank correlation between distances of key centroids in the embedding and distance on (i) the circle of fifths
and (ii) the chromatic circle, with relative keys sharing a position. *Null:* permuted key labels.
Second, over all corpora: share of each Fourier component of the pitch-class distribution by window length.
*Expectation:* fifths clearly beat chromatic; the fifths component (5) dominates more in longer windows.

## E3. Do unsupervised prototypes recover expert modulation plans?

This is the claim of the 2020 paper, which was checked there by inspecting the prototypes. Baroque pieces.
1. *Number of prototypes and boundary condition.* Held-out log-likelihood per piece in 5-fold cross-validation (grouped by
   work) for 1, 2, 4 and 8 prototypes obtained by successive splits, with periodic time (library default) and the
   non-periodic scaling of the paper.
2. *Mode.* Agreement of the two-prototype split with the annotated global mode.
3. *Modulation plan.* Expert plan of a piece: local key relative to the tonic at 50 time points. Test whether prototypes
   differ in expert plans more than expected by chance, with cluster labels permuted within global mode (pseudo-F).
4. *Reading prototypes.* Key of the prototype, relative to its tonic, against the most common expert key of its pieces at
   each time point. Baseline: always the tonic.
5. *Stability.* Adjusted Rand index of the assignments between random seeds.

A negative result in 3 or 4 means that the prototypes are not validated as modulation plans, whatever they look like.

## E4. Does the main result hold on other pieces, and is it more than simple methods give?

Written after E3 and before running E4. E3 tested prototypes on the pieces they were trained on, and against one baseline.

**Test sets.**
(a) *Held-out:* the Baroque pieces, each with the cross-validation model that has not seen its work.
(b) *Transfer:* prototypes trained on all Baroque pieces, applied unchanged to the *Classical* pieces: cpe_bach_keyboard,
wf_bach_sonatas, jc_bach_sonatas, kozeluh_sonatas, mozart_piano_sonatas, pleyel_quartets, beethoven_piano_sonatas, ABC.
(c) *Replication:* cross-validation on the Classical pieces with exactly the settings of E3 (non-periodic).

**Primary measure:** share of time points at which the actual local key of the piece is named, for 8 prototypes and a
window of 1/5, using the transposition found by the model (post hoc in E3, now fixed). 2 and 4 prototypes are secondary.
Second measure: agreement of the mode of the assigned prototype (its full window) with the annotated mode of the piece.

**Compared with**
1. *annotated home key* at all time points (uses expert knowledge);
2. *estimated home key:* key of the full window of the piece (correlation) at all time points;
3. *k-means:* pieces transposed to the estimated tonic, square root of the same samples (Hellinger distance), same number of
   clusters, cluster centres read in the same way. Tests whether the mixture model is needed;
4. *piece itself:* key read from the window of 1/5 of the piece. Not a competitor, but shows what is lost by describing a
   piece by its type;
5. *upper limit:* the same number of groups made from the expert plans of the training pieces (k-modes); each piece gets
   the best-fitting group and its annotated tonic.

*Expectations:* the gain over the annotated home key gets smaller but stays positive on held-out pieces; mode agreement is
not better than the key finder on the whole piece; k-means is close to the mixture model; transfer works less well.
*What would count against the main claim:* no gain over the home key on held-out pieces, or no gain in the replication.
If k-means does as well, the claim is about pitch scapes and not about the mixture model.

## Deviations

- **E1b, added after seeing E1.** The paper's definition was *less* accurate than raw counts in short windows, against
  expectation. Hypothesis, derived analytically: mixing a distribution x with the uniform distribution u,
  x' = l x + (1 - l) u, turns the Euclidean score into |p|^2 - 2 l x.p + const, so for a strong prior (small l) the profile
  with the smaller norm |p| wins regardless of the music. The prior thus biases the *mode*, but not the choice between
  transpositions of one profile. Pearson correlation is exactly invariant under such mixing.
  Predictions: (i) with Euclidean distance the share of minor (or major) estimates drifts with window length far more than
  in the annotations; (ii) given the correct mode, tonic accuracy is unaffected; (iii) correlation gives identical
  estimates with and without prior and removes the disadvantage of the paper's definition.

- **E3, fixed before running it.** Cross-validation uses 25 instead of 50 time points to limit run time; the final models
  use 50. Training stops when the loss improves by less than 0.01 in 100 epochs (library default: 1, which can stop before
  new clusters have separated). Modulation plans are additionally tested with permutation within mode *and* corpus,
  because composers could differ in both. The key of a prototype at a time point is read from a window of 1/5 of the
  piece (and 1/10 for comparison), using correlation because of E1b; its tonic is the key of the full window.
- **E3, post hoc.** The first analysis read the tonic of a prototype from its full window, as planned. This fails for one
  of four prototypes, whose full window is closer to the dominant, so that its whole plan is shifted by a fifth. Two
  measures were added and are marked as post hoc: the tonic from the last fifth of the prototype, and a comparison of
  actual keys that uses the transposition found by the model, which needs no tonic at all.
