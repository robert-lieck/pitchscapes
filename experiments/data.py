"""
Read the Distant Listening Corpus into one file with pitch-class counts and local keys per piece.

    python experiments/data.py distant_listening_corpus-v3.1.zip pieces.pkl
"""
import pickle
import re
import sys
import zipfile
from fractions import Fraction

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

BAROQUE = ['corelli', 'bach_en_fr_suites', 'bach_solo', 'couperin_concerts', 'couperin_clavecin', 'handel_keyboard',
           'scarlatti_sonatas', 'pergolesi_stabat_mater']
CLASSICAL = ['cpe_bach_keyboard', 'wf_bach_sonatas', 'jc_bach_sonatas', 'kozeluh_sonatas', 'mozart_piano_sonatas',
             'pleyel_quartets', 'beethoven_piano_sonatas', 'ABC']
DEGREES = dict(i=0, ii=1, iii=2, iv=3, v=4, vi=5, vii=6)
SCALES = [(0, 2, 4, 5, 7, 9, 11), (0, 2, 3, 5, 7, 8, 10)]  # major, natural minor
NOTES = dict(C=0, D=2, E=4, F=5, G=7, A=9, B=11)


def to_float(x):
    try:
        return float(x) if isinstance(x, (int, float)) else float(Fraction(x))
    except ValueError:
        return np.nan


def parse_global_key(key):
    return (NOTES[key[0].upper()] + key.count('#') - key[1:].count('b')) % 12, int(key[0].islower())


def parse_local_key(roman, tonic, minor):
    """'ii/VI' means: ii of VI of the global key. Returns the tonic and whether it is minor."""
    for part in reversed(roman.split('/')):
        accidentals, numeral = re.fullmatch(r'([#b]*)([ivIV]+)', part).groups()
        tonic = (tonic + SCALES[minor][DEGREES[numeral.lower()]] + accidentals.count('#') - accidentals.count('b')) % 12
        minor = int(numeral.islower())
    return tonic, minor


def get_work(corpus, piece):
    for pattern in [r'BWV\d+', r'c\d\d(?=n)', r'op\d+n\d+', r'\d+op\d+no\d+', r'n\d+op[\d-]+', r'wq\d+', r'[^_-]+']:
        match = re.match(pattern, piece)
        if match:
            return f"{corpus}/{match[0]}"
    return f"{corpus}/{piece}"


def counts_from_notes(onset, duration, pitch):
    """Number of sounding notes per pitch class between any two note on- or offsets (same as reader.chordify)."""
    times = np.unique(np.concatenate([onset, onset + duration]))
    changes = np.zeros((len(times), 12))
    np.add.at(changes, (np.searchsorted(times, onset), pitch % 12), 1)
    np.add.at(changes, (np.searchsorted(times, onset + duration), pitch % 12), -1)
    return times, changes.cumsum(axis=0)[:-1]


def read(zip_file, name):
    corpus, _, file = name.partition('/harmonies/')
    piece = file[:-len('.harmonies.tsv')]
    with zipfile.ZipFile(zip_file) as z:
        try:
            notes = pd.read_csv(z.open(f"{corpus}/notes/{piece}.notes.tsv"), sep='\t', low_memory=False)
        except KeyError:
            return name, "no notes"
        labels = pd.read_csv(z.open(name), sep='\t', low_memory=False)
    if 'localkey' not in labels or 'globalkey' not in labels:
        return name, "no local key"
    notes = pd.DataFrame(dict(onset=notes.quarterbeats.map(to_float),
                              duration=notes.duration_qb.map(to_float),
                              pitch=notes.midi)).dropna()
    notes = notes[notes.duration > 0]
    if not len(notes):
        return name, "no notes"
    # rounding avoids tiny time slots due to floating point errors
    times, counts = counts_from_notes(notes.onset.to_numpy().round(6), notes.duration.to_numpy().round(6),
                                      notes.pitch.to_numpy(int))
    if times[-1] - times[0] < 16:
        return name, "too short"
    labels = pd.DataFrame(dict(time=labels.quarterbeats.map(to_float), key=labels.localkey,
                               globalkey=labels.globalkey)).dropna().sort_values('time', kind='stable')
    if not len(labels):
        return name, "no local key"
    if labels.globalkey.nunique() != 1:
        return name, "several global keys"
    tonic, minor = parse_global_key(labels.globalkey.iloc[0])
    keys = np.array([parse_local_key(k, tonic, minor) for k in labels.key])
    start = np.concatenate([[True], np.any(keys[1:] != keys[:-1], axis=1)])
    return name, dict(corpus=corpus, piece=piece, work=get_work(corpus, piece), times=times, counts=counts,
                      tonic=tonic, minor=minor,
                      # start time, tonic, is minor
                      keys=np.column_stack([labels.time.to_numpy()[start], keys[start]]))


if __name__ == '__main__':
    zip_file, out_file = sys.argv[1:]
    with zipfile.ZipFile(zip_file) as z:
        names = sorted(n for n in z.namelist() if '/harmonies/' in n and n.endswith('.harmonies.tsv'))
    results = Parallel(n_jobs=4)(delayed(read)(zip_file, n) for n in names)
    pieces = [r for _, r in results if isinstance(r, dict)]
    skipped = pd.Series([r for _, r in results if isinstance(r, str)]).value_counts()
    print(f"{len(names)} files, {len(pieces)} pieces, {len({p['work'] for p in pieces})} works; skipped:\n{skipped}")
    print(pd.Series([p['corpus'] for p in pieces]).value_counts().to_string())
    print("Baroque pieces:", sum(p['corpus'] in BAROQUE for p in pieces))
    with open(out_file, 'wb') as f:
        pickle.dump(pieces, f)
