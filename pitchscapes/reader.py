"""
Reading pieces and computing pitch-class counts and pitch scapes from them.

:func:`get_pitch_scape` does everything in one step. The separate steps are: reading notes from a file (:func:`read`),
cutting them into time slots in which the sounding notes do not change (:func:`chordify`), and counting pitch classes in
these time slots (:func:`pitch_class_counts`).
"""
from collections import namedtuple
from itertools import product
from warnings import warn

import numpy as np
import music21

from .scapes import PitchScape
from .util import sample_scape_grid


Event = namedtuple("Event", "time duration data")


def read_midi_mido(file):
    """
    Read notes with onset and duration from MIDI file. Time is specified in beats.

    :param file: path to MIDI file
    :return: sorted list of pitch Events
    """
    import mido
    mid = mido.MidiFile(file)
    piece = []
    ticks_per_beat = mid.ticks_per_beat
    for track_id, t in enumerate(mid.tracks):
        time = 0
        track = []
        end_of_track = False
        active_notes = {}
        for msg in t:
            time += msg.time / ticks_per_beat
            if msg.type == 'end_of_track':
                # check for end of track
                end_of_track = True
            else:
                if end_of_track:
                    # raise if events occur after the end of track
                    raise ValueError("Received message after end of track")
                elif msg.type == 'note_on' or msg.type == 'note_off':
                    # only read note events
                    note = (msg.note, msg.channel)
                    if msg.type == 'note_on' and msg.velocity > 0:
                        # note onset
                        if note in active_notes:
                            raise ValueError(f"{note} already active")
                        else:
                            active_notes[note] = (time, msg.velocity)
                    else:
                        # that is: msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0)
                        # note offset
                        if note in active_notes:
                            onset_time = active_notes[note][0]
                            note_duration = time - active_notes[note][0]
                            # append to track
                            track.append(Event(time=onset_time,
                                               duration=note_duration,
                                               data=msg.note))
                            del active_notes[note]
                        else:
                            raise ValueError(f"{note} not active (time={time}, msg.type={msg.type}, "
                                             f"msg.velocity={msg.velocity})")
        piece += track
    return list(sorted(piece, key=lambda x: x.time))


def read(file):
    """
    Read notes with onset and duration from any file format supported by music21 (MIDI, MusicXML, ...). Time is specified
    in quarter notes.

    :param file: path to file
    :return: sorted list of pitch Events
    """
    events = []
    try:
        piece = music21.converter.parse(file)
    except Exception:
        raise RuntimeError(f"Could not read the file '{file}'")
    for part_id, part in enumerate(piece.parts):
        try:
            flatpart = part.flatten()
        except AttributeError:
            flatpart = part.flat
        for note in flatpart.notes:
            if isinstance(note, (music21.note.Note, music21.chord.Chord)):
                for pitch in note.pitches:
                    events.append(Event(data=int(pitch.ps),
                                        time=float(note.offset),
                                        duration=float(note.duration.quarterLength)))
            else:
                raise Warning(f"Encountered unknown MIDI stream object {note} (type: {type(note)}) "
                              f"while reading file '{file}'")
    return list(sorted(events, key=lambda e: e.time))


def chordify(piece):
    """
    Create time bins at note events (on- or offset). For each bin create a set of notes that are on.

    :param piece: List of pitch Events
    :return: list of Events (with start time and duration) with note sets
    """
    # create dictionary with time on- and offsets and events starting at a certain onset
    event_dict = {}
    for e in piece:
        # add onset and offset time slot
        if e.time not in event_dict:
            event_dict[e.time] = set()
        if e.time + e.duration not in event_dict:
            event_dict[e.time + e.duration] = set()
        # add event to onset time slot
        event_dict[e.time].add(e)
    # turn dict into ordered list of time-events pairs
    event_list = list(sorted(event_dict.items(), key=lambda item: item[0]))
    # take care of events that extend over multiple time slots
    active_events = set()
    for time, events in event_list:
        # from the active events (that started earlier) only keep those that reach into current time slot
        active_events = set(event for event in active_events if event.time + event.duration > time)
        # add these events to the current time slot
        events |= active_events
        # remember events that start with this slot to possibly add them in later slots
        active_events |= events
    # the last element should not contain any events as it was only created because the last event(s) ended at that time
    if event_list[-1][1]:
        raise ValueError(f"The last time slot should be empty but it contains: '{event_list[-1][1]}'. "
                         f"This is a bug (maybe due to floating point arithmetics?)")
    # turn dict into an ordered list of events with correct durations and combined event data
    return [Event(time=time, duration=next_time - time, data=frozenset([e.data for e in events]))
            for (time, events), (next_time, next_events) in zip(event_list, event_list[1:])]


def piano_roll(file, min_pitch=None, max_pitch=None, return_range=False, return_durations=False, reader=read):
    """
    Read a piece as a piano roll.

    :param file: path to file
    :param min_pitch: lowest pitch (MIDI number) in the piano roll (default: lowest pitch in the piece)
    :param max_pitch: highest pitch in the piano roll (default: highest pitch in the piece)
    :param return_range: also return an array with the pitches that correspond to the columns
    :param return_durations: also return an array with the durations of the time slots in quarter notes
    :param reader: function for reading the notes from the file, for instance :func:`read` or :func:`read_midi_mido`
    :return: boolean array with one row per time slot and one column per pitch; a tuple if additional outputs are requested
    """
    # read piece and chordify
    chordified = chordify(reader(file))
    assert len(chordified) > 0, "this piece seems to be empty"
    # get all occuring pitches
    all_pitches = frozenset.union(*[event.data for event in chordified])
    # get actual minimum and maximum pitch
    actual_min_pitch = min(all_pitches)
    actual_max_pitch = max(all_pitches)
    # check against requested values
    if min_pitch is None:
        min_pitch = actual_min_pitch
    else:
        if actual_min_pitch < min_pitch:
            raise ValueError(f"actual minimum pitch ({actual_min_pitch}) is smaller than requested value ({min_pitch}")
    if max_pitch is None:
        max_pitch = actual_max_pitch
    else:
        if actual_max_pitch > max_pitch:
            raise ValueError(f"actual maximum pitch ({actual_max_pitch}) is greater than requested value ({max_pitch}")
    assert max_pitch >= min_pitch  # safety check
    # allocate numpy array of appropriate size
    roll = np.zeros((len(chordified), max_pitch - min_pitch + 1), dtype=bool)
    # set multiple-hot for all time slices
    for time_idx, event in enumerate(chordified):
        if len(event.data) == 0:
            continue
        roll[time_idx, np.array(list(event.data)) - min_pitch] = True
    # construct return tuple
    ret = (roll,)
    if return_range:
        ret = ret + (np.arange(min_pitch, max_pitch + 1),)
    if return_durations:
        ret = ret + (np.array([event.duration for event in chordified]),)
    # return
    if len(ret) == 1:
        return ret[0]
    else:
        return ret


def pitch_class_counts_from_chordified(chordified):
    """
    Take a chordified piece and compute pitch class counts for each time slot.

    :param chordified: chordified piece
    :return: tuple of two numpy arrays: one of shape (N, 12) with with pitch-class counts for each time bin,
     and one of shape (N + 1,) with time boundaries
    """
    pitch_class_counts = np.zeros((len(chordified), 12))
    for time_idx, event in enumerate(chordified):
        for pitch in event.data:
            pitch_class_counts[time_idx][pitch % 12] += 1
    times = np.array([event.time for event in chordified] + [chordified[-1].time + chordified[-1].duration])
    return pitch_class_counts, times


def pitch_class_counts(file, reader=read):
    """
    Read pitch-class counts from a file.

    :param file: path to file
    :param reader: function for reading the notes from the file, for instance :func:`read` or :func:`read_midi_mido`
    :return: 2-tuple of numpy arrays with pitch-class counts and time boundaries
    """
    return pitch_class_counts_from_chordified(chordify(reader(file)))


def get_pitch_scape(file_path, **kwargs):
    """
    Load a pitch scape from file.

    :param file_path: file to load (any format that music21 can read)
    :param kwargs: passed on to :class:`~pitchscapes.scapes.PitchScape`; use `prior_counts=1, normalise=True` for the
     estimate from the paper
    :return: PitchScape object
    """
    pitch_counts, times = pitch_class_counts(file_path)
    return PitchScape(values=pitch_counts, times=times, **kwargs)


def sample_piece(n_samples,
                 file_path=None,
                 scape=None,
                 prior_counts=1.,
                 normalise=False):
    """
    Deprecated, because it adds prior counts in addition to those of the scape. Use :func:`sample_scape` or
    :func:`~pitchscapes.util.sample_scape_grid`.
    """
    warn("'sample_piece' is deprecated because it adds prior counts in addition to those of the scape. "
         "Use 'sample_scape' or 'util.sample_scape_grid'.", DeprecationWarning, stacklevel=2)
    if (file_path is None) == (scape is None):
        raise ValueError("Have to provide exactly one of 'file_path' and 'scape' as arguments")
    if file_path is not None:
        scape = get_pitch_scape(file_path, normalise=normalise)
    positions, samples, coords = sample_scape_grid(scape, n_samples)
    samples = samples + prior_counts
    return positions, samples / samples.sum(axis=1, keepdims=True), coords


def sample_density(n_time_intervals,
                   file_path=None,
                   scape=None,
                   **kwargs):
    """
    Sample a scape for equally sized, consecutive time intervals (the bottom row of a scape plot).

    :param n_time_intervals: the number of time intervals
    :param file_path: path to a file for reading a scape via get_pitch_scape (alternative to passing scape directly)
    :param scape: the scape to sample (alternative to providing file_path)
    :param kwargs: kwargs to pass to get_pitch_scape
    :return: array of samples (first dimension has size n_time_intervals)
    """
    if (file_path is None) == (scape is None):
        raise ValueError("Have to provide exactly one of 'file_path' and 'scape' as arguments")
    if file_path is not None:
        scape = get_pitch_scape(file_path, **kwargs)
    times = np.linspace(scape.min_time, scape.max_time, n_time_intervals + 1)
    samples = None
    for idx, (start, end) in enumerate(zip(times[:-1], times[1:])):
        val = scape[start, end]
        if samples is None:
            samples = np.zeros((n_time_intervals,) + val.shape)
        samples[idx, ...] = val
    return samples


def sample_scape(n_time_intervals,
                 file_path=None,
                 scape=None,
                 **kwargs):
    """
    Sample points from a scape on a uniform grid. The total time [min_time, max_time] is divided into n_time_intervals
    equally sized intervals. A sample for every possible combination of start and end time is collected and returned,
    ordered first by start time and then by end time.

    :param n_time_intervals: the number of time intervals
    :param file_path: path to a file for reading a scape via get_pitch_scape (alternative to passing scape directly)
    :param scape: the scape to sample (alternative to providing file_path)
    :param kwargs: kwargs to pass to get_pitch_scape
    :return: array of samples (first dimension has size n_time_intervals * (n_time_intervals + 1) / 2)
    """
    if (file_path is None) == (scape is None):
        raise ValueError("Have to provide exactly one of 'file_path' and 'scape' as arguments")
    if scape is not None:
        if kwargs:
            warn("Keyword arguments are ignored if you provide 'scape'")
    else:
        scape = get_pitch_scape(file_path, **kwargs)
    times = np.linspace(scape.min_time, scape.max_time, n_time_intervals + 1)
    samples = []
    for start, end in product(times, times):
        if start >= end:
            continue
        samples.append(scape[start, end])
    return np.array(samples)
