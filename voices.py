"""Builds scales and generates the main and second voice bar by bar."""

import random
from fractions import Fraction
from typing import NamedTuple

import numpy as np

from octaves import ALL_NOTES, OctaveLogic
from rhythm import RhythmGenerator
from tokenizer import parse_lilypond_token

MODE_HALF_STEPS = {"major": (2, 2, 1, 2, 2, 2, 1),
                   "minor": (2, 1, 2, 2, 1, 2, 2),
                   "harmonic_minor": (2, 1, 2, 2, 1, 3, 1)}

# circle of fifths: counterclockwise for major, clockwise for minor
CIRCLE_OF_FIFTHS_MAJOR = ("c", "f", "as", "ds", "gs", "cs", "fs", "b", "e", "a", "d", "g")
CIRCLE_OF_FIFTHS_MINOR = ("a", "e", "b", "fs", "cs", "gs", "ds", "as", "f", "c", "g", "d")


class ScaleBuilder:
    """provides the available notes for every root note and mode
    attributes:
        - mode_half_steps (dict) : half steps between scale degrees for each mode
        - all_scales (dict) : {mode: {root: scale}}, filled by build_all_scales()
        - all_notes (tuple) : the twelve chromatic note names in LilyPond style
        - all_notes_lookup (dict) : note name -> position in all_notes
        - circle_of_fifths_major, circle_of_fifths_minor (tuple) : the circle of fifths
        - circle_of_fifths_major_lookup, circle_of_fifths_minor_lookup (dict) : note -> position"""

    def __init__(self):
        self.mode_half_steps = MODE_HALF_STEPS
        self.all_scales = {mode: {} for mode in MODE_HALF_STEPS}

        self.all_notes = ALL_NOTES
        self.all_notes_lookup = {note: index for index, note in enumerate(ALL_NOTES)}

        self.circle_of_fifths_major = CIRCLE_OF_FIFTHS_MAJOR
        self.circle_of_fifths_major_lookup = {note: index for index, note in enumerate(CIRCLE_OF_FIFTHS_MAJOR)}
        self.circle_of_fifths_minor = CIRCLE_OF_FIFTHS_MINOR
        self.circle_of_fifths_minor_lookup = {note: index for index, note in enumerate(CIRCLE_OF_FIFTHS_MINOR)}

    def build_scale(self, root: str, half_steps: tuple) -> list[str]:
        """builds the scale of a root note
        args:
            - root (str) : the root note name
            - half_steps (tuple) : half steps between neighbouring degrees
        returns:
            - scale (list) : the scale, with the root as the first and the last element"""

        note_index = self.all_notes_lookup[root]
        scale = [root]
        for step in half_steps:
            note_index = (note_index + step) % 12
            scale.append(self.all_notes[note_index])
        return scale

    def build_all_scales(self) -> dict:
        """builds the scale of every root note in every mode
        returns:
            - self.all_scales (dict) : {mode: {root: scale}} for "major", "minor" and
              "harmonic_minor" and all twelve roots"""

        for mode, half_steps in self.mode_half_steps.items():
            for root in self.all_notes:
                self.all_scales[mode][root] = self.build_scale(root, half_steps)
        return self.all_scales

    def relative_scales(self, mode: str, root: str) -> dict:
        """finds the relative key of a root note (e.g. C major <-> A minor) and returns both scales
        args:
            - mode (str) : "major" or "minor"
            - root (str) : the root note of the starting key
        returns:
            - (dict) : {"major": major scale, "minor": minor scale}"""

        self.build_all_scales()
        if mode == 'minor':
            minor_scale = self.all_scales[mode][root]
            position = self.circle_of_fifths_minor_lookup[root]
            major_root = self.circle_of_fifths_major[(12 - position) % 12]
            major_scale = self.all_scales["major"][major_root]
        else:
            major_scale = self.all_scales[mode][root]
            position = self.circle_of_fifths_major_lookup[root]
            minor_root = self.circle_of_fifths_minor[(12 - position) % 12]
            minor_scale = self.all_scales["minor"][minor_root]
        return {'major': major_scale, 'minor': minor_scale}

    def scale_for_mode(self, relative_scales: dict, mode: str) -> tuple[tuple, list[str]]:
        """picks the scale and its half steps for the current mode
        args:
            - relative_scales (dict) : output of relative_scales()
            - mode (str) : "major" or "minor"
        returns:
            - half_steps (tuple) : half steps between the degrees of the mode
            - scale (list) : the scale for the current bar"""

        scale = relative_scales[mode]
        half_steps = self.mode_half_steps[mode]
        return half_steps, scale


class MainVoiceGenerator(RhythmGenerator, ScaleBuilder, OctaveLogic):
    """creates the main voice by combining the rhythm logic of RhythmGenerator, the scales of
    ScaleBuilder and the octave choice of OctaveLogic, using a Markov transition matrix to pick
    the next scale degree
    attributes:
        - time_signature (tuple), durations (tuple) : inherited from RhythmGenerator
        - note_start_probabilities (np.array) : probability of each of the 8 degrees as a start
        - note_transitions (np.array) : 8 x 8 degree-to-degree transition matrix"""

    def __init__(self, transition_matrix, beats_per_bar, beat_unit, durations):
        RhythmGenerator.__init__(self, beats_per_bar, beat_unit, durations)
        OctaveLogic.__init__(self)

        self.note_start_probabilities = np.array([0.125] * 8)
        self.note_transitions = transition_matrix

    class MelodyResult(NamedTuple):
        melody: list
        note_names: list
        octave_marks: list
        durations: list
        key_points: list
        prev_note_index: int
        prev_note_name: str
        prev_octave_mark: str
        high_register_bars: int

    def _index_in_scale(self, note_name: str, scale: list, index_hint: int | None) -> int:
        """finds where the previous note sits in the (possibly new) scale
        args:
            - note_name (str) : name of the previous note
            - scale (list) : the scale of the current bar
            - index_hint (int | None) : the index the note had in the previous bar
        returns:
            - (int) : the hint if it still points to the same note, otherwise the first position
              of the note in the scale, or the scale note closest in pitch if it is missing"""

        if index_hint is not None and 0 <= index_hint < len(scale) and scale[index_hint] == note_name:
            return index_hint
        if note_name in scale:
            return scale.index(note_name)
        target_pitch = self.all_notes_lookup[note_name]
        return min(range(len(scale)),
                   key=lambda index: (abs(self.all_notes_lookup[scale[index]] - target_pitch), index))

    def generate_melody(self, initialize: bool, hand: str,
                        half_steps: tuple, scale: list,
                        prev_note_index=None, prev_note_name=None, prev_octave_mark=None,
                        high_register_bars=0) -> "MainVoiceGenerator.MelodyResult":
        """generates one bar of the main voice: picks durations, then the next scale degree with
        the Markov transition matrix (with extra rules for wavy movement and leaps), then its octave
        args:
            - initialize (bool) : True for the very first bar of the piece
            - hand (str) : "l" for left, "r" for right
            - half_steps (tuple), scale (list) : half steps between degrees and the notes of the scale
            - prev_note_index (None | int) : scale index of the last note of the previous bar
            - prev_note_name (None | str) : name of the last note of the previous bar
            - prev_octave_mark (None | str) : octave mark of the last note of the previous bar
            - high_register_bars (int) : how many bars in a row were mostly high
        returns:
            - MelodyResult (NamedTuple) : contains
                - melody (list) : the bar as LilyPond note tokens
                - note_names (list) : note names of the bar
                - octave_marks (list) : octave mark of every note
                - durations (list) : durations after the rhythmic rearranging
                - key_points (list) : 1 for notes that start a beat, 0 otherwise
                - prev_note_index, prev_note_name, prev_octave_mark : the last note, for the next bar
                - high_register_bars (int) : updated count of high bars in a row"""

        bar_length = Fraction(self.time_signature[0], self.time_signature[1])
        degrees = range(len(scale))

        # the note is tracked by its index, because the root appears twice in the scale (I and VIII)
        if initialize:
            prev_note_index = random.choices(degrees, weights=self.note_start_probabilities, k=1)[0]
            prev_note_name = scale[prev_note_index]
            prev_octave_mark = "'" if hand == 'r' else ""
        else:
            prev_note_index = self._index_in_scale(prev_note_name, scale, prev_note_index)

        octave_positions = self.octave_positions(scale)

        bar_tokens: list[str] = []
        note_names: list[str] = []
        octave_marks: list[str] = []
        bar_durations: list[str] = []
        self.bar_fill = Fraction(0)

        direction_history = []
        last_leap = 0
        highest_index_in_bar = -1

        # after three mostly high bars in a row, favour downward steps until the melody comes down
        # (a gentle pull instead of an octave jump, so the intervals of the line stay intact)
        pull_down = hand == 'r' and high_register_bars >= 3

        def moves_up(from_index, to_index):
            """True if the shorter way from one scale index to another goes up in pitch"""
            if from_index == to_index:
                return False
            if from_index < to_index:
                up_steps = sum(half_steps[from_index:to_index])
                down_steps = sum(half_steps[to_index:]) + sum(half_steps[:from_index])
            else:
                down_steps = sum(half_steps[to_index:from_index])
                up_steps = sum(half_steps[from_index:]) + sum(half_steps[:to_index])
            return up_steps <= down_steps

        while self.bar_fill != bar_length:
            self.bar_fill, duration = self.next_duration()
            if duration is None:
                break

            weights = np.array(self.note_transitions[prev_note_index], dtype=float)

            # wavy movement: after three steps in the same direction, favour turning back
            if len(direction_history) >= 3 and all(step == 1 for step in direction_history[-3:]):
                weights[prev_note_index + 1:] *= 0.15
            elif len(direction_history) >= 3 and all(step == -1 for step in direction_history[-3:]):
                weights[:prev_note_index] *= 0.15

            # after a leap, favour moving back in the opposite direction
            if abs(last_leap) >= 3:
                if last_leap > 0:
                    weights[prev_note_index:] *= 0.1
                    weights[:prev_note_index] *= 1.5
                else:
                    weights[:prev_note_index + 1] *= 0.1
                    weights[prev_note_index + 1:] *= 1.5

            # make it rarer to reach the bar's high point again
            if highest_index_in_bar != -1:
                weights[highest_index_in_bar:] *= 0.2

            if pull_down:
                for candidate_index in degrees:
                    if moves_up(prev_note_index, candidate_index):
                        weights[candidate_index] *= 0.3

            # steer the right hand away from notes above its range, so the octave clamp below
            # (which moves single notes down and changes their intervals) is rarely needed
            if hand == 'r':
                for candidate_index in degrees:
                    candidate_mark = self.choose_octave_in_scale(prev_octave_mark, prev_note_index,
                                                                 octave_positions[prev_note_index],
                                                                 candidate_index, octave_positions[candidate_index],
                                                                 half_steps, hand)
                    if candidate_mark == "'''":
                        weights[candidate_index] *= 0.05

            next_note_index = random.choices(degrees, weights=list(weights), k=1)[0]
            next_note_name = scale[next_note_index]

            if next_note_index > prev_note_index:
                direction_history.append(1)
            elif next_note_index < prev_note_index:
                direction_history.append(-1)
            else:
                direction_history.append(0)

            if next_note_index > highest_index_in_bar:
                highest_index_in_bar = next_note_index

            prev_note_octave = octave_positions[prev_note_index]
            next_note_octave = octave_positions[next_note_index]
            next_octave_mark = self.choose_octave_in_scale(prev_octave_mark, prev_note_index, prev_note_octave,
                                                           next_note_index, next_note_octave,
                                                           half_steps, hand)
            bar_durations.append(duration)
            octave_marks.append(next_octave_mark)
            note_names.append(next_note_name)
            bar_tokens.append(next_note_name + next_octave_mark + duration)
            last_leap = next_note_index - prev_note_index

            prev_note_name, prev_note_index, prev_octave_mark = next_note_name, next_note_index, next_octave_mark

        key_points, rearranged_durations = self.rearrange_bar(bar_durations)

        total_length = sum(Fraction(1, int(duration)) for duration in rearranged_durations)
        if total_length != bar_length:
            raise AssertionError(f"bar adds up to {total_length} instead of {bar_length}")

        # rebuild the tokens with the rearranged durations and keep the right hand below '''
        for index in range(len(bar_tokens)):
            note_name = note_names[index]
            duration = str(rearranged_durations[index])
            octave_mark = octave_marks[index]
            if octave_mark == "'''":
                safe_mark = "''" if hand == 'r' else ""
                bar_tokens[index] = note_name + safe_mark + duration
                octave_marks[index] = safe_mark
            else:
                bar_tokens[index] = note_name + octave_mark + duration

        high_note_count = sum(1 for mark in octave_marks if "''" in mark or "'''" in mark)

        if len(octave_marks) > 0 and (high_note_count / len(octave_marks)) > 0.5:
            high_register_bars += 1
        else:
            high_register_bars = 0

        return self.MelodyResult(melody=bar_tokens, note_names=note_names, octave_marks=octave_marks,
                                 durations=rearranged_durations, key_points=key_points,
                                 prev_note_index=prev_note_index, prev_note_name=prev_note_name,
                                 prev_octave_mark=prev_octave_mark, high_register_bars=high_register_bars)


class SecondVoiceGenerator:
    """generates a lower second voice for a finished main-voice bar: for every main-voice note it
    scores the possible second-voice notes by two-voice rules (consonance on strong beats, no
    parallel fifths or octaves, smooth melody, contrary motion) and picks one of the best
    attributes:
        - main_tokens (list) : the main voice bar as packed integer tokens
        - mode (str) : the mode of the bar (currently unused)
        - scales (dict) : scales keyed by "major" and "minor", used to turn degrees into note names
        - rhythmic_key_points (list) : 1 for notes that start a beat, 0 otherwise
        - rng (random.Random) : random number generator for the second voice"""

    # vertical = between the two voices, horizontal = along the second voice
    VERTICAL_MAX = 6      # candidates lie at most this many semitones from the main note in the step
                          # table; those on or above it are placed an octave lower, so the voices
                          # end up 1-12 semitones apart
    HORIZONTAL_MAX = 12   # range (in semitones) around the previous second-voice note used to pick candidates
    PREFERRED_LEAP = 7    # leaps larger than this (a fifth) count against a candidate
    MAX_LEAP = 12         # largest leap allowed between two neighbouring second-voice notes
    SCALE_STEPS_MINOR = {-12: 1, -11: 2, -9: 3, -7: 4, -5: 5, -4: 6, -2: 7,
                         0: 1, 2: 2, 3: 3, 5: 4, 7: 5, 8: 6, 10: 7,
                         12: 1, 14: 2, 15: 3, 17: 4, 19: 5, 20: 6, 22: 7}
    SCALE_STEPS_MAJOR = {-12: 1, -10: 2, -8: 3, -7: 4, -5: 5, -3: 6, -1: 7,
                         0: 1, 2: 2, 4: 3, 5: 4, 7: 5, 9: 6, 11: 7,
                         12: 1}
    # intervals between the voices in semitones (modulo 12); in two-voice writing the perfect
    # fourth (5) counts as a dissonance against the lower voice
    CONSONANT_INTERVALS = {0, 3, 4, 7, 8, 9}
    PERFECT_INTERVALS = {0, 7}
    DISSONANT_INTERVALS = {1, 2, 6, 10, 11}
    # penalties for scoring the candidates of each second-voice note (lower total = better)
    PENALTIES = {
        "parallel_perfect": 10,          # parallel fifths or octaves
        "dissonance_on_beat": 8,         # anything but a third, sixth, fifth or octave on a strong beat
        "consecutive_perfect": 4,        # fifths or octaves in a row by contrary motion
        "hidden_perfect": 3,             # similar motion into a fifth or octave, main voice leaping
        "tritone_or_seventh_leap": 4,
        "leap_above_preferred": 3,       # leap larger than PREFERRED_LEAP
        "double_leap_dissonance": 3,     # two leaps one way that add up to a dissonance
        "no_step_back": 2,               # no step in the opposite direction after a leap of a fifth or more
        "wide_spacing": 6,               # more than an octave below the main voice
        "not_contrary": 1,               # not in contrary motion to the main voice
        "outside_pool": 1.5,             # a degree outside the usual choices (above the previous second-voice note)
        "repeated_note": 0.5,            # repeated notes are tied, so the voice stands still
        "per_semitone": 0.15,            # smaller leaps are smoother
        "target_degree": -1,             # bonus: the degree preferred after the previous step
    }
    NEAR_BEST = 0.5   # candidates within this of the best score are picked at random, for variety
    STRONG_BEAT_DURATION = 4
    ALL_NOTES = ALL_NOTES

    def __init__(self, main_tokens, mode, relative_scales, rhythmic_key_points, rng=None):
        self.main_tokens = main_tokens
        self.mode = mode
        self.scales = relative_scales
        self.rhythmic_key_points = rhythmic_key_points
        self.rng = rng or random

    def _split_tokens(self) -> tuple[list, list, list]:
        """splits every packed token of the main voice into its parts
        returns:
            - degrees (list) : scale degree index of every note
            - octaves (list) : octave of every note, still including +10 for minor bars
            - durations (list) : LilyPond duration of every note"""

        octaves = [(token // 1000) - 1 for token in self.main_tokens]
        degrees = [(token % 1000) // 100 for token in self.main_tokens]
        durations = [token % 100 for token in self.main_tokens]
        return degrees, octaves, durations

    def generate_second_voice(self, previous: dict | None = None) -> tuple[list, dict]:
        """builds the second voice for the current bar: for each main-voice note it collects the
        candidate degrees (preferring contrary motion), places each 1-12 semitones below the main
        note (or, if needed, near the previous second-voice note), scores them with PENALTIES and
        picks one of the best; no leap is larger than MAX_LEAP
        args:
            - previous (dict | None) : the last notes of the previous bar, as returned by this
              method; None means this is the very first note of the piece
        returns:
            - second_tokens (list) : the second voice as packed integer tokens
            - previous (dict) : the last notes of this bar, for the next bar"""

        main_degrees, main_octaves, main_durations = self._split_tokens()
        second_tokens = []
        penalties = self.PENALTIES

        is_first_note = previous is None
        if not is_first_note:
            prev_second_step = previous["step"]              # used for the preferred degree
            prev_real_step = previous["real_step"]           # the actual melodic step, None at the start
            prev_second_degree = previous["second_degree"]
            prev_main_degree = previous["main_degree"]
            prev_second_pitch = previous["second_pitch"]
            prev_main_pitch = previous["main_pitch"]

        def recenter(step_table, degree, bound):
            """shifts a step table so that the given degree sits at key 0, then drops every entry
            that lies further than bound from it
            args:
                - step_table (dict) : signed half-tone steps -> scale degree
                - degree (int) : the degree (1-7) to put at key 0
                - bound (int) : the largest absolute key to keep
            returns:
                - (dict) : the shifted and trimmed step table, sorted by key"""

            offset = next(key for key, value in step_table.items() if value == degree and 0 <= key <= 12)
            shifted = {}
            for key, value in step_table.items():
                new_key = key - offset
                if abs(new_key) <= bound:
                    shifted[new_key] = value
            return dict(sorted(shifted.items()))

        def absolute_pitch(note_name, octave):
            """turns a note into one increasing number (note position + octave * 12), so two
            notes can be compared for which one sounds higher, also across major and minor bars
            args:
                - note_name (str) : note name from ALL_NOTES
                - octave (int) : octave of the note (number of apostrophes, without the minor flag)
            returns:
                - (int) : the absolute pitch"""

            return self.ALL_NOTES.index(note_name) + (octave + 1) * len(self.ALL_NOTES)

        def pick_octave_below(second_note_name, main_note_name, main_octave, preferred_second_octave):
            """starts from a preferred octave for the second-voice note and moves it down until
            the note sounds strictly lower than the main-voice note
            args:
                - second_note_name (str) : note name of the second-voice note
                - main_note_name (str) : note name of the main-voice note
                - main_octave (int) : octave of the main-voice note
                - preferred_second_octave (int) : first guess for the second-voice octave
            returns:
                - second_octave (int) : an octave that puts the second voice below the main voice"""

            main_pitch = absolute_pitch(main_note_name, main_octave)
            second_octave = preferred_second_octave
            while absolute_pitch(second_note_name, second_octave) >= main_pitch:
                second_octave -= 1
            return second_octave

        def place_below(second_note_name, second_step, main_note_name, main_octave):
            """places a second-voice note below the main note: second_step is its distance to the
            main note in the step table; a negative step is used as it is, a step of zero or more
            is moved an octave lower (e.g. main G4 and step -4 -> D#4, main G4 and step +3 -> A#3)
            args:
                - second_note_name (str) : note name of the second-voice note
                - second_step (int) : signed distance to the main note, in semitones
                - main_note_name (str), main_octave (int) : the main note
            returns:
                - second_octave (int) : the octave of the second-voice note"""

            main_pitch = absolute_pitch(main_note_name, main_octave)
            target_pitch = main_pitch + (second_step if second_step < 0 else second_step - 12)
            note_index = self.ALL_NOTES.index(second_note_name)
            preferred_octave = round((target_pitch - note_index) / 12) - 1
            # the target always matches the note name, so this only guards against spelling mismatches
            return pick_octave_below(second_note_name, main_note_name, main_octave,
                                     preferred_second_octave=preferred_octave)

        def place_near(second_note_name, reference_pitch, main_note_name, main_octave):
            """places a second-voice note in the octave closest to reference_pitch, but still below
            the main note; gives every degree a second placement to choose from when the main
            voice jumped far (the voices may then be more than an octave apart)
            returns:
                - second_octave (int) : the octave of the second-voice note"""

            note_index = self.ALL_NOTES.index(second_note_name)
            preferred_octave = round((reference_pitch - note_index) / 12) - 1
            return pick_octave_below(second_note_name, main_note_name, main_octave,
                                     preferred_second_octave=preferred_octave)

        for index in range(len(self.main_tokens)):
            main_degree_index = main_degrees[index]
            main_octave = main_octaves[index]
            main_duration = main_durations[index]

            main_is_minor = main_octave >= 10
            if main_is_minor:
                main_octave -= 10
                step_table = self.SCALE_STEPS_MINOR
                scale = self.scales['minor']
            else:
                step_table = self.SCALE_STEPS_MAJOR
                scale = self.scales['major']
            octave_offset = 11 if main_is_minor else 1

            main_degree = (main_degree_index % 7) + 1
            main_note_name = scale[main_degree_index % 7]

            if is_first_note:
                # start a sixth below the main voice
                second_degree = ((main_degree - 1 - 5) % 7) + 1
                second_note_name = scale[(second_degree - 1) % 7]
                second_octave = pick_octave_below(second_note_name, main_note_name, main_octave,
                                                  preferred_second_octave=main_octave)

                second_tokens.append((second_degree - 1) * 100
                                     + (second_octave + octave_offset) * 1000
                                     + main_duration)
                prev_main_degree, prev_second_degree = main_degree, second_degree
                prev_second_pitch = absolute_pitch(second_note_name, second_octave)
                prev_main_pitch = absolute_pitch(main_note_name, main_octave)
                prev_second_step = -5   # no real step yet: makes the next note prefer the fifth
                prev_real_step = None
                is_first_note = False
                continue

            main_based = recenter(step_table, main_degree, self.VERTICAL_MAX)
            prev_based = recenter(step_table, prev_second_degree, self.HORIZONTAL_MAX)

            highest_prev_key = max(prev_based.keys())
            target_degree = prev_based[highest_prev_key]

            occurrences = [key for key, value in main_based.items() if value == target_degree]
            start_key = min(occurrences, key=lambda key: abs(key)) if occurrences else 0

            keys_below_start = sorted((key for key in main_based if key <= start_key), reverse=True)
            chosen_keys = keys_below_start[:len(prev_based)]
            all_choices = {key: main_based[key] for key in sorted(chosen_keys)}

            target_degree = prev_based.get(0)
            occurrences = [key for key, value in all_choices.items() if value == target_degree]
            pivot = min(occurrences, key=lambda key: abs(key)) if occurrences else 0

            main_moved_down = prev_main_degree - main_degree > 0
            main_moved_up = main_degree - prev_main_degree > 0

            if main_moved_down:
                contrary = {key: value for key, value in all_choices.items() if key > pivot}
                parallel = {key: value for key, value in all_choices.items() if key <= pivot}
            elif main_moved_up:
                contrary = {key: value for key, value in all_choices.items() if key < pivot}
                parallel = {key: value for key, value in all_choices.items() if key >= pivot}
            else:
                contrary = all_choices
                parallel = {}

            if contrary:
                possible_choices = contrary
            elif parallel:
                possible_choices = parallel
            else:
                possible_choices = all_choices

            # after a small melodic step prefer the root, after a medium one the fifth, after a large one the seventh
            if abs(prev_second_step) in [1, 2]:
                target_degree = 1
            elif abs(prev_second_step) in [5, 6]:
                target_degree = 5
            elif abs(prev_second_step) in [10, 11]:
                target_degree = 7
            else:
                target_degree = None

            main_pitch = absolute_pitch(main_note_name, main_octave)
            is_strong_beat = (main_duration <= self.STRONG_BEAT_DURATION) or bool(self.rhythmic_key_points[index])

            def placed(candidate_degree, candidate_step=None):
                """(degree, note name, octave, pitch) of a candidate: placed 1-12 semitones below the
                main note by its step or, without a step, as close as possible to the previous
                second-voice note (still below the main note)"""
                name = scale[(candidate_degree - 1) % 7]
                if candidate_step is None:
                    octave = place_near(name, prev_second_pitch, main_note_name, main_octave)
                else:
                    octave = place_below(name, candidate_step, main_note_name, main_octave)
                return candidate_degree, name, octave, absolute_pitch(name, octave)

            def score(candidate, is_contrary, in_pool):
                """adds up the penalties of a candidate; lower is better"""
                degree, _, _, pitch = candidate
                leap = pitch - prev_second_pitch
                main_leap = main_pitch - prev_main_pitch
                interval = (main_pitch - pitch) % 12
                prev_interval = (prev_main_pitch - prev_second_pitch) % 12
                both_move = leap != 0 and main_leap != 0
                same_direction = leap * main_leap > 0

                cost = penalties["per_semitone"] * abs(leap)
                # between the voices
                if is_strong_beat and interval not in self.CONSONANT_INTERVALS:
                    cost += penalties["dissonance_on_beat"]
                if both_move and interval in self.PERFECT_INTERVALS and interval == prev_interval:
                    cost += penalties["parallel_perfect"] if same_direction else penalties["consecutive_perfect"]
                elif interval in self.PERFECT_INTERVALS and same_direction and abs(main_leap) > 2:
                    cost += penalties["hidden_perfect"]
                if main_pitch - pitch > 12:
                    cost += penalties["wide_spacing"]
                # within the second voice
                if abs(leap) in (6, 10, 11):
                    cost += penalties["tritone_or_seventh_leap"]
                if abs(leap) > self.PREFERRED_LEAP:
                    cost += penalties["leap_above_preferred"]
                if leap == 0:
                    cost += penalties["repeated_note"]
                if prev_real_step is not None:
                    if abs(prev_real_step) >= 7 and not (1 <= abs(leap) <= 2 and leap * prev_real_step < 0):
                        cost += penalties["no_step_back"]
                    if abs(prev_real_step) >= 3 and abs(leap) >= 3 and leap * prev_real_step > 0:
                        total = abs(prev_real_step + leap)
                        if total % 12 in self.DISSONANT_INTERVALS or total > 12:
                            cost += penalties["double_leap_dissonance"]
                # the original preferences
                if not is_contrary:
                    cost += penalties["not_contrary"]
                if not in_pool:
                    cost += penalties["outside_pool"]
                if target_degree is not None and degree == target_degree:
                    cost += penalties["target_degree"]
                return cost

            # every degree around the main note, placed below it and near the previous note (the
            # same pitch only once, keeping its best flags); octaves below 0 cannot be encoded
            candidates = {}
            for key, value in main_based.items():
                flags = (key in possible_choices, key in all_choices)
                for candidate in (placed(value, key), placed(value)):
                    pitch = candidate[3]
                    if candidate[2] >= 0 and (pitch not in candidates or flags > candidates[pitch][1]):
                        candidates[pitch] = (candidate, flags)
            usable = [item for item in candidates.values() if abs(item[0][3] - prev_second_pitch) <= self.MAX_LEAP]
            if not usable:   # only if the main voice fell far below the previous second-voice note
                usable = sorted(candidates.values(), key=lambda item: abs(item[0][3] - prev_second_pitch))[:1]

            scored = [(score(candidate, *flags), candidate) for candidate, flags in usable]
            best_score = min(cost for cost, _ in scored)
            near_best = [candidate for cost, candidate in scored if cost <= best_score + self.NEAR_BEST]
            second_degree, second_note_name, second_octave, second_pitch = self.rng.choice(near_best)

            second_tokens.append((second_degree - 1) * 100
                                 + (second_octave + octave_offset) * 1000
                                 + main_duration)

            prev_real_step = second_pitch - prev_second_pitch
            prev_second_step = prev_real_step
            prev_second_pitch = second_pitch
            prev_main_pitch = main_pitch
            prev_main_degree = main_degree
            prev_second_degree = second_degree

        previous = {"step": prev_second_step, "real_step": prev_real_step,
                    "second_degree": prev_second_degree, "main_degree": prev_main_degree,
                    "second_pitch": prev_second_pitch, "main_pitch": prev_main_pitch}
        return second_tokens, previous

    BASS_SHIFT_OCTAVES = 1   # how many octaves the finished second voice is moved down

    @staticmethod
    def move_to_bass_register(voice, octaves=BASS_SHIFT_OCTAVES):
        """moves the whole second voice down by whole octaves, into the bass register: every note
        moves by the same amount, so the intervals inside the voice stay the same and every
        distance to the main voice grows by the same amount (one octave: 13-24 semitones apart)
        args:
            - voice (list) : list of bars, each a list of LilyPond note tokens (ties allowed)
            - octaves (int) : how many octaves to move down
        returns:
            - (list) : the same voice, transposed down"""

        moved_voice = []
        for bar in voice:
            moved_bar = []
            for token in bar:
                if token == '~':
                    moved_bar.append(token)
                    continue
                note_name, octave_mark, duration = parse_lilypond_token(token)
                octave = octave_mark.count("'") - octave_mark.count(",") - octaves
                moved_bar.append(note_name + ("'" * octave if octave > 0 else "," * -octave) + duration)
            moved_voice.append(moved_bar)
        return moved_voice

    @staticmethod
    def add_ties(voice):
        """goes through the voice bar by bar and puts a tie between any two neighbouring notes
        with the same name and octave, so a repeated pitch is written as one held note
        args:
            - voice (list) : list of bars, each a list of LilyPond note tokens
        returns:
            - tied_voice (list) : the same structure with "~" tokens inserted before tied notes"""

        tied_voice = []
        prev_note_name = None
        prev_octave_mark = None

        for bar in voice:
            tied_bar = []
            for note in bar:
                note_name, octave_mark, _ = parse_lilypond_token(note)
                if note_name == prev_note_name and octave_mark == prev_octave_mark:
                    tied_bar.append('~')
                tied_bar.append(note)
                prev_note_name = note_name
                prev_octave_mark = octave_mark
            tied_voice.append(tied_bar)
        return tied_voice
