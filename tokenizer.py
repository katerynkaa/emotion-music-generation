"""Packs LilyPond notes into integer tokens, scores bars, and corrects weaker bars with
phrases taken from the golden bars.

Token layout: octave * 1000 + scale degree * 100 + duration, plus 10000 for minor bars.
Example: "e''8" in C major (degree 2, two apostrophes -> octave 3) is 3 * 1000 + 2 * 100 + 8 = 3208."""

import re
from collections import Counter
from fractions import Fraction

import numpy as np

from octaves import ALL_NOTES, RIGHT_HAND_MARKS

LILYPOND_NOTE_PATTERN = re.compile(r"([a-z]+)('*|,*)([0-9]+\.*)")
MINOR_OFFSET = 10000


def first_index_lookup(notes: list[str]) -> dict[str, int]:
    """maps every note name to the position where it first appears, so the root of a scale
    (listed first and last) maps to 0
    args:
        - notes (list) : note names, e.g. a scale
    returns:
        - lookup (dict) : note name -> first position"""

    lookup = {}
    for index, note in enumerate(notes):
        lookup.setdefault(note, index)
    return lookup


def parse_lilypond_token(token: str) -> tuple[str, str, str]:
    """splits a LilyPond note token into its parts
    args:
        - token (str) : a note like "cs''8"
    returns:
        - (tuple) : (note name, octave mark (apostrophes or commas), duration, dots included);
          ("c", "", "4") if the token does not match"""

    match = LILYPOND_NOTE_PATTERN.match(token)
    if not match:
        return "c", "", "4"
    return match.group(1), match.group(2), match.group(3)



def duration_length(duration: str) -> Fraction:
    """length of a LilyPond duration such as "8" or "8." as a fraction of a whole note"""

    digits = duration.rstrip(".")
    dots = len(duration) - len(digits)
    return Fraction(1, int(digits)) * (2 - Fraction(1, 2 ** dots))

class Tokenizer:
    """packs LilyPond notes into single integer tokens and back, learns a dictionary of phrases
    from the golden bars of the melody, and brings them back into weaker spots as motifs
    attributes:
        - scales (dict) : ordered note-name lists keyed by "major" and "minor"
        - major_note_to_degree, minor_note_to_degree (dict) : note name -> scale degree index
        - duration_to_id (dict) : LilyPond duration string -> integer id
        - id_to_duration (dict) : the inverse mapping of duration_to_id
        - phrase_dictionary (dict) : degree signature -> {'count', 'main', 'source'},
          built by build_phrase_dictionary()"""

    MOTIF_COUNT = 3            # the most frequent golden phrases are the motifs of the piece
    MAX_JUNCTION_LEAP = 12     # a substituted phrase may not leap further than an octave into or out of it
    KEEP_MOTIF_RHYTHM = True   # a motif keeps its own rhythm, played faster or slower if needed to fill the same time

    def __init__(self, relative_scales):
        if isinstance(relative_scales, dict) and 'major' in relative_scales:
            self.scales = relative_scales
            self.major_note_to_degree = first_index_lookup(relative_scales['major'])
            self.minor_note_to_degree = first_index_lookup(relative_scales['minor'])

        elif isinstance(relative_scales, dict):
            sorted_notes = [note for note, _ in sorted(relative_scales.items(), key=lambda item: item[1])]
            print('[Tokenizer] sorted notes of one mode', sorted_notes)
            self.scales = {'major': sorted_notes, 'minor': sorted_notes}
            self.major_note_to_degree = relative_scales
            self.minor_note_to_degree = relative_scales

        else:
            sorted_notes = list(relative_scales)
            print('[Tokenizer] sorted notes from a list', sorted_notes)
            self.scales = {'major': sorted_notes, 'minor': sorted_notes}
            self.major_note_to_degree = first_index_lookup(sorted_notes)
            self.minor_note_to_degree = first_index_lookup(sorted_notes)

        self.duration_to_id = {"1": 1, "2": 2, "4": 4, "8": 8, "16": 16, "32": 32}
        self.id_to_duration = {value: key for key, value in self.duration_to_id.items()}

    def encode_bar(self, bar_notes: list[str], mode: str) -> list[int]:
        """encodes one bar of LilyPond notes into packed integer tokens
        args:
            - bar_notes (list) : the bar as LilyPond note strings
            - mode (str) : "major" or "minor"; selects the note lookup and the minor offset
        returns:
            - tokens (list) : one integer token per note"""

        tokens = []
        lookup = self.major_note_to_degree if mode == 'major' else self.minor_note_to_degree

        for note in bar_notes:
            note_name, octave_mark, duration = parse_lilypond_token(note)
            degree = lookup.get(note_name, 0)
            octave = octave_mark.count("'") - octave_mark.count(",") + 1
            duration_id = self.duration_to_id.get(duration, 16)

            token = degree * 100 + octave * 1000 + duration_id
            if mode == 'minor':
                token += MINOR_OFFSET
            tokens.append(token)
        return tokens

    def decode_bars(self, bars: list[list[int]]) -> list[list[str]]:
        """turns packed integer tokens back into LilyPond note strings, bar by bar, reading the
        mode from the minor offset
        args:
            - bars (list) : list of bars, each a list of integer tokens
        returns:
            - decoded_bars (list) : list of bars, each a list of LilyPond note strings"""

        decoded_bars = []
        for bar in bars:
            decoded_notes = []
            for token in bar:
                # decide the mode from the token value
                if token >= MINOR_OFFSET:
                    token -= MINOR_OFFSET  # back to the plain octave/degree/duration layout
                    scale = self.scales['minor']
                else:
                    scale = self.scales['major']
                octave = (token // 1000) - 1

                remainder = token % 1000
                degree = remainder // 100
                duration_id = remainder % 100

                # fall back to the root if the degree is outside the scale
                note_name = scale[degree] if 0 <= degree < len(scale) else scale[0]

                # TODO: octaves below 1 cannot be written back (no commas), so very low notes
                #       of the second voice end up in the wrong octave
                octave_mark = "'" * octave
                duration = self.id_to_duration.get(duration_id, "16")
                decoded_notes.append(f"{note_name}{octave_mark}{duration}")
            decoded_bars.append(decoded_notes)

        return decoded_bars

    @staticmethod
    def _degree_of(token: int) -> int:
        """extracts the scale-degree part of a packed token
        args:
            - token (int) : a packed note token
        returns:
            - (int) : the scale degree of the token"""

        return (token % 1000) // 100

    @staticmethod
    def _split_token(token: int) -> tuple[bool, int, int, int]:
        """splits a packed token into its parts
        args:
            - token (int) : a packed note token
        returns:
            - (tuple) : (is_minor, octave, degree, duration), where octave = apostrophes + 1"""

        is_minor = token >= MINOR_OFFSET
        base = token - MINOR_OFFSET if is_minor else token
        return is_minor, base // 1000, (base % 1000) // 100, base % 100

    def _scale_position(self, token: int) -> int:
        """turns a token into its position on the scale, counted in scale steps from the root of
        the lowest octave, so distances can be measured in scale steps across octaves
        args:
            - token (int) : a packed note token
        returns:
            - (int) : degree + 7 * (octaves above the root)"""

        is_minor, octave, degree, _ = self._split_token(token)
        scale = self.scales['minor'] if is_minor else self.scales['major']
        degree %= 7
        root_pitch = ALL_NOTES.index(scale[0])
        pitch = ALL_NOTES.index(scale[degree]) + 12 * (octave - 1)
        return degree + 7 * ((pitch - root_pitch) // 12)

    def _token_at_position(self, position: int, template_token: int) -> int:
        """builds the token for a scale position, keeping the duration and mode of a template token
        args:
            - position (int) : scale position, as returned by _scale_position()
            - template_token (int) : the draft token whose duration and mode are kept
        returns:
            - (int) : the new packed token"""

        is_minor, _, _, duration = self._split_token(template_token)
        scale = self.scales['minor'] if is_minor else self.scales['major']
        degree, octaves_above_root = position % 7, position // 7
        root_pitch = ALL_NOTES.index(scale[0])
        pitch = root_pitch + 12 * octaves_above_root + (ALL_NOTES.index(scale[degree]) - root_pitch) % 12
        token = (pitch // 12 + 1) * 1000 + degree * 100 + duration
        return token + MINOR_OFFSET if is_minor else token

    @staticmethod
    def _in_right_hand(token: int) -> bool:
        """checks that a main-voice token lies in the right hand's octaves (RIGHT_HAND_MARKS)"""

        base = token - MINOR_OFFSET if token >= MINOR_OFFSET else token
        return base // 1000 - 1 in {len(mark) for mark in RIGHT_HAND_MARKS}

    def pitch(self, token: int) -> int:
        """turns a token into a pitch in semitones (note position + 12 * apostrophes), so notes
        from different scales can be compared
        args:
            - token (int) : a packed note token
        returns:
            - (int) : the pitch in semitones"""

        is_minor, octave, degree, _ = self._split_token(token)
        scale = self.scales['minor'] if is_minor else self.scales['major']
        return ALL_NOTES.index(scale[degree % 7]) + 12 * (octave - 1)

    def _junction_leaps(self, chunk: list[int], neighbours: tuple[int | None, int | None]) -> list[int]:
        """measures the leaps (in semitones) between a chunk and the notes right before and after it
        args:
            - chunk (list) : tokens of the chunk
            - neighbours (tuple) : (token before the chunk, token after the chunk); None if missing
        returns:
            - (list) : the leap sizes at the existing junctions"""

        before, after = neighbours
        leaps = []
        if before is not None:
            leaps.append(abs(self.pitch(chunk[0]) - self.pitch(before)))
        if after is not None:
            leaps.append(abs(self.pitch(after) - self.pitch(chunk[-1])))
        return leaps

    @staticmethod
    def _with_duration(token: int, duration: int) -> int:
        """the same note with another duration id"""

        return token - token % 100 + duration

    def _transplant_phrase(self, source: list[int], chunk: list[int], neighbours: tuple[int | None, int | None],
                           durations: list[int] | None = None) -> list[int] | None:
        """copies a phrase (given as scale positions) onto a melody chunk, keeping its own
        intervals and moving it by whole octaves; the placement with the smallest leaps into and
        out of the chunk wins, then the one closest to the draft; the draft keeps its mode and,
        unless durations are given, its rhythm; the melody stays in the right hand's octaves
        args:
            - source (list) : scale positions of the phrase
            - chunk (list) : the draft tokens to replace
            - neighbours (tuple) : tokens right before and after the chunk (or None)
            - durations (list | None) : duration ids for the phrase (the motif's own rhythm), or
              None to keep the draft's rhythm
        returns:
            - (list | None) : the new tokens, or None if no placement stays in the right hand
              without leaps larger than an octave (or than the draft's own leaps there)"""

        templates = chunk if durations is None else [self._with_duration(token, duration)
                                                     for token, duration in zip(chunk, durations)]
        allowed_leap = max([self.MAX_JUNCTION_LEAP] + self._junction_leaps(chunk, neighbours))
        best = None
        for octave_shift in range(-3, 4):
            tokens = [self._token_at_position(position + 7 * octave_shift, template)
                      for position, template in zip(source, templates)]
            if not all(self._in_right_hand(token) for token in tokens):
                continue
            junction_leaps = self._junction_leaps(tokens, neighbours)
            if junction_leaps and max(junction_leaps) > allowed_leap:
                continue
            distance_from_draft = sum(abs(self.pitch(new) - self.pitch(old)) for new, old in zip(tokens, chunk))
            key = (sum(junction_leaps), distance_from_draft, abs(octave_shift))
            if best is None or key < best[0]:
                best = (key, tokens)
        return None if best is None else best[1]

    def _motif_candidates(self, main_chunk: list[int], phrase_length: int, threshold: float):
        """yields the ways a golden phrase can replace a draft chunk, most wanted first: for each
        phrase (most frequent first) a repetition, if enough scale degrees match the draft, and,
        for the MOTIF_COUNT most frequent phrases (the motifs), a sequence (the motif moved to
        start on the draft's first note) and an inversion (the motif mirrored, also starting on
        the draft's first note), if enough of the draft's steps go in the same directions;
        a motif keeps its own rhythm, if needed twice or four times as fast or as slow
        (diminution, augmentation), so that its four notes fill the same time as the draft's
        four notes: the bar keeps its length and its average note length
        args:
            - main_chunk (list) : the draft main-voice tokens
            - phrase_length (int) : chunk size in notes
            - threshold (float) : minimum share of matching degrees (repetition) or directions
              (sequence, inversion)
        yields:
            - (variant, positions, durations or None, motif signature)"""

        def directions(positions):
            return [(b > a) - (b < a) for a, b in zip(positions, positions[1:])]

        draft_positions = [self._scale_position(token) for token in main_chunk]
        draft_degrees = [self._degree_of(token) for token in main_chunk]
        draft_durations = [self._split_token(token)[3] for token in main_chunk]
        draft_length = sum(Fraction(1, duration) for duration in draft_durations)

        def fitted_rhythm(durations):
            """the motif's rhythm at the speed that fills the draft's time, or None"""
            for factor in (1, 2, Fraction(1, 2), 4, Fraction(1, 4)):
                scaled = [duration * factor for duration in durations]
                if all(value in (1, 2, 4, 8, 16) for value in scaled) \
                        and sum(Fraction(1, value) for value in scaled) == draft_length:
                    return [int(value) for value in scaled]
            return None

        for rank, (signature, entry) in enumerate(self.phrase_dictionary.items()):
            if len(signature) < phrase_length:
                continue
            source = [self._scale_position(token) for token in entry['main'][:phrase_length]]

            # the motif keeps its own rhythm, faster or slower if needed to fill the draft's time
            rhythm = None
            if self.KEEP_MOTIF_RHYTHM:
                rhythm = fitted_rhythm([self._split_token(token)[3] for token in entry['main'][:phrase_length]])
                if rhythm == draft_durations:
                    rhythm = None

            matches = sum(1 for draft_degree, degree in zip(draft_degrees, signature) if draft_degree == degree)
            if matches / phrase_length >= threshold:
                yield "repetition", source, rhythm, signature

            if rank >= self.MOTIF_COUNT:
                continue
            inverted = [2 * source[0] - position for position in source]
            for variant, positions in (("sequence", source), ("inversion", inverted)):
                same_directions = sum(1 for a, b in zip(directions(positions), directions(draft_positions)) if a == b)
                if same_directions / (phrase_length - 1) < threshold:
                    continue
                shift = draft_positions[0] - positions[0]
                if variant == "sequence" and shift % 7 == 0:
                    variant = "repetition"   # the same degrees, only in another octave
                yield variant, [position + shift for position in positions], rhythm, signature

    def build_phrase_dictionary(self, golden_bars: list[tuple[int, list[int]]],
                                phrase_length: int = 4) -> dict[tuple[int, ...], dict]:
        """slides a window of phrase_length notes over the golden bars of the melody and counts how
        often each degree signature occurs, remembering the first phrase seen for it and where
        it was seen
        args:
            - golden_bars (list) : (bar number, tokens) of every golden bar
            - phrase_length (int) : window size in notes
        returns:
            - self.phrase_dictionary (dict) : degree signature -> {'count', 'main', 'source'},
              sorted by count, most frequent first"""

        phrase_dictionary: dict[tuple[int, ...], dict] = {}
        for bar_index, bar in golden_bars:
            for start in range(len(bar) - phrase_length + 1):
                phrase = tuple(bar[start:start + phrase_length])
                signature = tuple(self._degree_of(token) for token in phrase)
                if signature in phrase_dictionary:
                    phrase_dictionary[signature]['count'] += 1
                else:
                    phrase_dictionary[signature] = {'count': 1, 'main': phrase, 'source': (bar_index, start)}

        self.phrase_dictionary = dict(sorted(phrase_dictionary.items(),
                                             key=lambda item: item[1]['count'], reverse=True))
        print(f"[PhraseDictionary] created with {len(self.phrase_dictionary)} phrases")
        return self.phrase_dictionary

    @staticmethod
    def _neighbours(bar: list[int], start: int, end: int, finished_bars: list[list[int]],
                    draft_bars: list[list[int]], bar_index: int) -> tuple[int | None, int | None]:
        """finds the notes right before and after a chunk, looking into the previous (already
        corrected) bar and the next (draft) bar at the edges
        args:
            - bar (list) : the current bar
            - start, end (int) : the chunk is bar[start:end]
            - finished_bars (list) : the bars corrected so far
            - draft_bars (list) : all draft bars of this voice
            - bar_index (int) : position of the current bar
        returns:
            - (tuple) : (token before, token after), None where there is no note"""

        if start > 0:
            before = bar[start - 1]
        else:
            before = finished_bars[-1][-1] if finished_bars and finished_bars[-1] else None
        if end < len(bar):
            after = bar[end]
        else:
            next_bar = draft_bars[bar_index + 1] if bar_index + 1 < len(draft_bars) else []
            after = next_bar[0] if next_bar else None
        return before, after

    def _melodic_problems(self, bar: list[int], previous: int | None) -> int:
        """tritone, seventh and over-an-octave leaps in a melody bar (and into it)"""

        pitches = ([self.pitch(previous)] if previous is not None else []) + [self.pitch(token) for token in bar]
        return sum(1 for a, b in zip(pitches, pitches[1:]) if abs(b - a) in (6, 10, 11) or abs(b - a) > 12)

    def substitute_motifs(self, draft_bars: list[list[int]], phrase_length: int = 4,
                          threshold: float = 0.5) -> tuple[list[list[int]], list[dict]]:
        """walks each draft bar of the melody in phrase_length chunks and puts a golden phrase in
        where one fits (see _motif_candidates), as long as it adds no melodic problems to the bar;
        every motif occurrence is recorded, including the place each used motif came from
        args:
            - draft_bars (list) : the draft melody, one token list per bar
            - phrase_length (int) : chunk size in notes
            - threshold (float) : minimum share of matching degrees or directions
        returns:
            - final_bars (list) : the corrected melody
            - occurrences (list) : {'bar', 'start', 'motif', 'form'} for every motif occurrence;
              form is 'original', 'repetition', 'sequence' or 'inversion'"""

        counts = Counter()
        final_bars, occurrences = [], []
        if not getattr(self, 'phrase_dictionary', None):
            return [list(bar) for bar in draft_bars], occurrences

        for bar_index, draft in enumerate(draft_bars):
            corrected = list(draft)
            previous = final_bars[-1][-1] if final_bars and final_bars[-1] else None
            start = 0
            while start <= len(corrected) - phrase_length:
                end = start + phrase_length
                chunk = corrected[start:end]
                neighbours = self._neighbours(corrected, start, end, final_bars, draft_bars, bar_index)
                # variants that can keep the motif's own rhythm come first, since rhythm makes a motif recognizable
                candidates = sorted(self._motif_candidates(chunk, phrase_length, threshold),
                                    key=lambda candidate: candidate[2] is None)
                placed = False
                for form, source, rhythm, signature in candidates:
                    new_chunk = self._transplant_phrase(source, chunk, neighbours, rhythm)
                    if new_chunk is None:
                        continue
                    new_bar = corrected[:start] + new_chunk + corrected[end:]
                    if self._melodic_problems(new_bar, previous) > self._melodic_problems(corrected, previous):
                        continue
                    corrected = new_bar
                    if form == "repetition" and self.phrase_dictionary[signature]['source'] == (bar_index, start):
                        form = "original"   # the motif in the place it came from
                    occurrences.append({'bar': bar_index, 'start': start, 'motif': signature, 'form': form})
                    counts[form] += 1
                    counts["with the motif's rhythm"] += rhythm is not None
                    placed = True
                    break
                start += phrase_length if placed else 1
            final_bars.append(corrected)

        # the place a used motif came from is an occurrence too, if it is still intact
        taken = {(o['bar'], o['start'] + offset) for o in occurrences for offset in range(phrase_length)}
        for signature in {o['motif'] for o in occurrences if o['form'] != 'original'}:
            bar_index, start = self.phrase_dictionary[signature]['source']
            notes = final_bars[bar_index][start:start + phrase_length]
            if (tuple(self._degree_of(token) for token in notes) == signature
                    and not any((bar_index, start + offset) in taken for offset in range(phrase_length))):
                occurrences.append({'bar': bar_index, 'start': start, 'motif': signature, 'form': 'original'})
                counts['original'] += 1
        occurrences.sort(key=lambda o: (o['bar'], o['start']))
        with_rhythm = counts["with the motif's rhythm"]
        print(f"[PhraseDictionary] motif occurrences: {counts['original']} originals, {counts['repetition']} repetitions, "
              f"{counts['sequence']} sequences, {counts['inversion']} inversions "
              f"({with_rhythm} with the motif's own rhythm)")
        return final_bars, occurrences


class BarScorer:
    """scores a generated bar for melodic quality, so the golden bars can be used to build the
    phrase dictionary
    attributes:
        - scales (dict) : the scales keyed by "major" and "minor"
        - degree_count (int) : number of different degrees in a scale (7)"""

    def __init__(self, relative_scales: dict):
        self.scales = relative_scales
        self.degree_count = 7

    def _scale_positions(self, tokens: list[int], mode: str) -> tuple[list[int], list[int], list[int]]:
        """turns tokens into positions on the scale that keep growing across octaves, so that
        intervals can be measured in scale steps
        args:
            - tokens (list) : the bar as packed integer tokens
            - mode (str) : "major" or "minor"
        returns:
            - positions (list) : scale position of every note (degree + 7 * octave above the root)
            - degrees (list) : scale degree index (0-6) of every note
            - durations (list) : LilyPond duration of every note"""

        scale = self.scales[mode]
        root_pitch = ALL_NOTES.index(scale[0])
        positions, degrees, durations = [], [], []
        for token in tokens:
            base = token - MINOR_OFFSET if token >= MINOR_OFFSET else token
            octave = (base // 1000) - 1
            degree = ((base % 1000) // 100) % self.degree_count
            pitch = ALL_NOTES.index(scale[degree]) + 12 * octave
            octaves_above_root = (pitch - root_pitch) // 12
            positions.append(degree + self.degree_count * octaves_above_root)
            degrees.append(degree)
            durations.append(base % 100)
        return positions, degrees, durations

    def score_bar(self, tokens: list[int], mode: str) -> float:
        """rates one bar of packed tokens, starting from 100 and rewarding or penalising melodic
        features: leaps of a fourth, large leaps on short notes, consecutive same-direction leaps,
        leaps not resolved by contrary motion, too few or too many direction changes, and the
        stability and length of the final note
        args:
            - tokens (list) : the bar as packed integer tokens
            - mode (str) : "major" or "minor"; selects the scale used to measure the intervals
        returns:
            - score (float) : the bar's quality score (0.0 if it has fewer than two notes)"""

        if len(tokens) < 2:
            return 0.0

        score = 100.0
        positions, degrees, durations = self._scale_positions(tokens, mode)
        intervals = np.diff(positions)
        directions = np.sign(intervals)

        for index in range(len(intervals)):
            if abs(intervals[index]) == 3:
                score -= 30.0
            if durations[index] >= 16 and abs(intervals[index]) > 2:
                score -= 40.0

        for index in range(len(intervals) - 1):
            if (abs(intervals[index]) >= 3 and abs(intervals[index + 1]) >= 3
                    and directions[index] == directions[index + 1]):
                score -= 50.0

        for index in range(len(intervals) - 1):
            if abs(intervals[index]) >= 3:
                if directions[index + 1] == -directions[index]:
                    score += 15.0
                elif directions[index + 1] == directions[index]:
                    score -= 30.0

        direction_changes = sum(1 for index in range(len(directions) - 1)
                                if directions[index] != directions[index + 1] and directions[index] != 0)

        if direction_changes == 0 and len(tokens) > 4:
            score -= 40.0
        elif 1 <= direction_changes <= 3:
            score += 15.0

        # every scale starts on its own root, so the stable degrees (I, III, V) are 0, 2, 4
        # in major and in minor
        stable_degrees = [0, 2, 4]
        if degrees[-1] in stable_degrees:
            score += 15.0
        else:
            score -= 20.0

        last_duration = durations[-1]
        if last_duration <= 4:
            score += 15.0
        elif last_duration >= 16:
            score -= 25.0
        return score
