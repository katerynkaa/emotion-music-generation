"""The motif-first pipeline: melody and motifs first, then the second voice.

1. Main voice first. The whole melody is generated and rated (MelodyGenerator in main.py), the
   golden bars build the phrase dictionary, and the motif substitution (repetition, sequence,
   inversion) works on the melody alone (Tokenizer.substitute_motifs). Every motif occurrence is
   recorded: the place a motif came from and every repetition, sequence and inversion of it.
2. Second voice afterwards, note by note along the finished melody. Where a motif starts, a
   second-voice counterpart stored for that motif is filled in if one fits; otherwise a new
   counterpart is written with the usual scoring and stored (at most MAX_COUNTERPARTS per motif).

A stored counterpart may be moved by whole octaves, and every note must stay 1-12 semitones
under the melody notes it sounds against. The last second-voice note before the motif is
compared with the counterpart's notes in turn, and the first note that lies within an octave
of it decides:
    1st note -> the whole counterpart
    2nd note -> notes 2-4, lasting 1/2, 1/4 and 1/4 of the motif
    3rd note -> notes 3-4, lasting half of the motif each
    4th note -> the counterpart backwards, 4-3-2-1
A stored counterpart also has to keep the harmony clean: it only fits if it adds no dissonance on
a beat, no parallel fifths or octaves and no tritone or seventh leap (MAX_FIT_PENALTY).
If several stored counterparts fit, the one with the best score (the fewest penalties from
SecondVoiceGenerator.PENALTIES) is used. Notes that do not fit a plain note length are written
with dots and ties."""

from collections import Counter, defaultdict
from fractions import Fraction

from main import CORRECTION_THRESHOLD, GOLDEN_BAR_SCORE, PHRASE_LENGTH, MelodyGenerator
from octaves import ALL_NOTES
from tokenizer import BarScorer, Tokenizer
from voices import SecondVoiceGenerator

MAX_COUNTERPARTS = 4    # second-voice counterparts stored per motif
OCTAVE_LIMIT = 12       # largest leap into a counterpart, and largest distance between the voices
# a stored counterpart only fits if its penalty stays below this: 8 rejects any dissonance on a
# beat, parallels, and tritone or seventh leaps, so a new counterpart is written instead;
# None lets every counterpart that keeps the octave limits fit, even if it clashes
MAX_FIT_PENALTY = 8

# plain and dotted note lengths, longest first, for writing any length with dots and ties
NOTE_LENGTHS = sorted([(Fraction(1, value), str(value)) for value in (1, 2, 4, 8, 16, 32, 64)]
                      + [(Fraction(3, 2 * value), f"{value}.") for value in (1, 2, 4, 8, 16, 32)], reverse=True)


def lilypond_durations(length: Fraction) -> list[str]:
    """splits a length into LilyPond durations (dots allowed) that are tied together
    args:
        - length (Fraction) : the length as a fraction of a whole note
    returns:
        - (list) : durations such as ["4.", "32"]"""

    parts = []
    for value, name in NOTE_LENGTHS:
        while length >= value:
            parts.append(name)
            length -= value
    if length != 0:
        raise ValueError("the length cannot be written with notes down to a 64th")
    return parts


class MotifFirstGenerator(MelodyGenerator):
    """generates the main voice and its motifs first, then a second voice that reuses a stored
    counterpart wherever a motif comes back (see the module description)"""

    def generate_voices(self) -> tuple[list, list]:
        """main voice, golden bars, motif substitution, then the second voice
        returns:
            - (tuple) : (main_voice, second_voice), each a list of bars of LilyPond note tokens"""

        relative_scales, bars = self.generate_main_bars()
        tokenizer = Tokenizer(relative_scales)
        golden = [(index, bar["tokens"]) for index, bar in enumerate(bars) if bar["score"] >= GOLDEN_BAR_SCORE]
        tokenizer.build_phrase_dictionary(golden, PHRASE_LENGTH)
        final_main, occurrences = tokenizer.substitute_motifs([bar["tokens"] for bar in bars],
                                                              PHRASE_LENGTH, CORRECTION_THRESHOLD)
        second_bars = self._write_second_voice(final_main, bars, occurrences, tokenizer, relative_scales)

        # kept for evaluate.py
        bar_scorer = BarScorer(relative_scales)
        self.tokenizer = tokenizer
        self.final_main_tokens = final_main
        self.final_bar_scores = [bar_scorer.score_bar(tokens, mode=bar["mode"]) for tokens, bar in zip(final_main, bars)]
        self.motif_occurrences = occurrences

        main_voice = SecondVoiceGenerator.add_ties(tokenizer.decode_bars(final_main))
        second_voice = SecondVoiceGenerator.move_to_bass_register(self._render(second_bars))
        return main_voice, second_voice

    # ---- the second voice ----------------------------------------------------------------

    def _write_second_voice(self, final_main, bars, occurrences, tokenizer, relative_scales):
        """writes the second voice bar by bar: ordinary stretches with SecondVoiceGenerator, motif
        occurrences from stored counterparts where one fits
        returns:
            - (list) : one list of (pitch, length) per bar; pitch as in Tokenizer.pitch()"""

        beat = Fraction(1, self.params.beat_unit)
        starts = {(o['bar'], o['start']): o for o in occurrences}
        counterparts = defaultdict(list)     # motif -> stored counterparts (lists of 4 pitches)
        self.counterpart_counts = Counter()
        state = None
        second_bars = []

        for bar_index, main_bar in enumerate(final_main):
            mode = bars[bar_index]["mode"]
            lengths = [Fraction(1, token % 100) for token in main_bar]
            onsets = [sum(lengths[:i], Fraction(0)) for i in range(len(main_bar))]
            key_points = [1 if onset % beat == 0 else 0 for onset in onsets]
            notes = []
            i = 0
            while i < len(main_bar):
                occurrence = starts.get((bar_index, i))
                if occurrence is None:
                    j = min([start for (b, start) in starts if b == bar_index and start > i] + [len(main_bar)])
                    tokens, state = SecondVoiceGenerator(main_bar[i:j], mode, relative_scales, key_points[i:j],
                                                         rng=self.second_voice_random).generate_second_voice(state)
                    notes += [(tokenizer.pitch(token), lengths[i + k]) for k, token in enumerate(tokens)]
                    i = j
                    continue

                end = i + PHRASE_LENGTH
                stored = counterparts[occurrence['motif']]
                fitted = None
                if state is not None and stored:
                    fitted = self._best_fit(stored, main_bar[i:end], lengths[i:end], onsets[i], beat, state, tokenizer)
                if fitted is not None:
                    form, fitted_notes = fitted
                    self.counterpart_counts[form] += 1
                    notes += fitted_notes
                    state = self._state_after(fitted_notes, main_bar[end - 1], state, mode, tokenizer, relative_scales)
                else:
                    tokens, state = SecondVoiceGenerator(main_bar[i:end], mode, relative_scales, key_points[i:end],
                                                         rng=self.second_voice_random).generate_second_voice(state)
                    pitches = [tokenizer.pitch(token) for token in tokens]
                    notes += list(zip(pitches, lengths[i:end]))
                    if len(stored) < MAX_COUNTERPARTS:
                        stored.append(pitches)
                        self.counterpart_counts["new counterpart stored"] += 1
                    else:
                        self.counterpart_counts["new counterpart, not stored (limit reached)"] += 1
                i = end
            second_bars.append(notes)

        print("[MotifFirst] second voice at motifs: " + ", ".join(f"{count} {form}"
                                                                for form, count in self.counterpart_counts.items()))
        return second_bars

    @staticmethod
    def _fitting_form(counterpart, main_pitches, main_lengths, previous_second):
        """runs the fitting procedure for one counterpart (already moved to an octave): the first
        counterpart note within an octave of the previous second-voice note decides the form;
        every note must stay 1-12 semitones under the melody notes it sounds against
        returns:
            - (tuple | None) : (form, [(pitch, length), ...]) or None if nothing fits"""

        total = sum(main_lengths, Fraction(0))
        c = counterpart
        forms = [("whole counterpart", list(zip(c, main_lengths))),
                 ("from the 2nd note", [(c[1], total / 2), (c[2], total / 4), (c[3], total / 4)]),
                 ("from the 3rd note", [(c[2], total / 2), (c[3], total / 2)]),
                 ("backwards", list(zip(reversed(c), main_lengths)))]
        main_spans, position = [], Fraction(0)
        for pitch, length in zip(main_pitches, main_lengths):
            main_spans.append((position, position + length, pitch))
            position += length

        for form, notes in forms:
            if abs(notes[0][0] - previous_second) > OCTAVE_LIMIT:
                continue
            position, fits = Fraction(0), True
            for pitch, length in notes:
                for start, end, main_pitch in main_spans:
                    if start < position + length and position < end and not 1 <= main_pitch - pitch <= OCTAVE_LIMIT:
                        fits = False
                position += length
            if fits:
                return form, notes
        return None

    def _penalty(self, notes, main_pitches, main_lengths, motif_onset, beat, state):
        """the penalties of SecondVoiceGenerator for a filled-in counterpart, on the notes that
        sound together and on the second voice's leaps; lower is better"""

        rules = SecondVoiceGenerator
        penalties = rules.PENALTIES
        previous_main, previous_second = state["main_pitch"] - 12, state["second_pitch"] - 12
        previous_step = state["real_step"]

        main_starts, position = [], Fraction(0)
        for pitch, length in zip(main_pitches, main_lengths):
            main_starts.append((position, pitch))
            position += length
        second_starts, position = [], Fraction(0)
        for pitch, length in notes:
            second_starts.append((position, pitch))
            position += length

        def sounding(starts, time):
            return [pitch for start, pitch in starts if start <= time][-1]

        cost = 0.0
        times = sorted({time for time, _ in main_starts} | {time for time, _ in second_starts})
        for time in times:
            main_pitch, second_pitch = sounding(main_starts, time), sounding(second_starts, time)
            interval = (main_pitch - second_pitch) % 12
            if (motif_onset + time) % beat == 0 and interval not in rules.CONSONANT_INTERVALS:
                cost += penalties["dissonance_on_beat"]
            main_move, second_move = main_pitch - previous_main, second_pitch - previous_second
            same_direction = main_move * second_move > 0
            if main_move and second_move and interval in rules.PERFECT_INTERVALS \
                    and interval == (previous_main - previous_second) % 12:
                cost += penalties["parallel_perfect"] if same_direction else penalties["consecutive_perfect"]
            elif interval in rules.PERFECT_INTERVALS and same_direction and abs(main_move) > 2:
                cost += penalties["hidden_perfect"]
            previous_main = main_pitch
            if any(start == time for start, _ in second_starts):
                leap = second_pitch - previous_second
                cost += penalties["per_semitone"] * abs(leap)
                if abs(leap) in (6, 10, 11):
                    cost += penalties["tritone_or_seventh_leap"]
                if abs(leap) > rules.PREFERRED_LEAP:
                    cost += penalties["leap_above_preferred"]
                if leap == 0:
                    cost += penalties["repeated_note"]
                if previous_step is not None:
                    if abs(previous_step) >= 7 and not (1 <= abs(leap) <= 2 and leap * previous_step < 0):
                        cost += penalties["no_step_back"]
                    if abs(previous_step) >= 3 and abs(leap) >= 3 and leap * previous_step > 0:
                        total = abs(previous_step + leap)
                        if total % 12 in rules.DISSONANT_INTERVALS or total > 12:
                            cost += penalties["double_leap_dissonance"]
                previous_step = leap
            previous_second = second_pitch
        return cost

    def _best_fit(self, stored, main_tokens, main_lengths, motif_onset, beat, state, tokenizer):
        """tries every stored counterpart in every octave and keeps the fitting one with the
        lowest penalty
        returns:
            - (tuple | None) : (form, [(pitch, length), ...]) or None"""

        main_pitches = [tokenizer.pitch(token) for token in main_tokens]
        previous_second = state["second_pitch"] - 12     # SecondVoiceGenerator counts pitches 12 higher
        best = None
        for counterpart in stored:
            for octave_shift in range(-3, 4):
                moved = [pitch + 12 * octave_shift for pitch in counterpart]
                fitted = self._fitting_form(moved, main_pitches, main_lengths, previous_second)
                if fitted is None:
                    continue
                cost = self._penalty(fitted[1], main_pitches, main_lengths, motif_onset, beat, state)
                if MAX_FIT_PENALTY is not None and cost >= MAX_FIT_PENALTY:
                    continue
                if best is None or cost < best[0]:
                    best = (cost, fitted)
        return None if best is None else best[1]

    @staticmethod
    def _state_after(notes, last_main_token, state, mode, tokenizer, relative_scales):
        """the state SecondVoiceGenerator needs to continue after a filled-in counterpart"""

        pitches = [state["second_pitch"] - 12] + [pitch for pitch, _ in notes]
        step = pitches[-1] - pitches[-2]
        scale = relative_scales[mode]
        name = ALL_NOTES[pitches[-1] % 12]
        second_degree = scale.index(name) % 7 + 1 if name in scale else state["second_degree"]
        return {"step": step, "real_step": step, "second_degree": second_degree,
                "main_degree": tokenizer._degree_of(last_main_token) % 7 + 1,
                "second_pitch": pitches[-1] + 12, "main_pitch": tokenizer.pitch(last_main_token) + 12}

    @staticmethod
    def _render(second_bars):
        """turns (pitch, length) notes into LilyPond tokens; lengths that are not a plain note are
        written with dots and ties, and a repeated note is tied to the one before it"""

        voice, previous = [], None
        for notes in second_bars:
            bar = []
            for pitch, length in notes:
                octave = pitch // 12
                name = ALL_NOTES[pitch % 12] + ("'" * octave if octave > 0 else "," * -octave)
                for k, duration in enumerate(lilypond_durations(length)):
                    if k > 0 or name == previous:
                        bar.append("~")
                    bar.append(name + duration)
                previous = name
            voice.append(bar)
        return voice
