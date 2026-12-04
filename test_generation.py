"""Checks the music generation without an LLM: fake parameters, many random seeds, and the
voice-leading rules and the offline VADER analysis.

Run with:  python test_generation.py   (or: pytest test_generation.py)"""

import contextlib
import io
import random
from fractions import Fraction

from main import EXAMPLE_TEXT
from motif_first import MotifFirstGenerator
from octaves import ALL_NOTES
from parameters import MelodyParameters
from text_analysis import FileAnalyzer, VaderAnalyzer, save_analysis, split_sentences
from voice_leading import check_score, sounding_pairs
from tokenizer import Tokenizer, duration_length, parse_lilypond_token
from voices import ScaleBuilder

TIME_SIGNATURES = [(3, 4), (4, 4), (2, 4), (5, 8), (6, 8), (7, 4), (2, 2), (3, 8)]
DURATION_SETS = [("2", "2", "2", "4", "4"), ("2", "4", "4", "8", "8"),
                 ("4", "8", "8", "16", "16"), ("4", "4", "8", "8", "16"), ("8", "8", "16", "16", "16")]


class FakeParameters:
    """stands in for MelodyParameters, so no text analysis is needed"""

    def __init__(self, beats_per_bar, beat_unit, sentence_count, rng):
        self.beats_per_bar, self.beat_unit = beats_per_bar, beat_unit
        self.tempo_name = "Andante"
        self.tempos = {"Andante": (76, 108)}
        self.assessment = rng.choice(["positive", "negative"])
        self.sentence_assessments = [rng.choice(["positive", "negative", "unclear"]) for _ in range(sentence_count)]
        self.sentence_durations = [rng.choice(DURATION_SETS) for _ in range(sentence_count)]


def note_length(token: str) -> Fraction:
    return duration_length(parse_lilypond_token(token)[2])


def test_every_bar_is_complete():
    # dotted and tied notes of shortened counterparts must still fill every bar exactly
    rng = random.Random(0)
    for beats_per_bar, beat_unit in TIME_SIGNATURES:
        for seed in range(25):
            params = FakeParameters(beats_per_bar, beat_unit, rng.randint(5, 12), rng)
            random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                main_voice, second_voice = MotifFirstGenerator(params).generate_voices()
            assert len(main_voice) == len(second_voice)
            for bar in main_voice + second_voice:
                notes = [token for token in bar if token != "~"]
                assert sum(note_length(token) for token in notes) == Fraction(beats_per_bar, beat_unit), bar


def note_pitch(token: str) -> int:
    note_name, octave_mark, _ = parse_lilypond_token(token)
    return ALL_NOTES.index(note_name) + 12 * (octave_mark.count("'") - octave_mark.count(","))


def test_second_voice_stays_below():
    rng = random.Random(1)
    for beats_per_bar, beat_unit in TIME_SIGNATURES:
        for seed in range(25):
            params = FakeParameters(beats_per_bar, beat_unit, rng.randint(5, 12), rng)
            random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                main_voice, second_voice = MotifFirstGenerator(params).generate_voices()
            # compare the notes that sound together, since the voices need not move note against note
            main_pitches, second_pitches, _, _ = sounding_pairs(main_voice, second_voice)
            for main_pitch, second_pitch in zip(main_pitches, second_pitches):
                assert second_pitch < main_pitch


def test_relative_keys():
    scale_builder = ScaleBuilder()
    for root in ALL_NOTES:
        minor_root = scale_builder.relative_scales("major", root)["minor"][0]
        assert (ALL_NOTES.index(minor_root) - ALL_NOTES.index(root)) % 12 == 9, root
        major_root = scale_builder.relative_scales("minor", root)["major"][0]
        assert (ALL_NOTES.index(major_root) - ALL_NOTES.index(root)) % 12 == 3, root


def test_root_is_degree_zero():
    tokenizer = Tokenizer(ScaleBuilder().relative_scales("major", "c"))
    assert tokenizer.major_note_to_degree["c"] == 0
    assert tokenizer.minor_note_to_degree["a"] == 0


def test_voice_leading_problems_are_rare():
    rng = random.Random(2)
    notes = 0
    problems = {"parallel": 0, "on a beat": 0, "over an octave": 0}
    for beats_per_bar, beat_unit in TIME_SIGNATURES:
        for seed in range(10):
            params = FakeParameters(beats_per_bar, beat_unit, rng.randint(5, 12), rng)
            random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                main_voice, second_voice = MotifFirstGenerator(params).generate_voices()
            notes += sum(1 for bar in main_voice for token in bar if token != "~")
            for rule, bars in check_score(main_voice, second_voice, beat_unit).items():
                for key in problems:
                    if key in rule:
                        problems[key] += len(bars)
    assert problems["over an octave"] == 0, problems
    assert problems["parallel"] <= 0.01 * notes, problems
    assert problems["on a beat"] <= 0.02 * notes, problems


def test_second_voice_stays_close_and_smooth():
    rng = random.Random(3)
    pairs = wide = clashes = 0
    for beats_per_bar, beat_unit in TIME_SIGNATURES:
        for seed in range(10):
            params = FakeParameters(beats_per_bar, beat_unit, rng.randint(5, 12), rng)
            random.seed(seed)
            with contextlib.redirect_stdout(io.StringIO()):
                main_voice, second_voice = MotifFirstGenerator(params).generate_voices()
            main_pitches, second_pitches, _, _ = sounding_pairs(main_voice, second_voice)
            for main_pitch, second_pitch in zip(main_pitches, second_pitches):
                pairs += 1
                wide += main_pitch - second_pitch > 24   # more than an octave apart before the bass moved down
            second_notes = [note_pitch(token) for bar in second_voice for token in bar if token != "~"]
            assert all(abs(b - a) <= 12 for a, b in zip(second_notes, second_notes[1:]))
            for rule, bars in check_score(main_voice, second_voice, beat_unit).items():
                if "parallel" in rule or "on a beat" in rule:
                    clashes += len(bars)
    assert wide <= 0.01 * pairs, (wide, pairs)
    assert clashes <= 0.01 * pairs, (clashes, pairs)


def test_vader_analysis_can_be_saved_and_reused():
    import os
    import tempfile
    analysis = VaderAnalyzer().analyze(EXAMPLE_TEXT)
    assert len(analysis["sentences"]) == len(split_sentences(EXAMPLE_TEXT))
    assert 2 <= analysis["overall"]["beats_per_bar"] <= 7 and analysis["overall"]["beat_unit"] in (2, 4, 8)
    path = os.path.join(tempfile.mkdtemp(), "analysis.json")
    save_analysis(analysis, path)
    assert FileAnalyzer(path).analyze() == analysis
    with contextlib.redirect_stdout(io.StringIO()):
        params = MelodyParameters(analysis)
    assert len(params.sentence_durations) == len(analysis["sentences"])


if __name__ == "__main__":
    test_every_bar_is_complete()
    test_second_voice_stays_below()
    test_relative_keys()
    test_root_is_degree_zero()
    test_voice_leading_problems_are_rare()
    test_second_voice_stays_close_and_smooth()
    test_vader_analysis_can_be_saved_and_reused()
    print("all tests passed")
