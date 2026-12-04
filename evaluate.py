"""Measures how well generated pieces meet the goals of the model (the baseline in the README).

Generates pieces with random parameters for 8 time signatures (as in the tests, no text analysis
needed) and checks each goal: a euphonious, wave-like melody; a second voice that stays close
under it and answers it; clean harmony; and motifs a listener can recognize. The two voices are
compared wherever either of them starts a note, so they need not move note against note.

Run with:  python evaluate.py              (320 pieces, about a minute)
           python evaluate.py --seeds 10   (80 pieces, faster)"""

import argparse
import contextlib
import io
import random
import statistics
from fractions import Fraction

from main import GOLDEN_BAR_SCORE
from motif_first import MotifFirstGenerator
from octaves import ALL_NOTES
from test_generation import TIME_SIGNATURES, FakeParameters
from tokenizer import duration_length, parse_lilypond_token
from voice_leading import sounding_pairs


def pitch_of(token):
    name, mark, _ = parse_lilypond_token(token)
    return ALL_NOTES.index(name) + 12 * (mark.count("'") - mark.count(","))


def notes_of(voice):
    """(pitch, length) of every note of a voice; tied continuations count as notes of the same pitch"""
    return [(pitch_of(token), duration_length(parse_lilypond_token(token)[2]))
            for bar in voice for token in bar if token != "~"]


def bar_shape(bar):
    """the pitches of a bar with repeated (tied) notes merged, so only real moves remain"""
    shape = []
    for token in bar:
        if token != "~":
            pitch = pitch_of(token)
            if not shape or shape[-1] != pitch:
                shape.append(pitch)
    return shape


def sign(value):
    return (value > 0) - (value < 0)


def returning_motifs(notes):
    """share of 4-note groups whose shape and rhythm come back elsewhere in the piece; the shape
    may start on other notes (each step within a semitone, as in a sequence) and the rhythm may
    be twice or four times as fast or as slow"""

    groups = []
    for i in range(len(notes) - 3):
        pitches = [note[0] for note in notes[i:i + 4]]
        groups.append((i, [b - a for a, b in zip(pitches, pitches[1:])], [note[1] for note in notes[i:i + 4]]))
    if not groups:
        return 0.0

    def same_shape(a, b):
        return all(sign(x) == sign(y) and abs(x - y) <= 1 for x, y in zip(a, b))

    def same_rhythm(a, b):
        return any(all(x * factor == y for x, y in zip(a, b)) for factor in (1, 2, 4, Fraction(1, 2), Fraction(1, 4)))

    returning = sum(1 for i, moves, rhythm in groups
                    if any(abs(j - i) >= 4 and same_shape(other_moves, moves) and same_rhythm(other_rhythm, rhythm)
                           for j, other_moves, other_rhythm in groups))
    return returning / len(groups)


def percent(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "n/a"


def main():
    parser = argparse.ArgumentParser(description="Measure generated pieces against the goals of the model.")
    parser.add_argument("--seeds", type=int, default=40, help="pieces per time signature (default 40)")
    args = parser.parse_args()

    c = {key: 0 for key in (
        "bars", "wave bars", "wavy", "culmination bars", "one culmination", "within an octave",
        "at most one jump", "stable ending", "golden", "melody moves", "melody over a fifth", "leaps over an octave",
        "pairs", "within an octave below", "crossings", "second moves", "second within a fifth",
        "both move", "contrary", "beats", "consonant on beat", "parallel perfect")}
    motif_shares, occurrences, reused = [], [], []

    rng = random.Random(0)
    for beats_per_bar, beat_unit in TIME_SIGNATURES:
        for seed in range(args.seeds):
            params = FakeParameters(beats_per_bar, beat_unit, rng.randint(5, 12), rng)
            random.seed(seed)
            generator = MotifFirstGenerator(params)
            with contextlib.redirect_stdout(io.StringIO()):
                main_voice, second_voice = generator.generate_voices()
            beat = Fraction(1, beat_unit)

            # --- the melody, bar by bar
            for bar, tokens, score in zip(main_voice, generator.final_main_tokens, generator.final_bar_scores):
                shape = bar_shape(bar)
                moves = [b - a for a, b in zip(shape, shape[1:])]
                c["bars"] += 1
                c["within an octave"] += max(shape) - min(shape) <= 12
                c["at most one jump"] += sum(abs(move) > 4 for move in moves) <= 1
                c["stable ending"] += generator.tokenizer._degree_of(tokens[-1]) % 7 in (0, 2, 4)
                c["golden"] += score >= GOLDEN_BAR_SCORE
                if len(shape) >= 4:   # a wave needs a few notes
                    changes = sum(1 for a, b in zip(moves, moves[1:]) if sign(a) != sign(b))
                    c["wave bars"] += 1
                    c["wavy"] += 1 <= changes <= 3
                if len(shape) >= 3:
                    c["culmination bars"] += 1
                    c["one culmination"] += shape.count(max(shape)) == 1

            for name, voice in (("melody", main_voice), ("second", second_voice)):
                pitches = [pitch for pitch, _ in notes_of(voice)]
                leaps = [abs(b - a) for a, b in zip(pitches, pitches[1:]) if b != a]
                c["leaps over an octave"] += sum(leap > 12 for leap in leaps)
                if name == "melody":
                    c["melody moves"] += len(leaps)
                    c["melody over a fifth"] += sum(leap > 7 for leap in leaps)
                else:
                    c["second moves"] += len(leaps)
                    c["second within a fifth"] += sum(leap <= 7 for leap in leaps)

            # --- the two voices together
            main_pitches, second_pitches, onsets, _ = sounding_pairs(main_voice, second_voice)
            for i, (main_pitch, second_pitch, onset) in enumerate(zip(main_pitches, second_pitches, onsets)):
                distance = main_pitch - second_pitch - 12   # the bass sits one octave lower
                c["pairs"] += 1
                c["within an octave below"] += 1 <= distance <= 12
                c["crossings"] += distance + 12 <= 0
                if onset % beat == 0:
                    c["beats"] += 1
                    c["consonant on beat"] += (main_pitch - second_pitch) % 12 in (0, 3, 4, 7, 8, 9)
                if i == 0:
                    continue
                main_move = main_pitch - main_pitches[i - 1]
                second_move = second_pitch - second_pitches[i - 1]
                if main_move and second_move:
                    c["both move"] += 1
                    c["contrary"] += sign(main_move) != sign(second_move)
                    interval = (main_pitch - second_pitch) % 12
                    if sign(main_move) == sign(second_move) and interval in (0, 7) \
                            and interval == (main_pitches[i - 1] - second_pitches[i - 1]) % 12:
                        c["parallel perfect"] += 1

            # --- motifs
            motif_shares.append(returning_motifs(notes_of(main_voice)))
            occurrences.append(len(generator.motif_occurrences))
            reused.append(sum(n for form, n in generator.counterpart_counts.items() if not form.startswith("new counterpart")))

    pieces = len(TIME_SIGNATURES) * args.seeds
    print(f"{pieces} pieces\n")
    print("Melody")
    print(f"  wave-like (1-3 changes of direction in bars of 4+ notes): {percent(c['wavy'], c['wave bars'])} of those bars")
    print(f"  one culmination (highest note reached once): {percent(c['one culmination'], c['culmination bars'])} of bars")
    print(f"  stays within an octave: {percent(c['within an octave'], c['bars'])} of bars")
    print(f"  at most one jump (more than a third) per bar: {percent(c['at most one jump'], c['bars'])} of bars")
    print(f"  ends on a stable degree (I, III, V): {percent(c['stable ending'], c['bars'])} of bars")
    print(f"  golden bars (score {GOLDEN_BAR_SCORE} or more): {percent(c['golden'], c['bars'])} of bars")
    print(f"  leaps larger than a fifth: {percent(c['melody over a fifth'], c['melody moves'])} of moves")
    print("Second voice")
    print(f"  1-12 semitones under the melody (before moving to the bass): "
          f"{percent(c['within an octave below'], c['pairs'])} of sounding pairs; crossings: {c['crossings']}")
    print(f"  leaps of at most a fifth: {percent(c['second within a fifth'], c['second moves'])} of moves")
    print(f"  contrary motion: {percent(c['contrary'], c['both move'])} of moves where both voices move")
    print("Both voices")
    print(f"  leaps larger than an octave: {c['leaps over an octave']}")
    print(f"  consonant on the beat (thirds, sixths, fifths, octaves): {percent(c['consonant on beat'], c['beats'])} of beats")
    print(f"  parallel fifths or octaves: {percent(c['parallel perfect'], c['both move'])} of moves where both voices move")
    print("Motifs")
    print(f"  4-note groups of the melody that come back with their rhythm: {100 * statistics.fmean(motif_shares):.0f}%")
    print(f"  motif occurrences per piece: {statistics.fmean(occurrences):.1f}; "
          f"bass counterparts reused per piece: {statistics.fmean(reused):.1f}")


if __name__ == "__main__":
    main()
