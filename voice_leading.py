"""Two-voice voice-leading checks: used to keep the phrase correction from adding problems, and
to print a short report after each run.

The checks compare the notes that sound at the same time: every time either voice starts a
note, the two sounding pitches form one pair. When both voices move note against note, this
is simply one pair per note."""

from collections import defaultdict
from fractions import Fraction

from octaves import ALL_NOTES
from tokenizer import duration_length, parse_lilypond_token

PERFECT_INTERVALS = {0: "octaves", 7: "fifths"}
DISSONANT_INTERVALS = {1, 2, 6, 10, 11}
# in two-voice writing the perfect fourth (5) also counts as a dissonance against the lower voice
DISSONANT_ON_BEAT = DISSONANT_INTERVALS | {5}


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def find_problems(main_pitches: list[int], second_pitches: list[int], onsets: list[Fraction],
                  beat: Fraction, bar_numbers: list[int] | None = None,
                  previous: tuple[int, int] | None = None) -> dict[str, list[int]]:
    """checks two-voice rules note against note
    args:
        - main_pitches, second_pitches (list) : pitches in semitones, one per note, same length
        - onsets (list) : where each note starts within its bar, as a fraction of a whole note
        - beat (Fraction) : length of one beat (1 / beat unit)
        - bar_numbers (list | None) : bar number of each note, used in the result
        - previous (tuple | None) : (main pitch, second pitch) of the notes right before
    returns:
        - (dict) : rule -> bar numbers where it is broken (one entry per occurrence)"""

    bar_numbers = bar_numbers or [1] * len(main_pitches)
    problems = defaultdict(list)
    pairs = list(zip(main_pitches, second_pitches))
    if previous is not None:
        pairs = [previous] + pairs
        bar_numbers = [bar_numbers[0]] + bar_numbers
        onsets = [None] + list(onsets)

    for i, (main_pitch, second_pitch) in enumerate(pairs):
        if onsets[i] is None:   # the note before this bar is only used for the motion checks
            continue
        bar = bar_numbers[i]
        interval = (main_pitch - second_pitch) % 12
        if onsets[i] % beat == 0 and interval in DISSONANT_ON_BEAT:
            problems["dissonance or fourth on a beat"].append(bar)
        if i == 0:
            continue

        prev_main, prev_second = pairs[i - 1]
        main_move, second_move = main_pitch - prev_main, second_pitch - prev_second
        both_move = main_move != 0 and second_move != 0
        same_direction = _sign(main_move) == _sign(second_move) and both_move
        if both_move and interval in PERFECT_INTERVALS and interval == (prev_main - prev_second) % 12:
            kind = "parallel" if same_direction else "contrary-motion"
            problems[f"{kind} {PERFECT_INTERVALS[interval]}"].append(bar)
        elif interval in PERFECT_INTERVALS and same_direction and abs(main_move) > 2:
            problems[f"hidden {PERFECT_INTERVALS[interval]}"].append(bar)

        for voice, move in (("main voice", main_move), ("second voice", second_move)):
            if abs(move) in (6, 10, 11):
                problems[f"tritone or seventh leap ({voice})"].append(bar)
            if abs(move) > 12:
                problems[f"leap over an octave ({voice})"].append(bar)
    return dict(problems)


def _timeline(voice: list[list[str]]) -> list[tuple]:
    """(start, pitch, bar number, onset in the bar) of every note; tied continuations count as
    notes of the same pitch"""

    notes, bar_start = [], Fraction(0)
    for bar_number, bar in enumerate(voice, start=1):
        position = Fraction(0)
        for token in bar:
            if token == "~":
                continue
            note_name, octave_mark, duration = parse_lilypond_token(token)
            pitch = ALL_NOTES.index(note_name) + 12 * (octave_mark.count("'") - octave_mark.count(","))
            notes.append((bar_start + position, pitch, bar_number, position))
            position += duration_length(duration)
        bar_start += position
    return notes


def sounding_pairs(main_voice: list[list[str]], second_voice: list[list[str]]):
    """the pitches sounding together each time either voice starts a note
    returns:
        - (tuple) : main pitches, second pitches, onsets in the bar, bar numbers"""

    main_notes, second_notes = _timeline(main_voice), _timeline(second_voice)
    places = {}
    for start, _, bar_number, onset in second_notes + main_notes:   # main-voice places win
        places[start] = (bar_number, onset)
    main_pitches, second_pitches, onsets, bar_numbers = [], [], [], []
    m = s = 0
    for start in sorted(places):
        while m + 1 < len(main_notes) and main_notes[m + 1][0] <= start:
            m += 1
        while s + 1 < len(second_notes) and second_notes[s + 1][0] <= start:
            s += 1
        main_pitches.append(main_notes[m][1])
        second_pitches.append(second_notes[s][1])
        bar_numbers.append(places[start][0])
        onsets.append(places[start][1])
    return main_pitches, second_pitches, onsets, bar_numbers


def check_score(main_voice: list[list[str]], second_voice: list[list[str]], beat_unit: int) -> dict[str, list[int]]:
    """runs find_problems on a finished piece, on the notes that sound together
    args:
        - main_voice, second_voice (list) : bars of LilyPond note tokens ("~" ties are skipped)
        - beat_unit (int) : the lower number of the time signature
    returns:
        - (dict) : rule -> bar numbers where it is broken"""

    main_pitches, second_pitches, onsets, bar_numbers = sounding_pairs(main_voice, second_voice)
    return find_problems(main_pitches, second_pitches, onsets, Fraction(1, beat_unit), bar_numbers)


def print_report(problems: dict[str, list[int]]) -> None:
    """prints one line per broken rule with the bars where it happens"""

    if not problems:
        print("Voice leading: no problems found")
        return
    print("Voice leading:")
    for rule, bars in sorted(problems.items()):
        print(f"  {rule}: {len(bars)} (bars {', '.join(map(str, sorted(set(bars))))})")
