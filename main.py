"""Turns a text into a two-voice piano piece: text analysis -> melody -> golden bars -> motif
work on the melody -> second voice with stored counterparts (motif_first.py) -> MIDI and PDF files.

This module holds the command line and the melody generation; motif_first.py builds on it.

Examples:
    python main.py                                   # example text, VADER analysis
    python main.py --text-file story.txt --seed 7
    python main.py --analyzer ollama --model qwen2.5:3b --save-analysis analysis.json
    python main.py --analyzer file --analysis-file analysis.json   # repeat a saved analysis
"""

import argparse
import os
import random

import abjad
import numpy as np

from parameters import MelodyParameters
from text_analysis import FileAnalyzer, OllamaAnalyzer, VaderAnalyzer, save_analysis
from tokenizer import BarScorer, Tokenizer
from voice_leading import check_score, print_report
from voices import CIRCLE_OF_FIFTHS_MAJOR, MainVoiceGenerator, ScaleBuilder

# if LilyPond is not on the PATH, set the environment variable LILYPOND_BIN to its "bin" folder
if os.environ.get("LILYPOND_BIN"):
    os.environ["PATH"] = os.environ["LILYPOND_BIN"] + os.pathsep + os.environ["PATH"]

# opening of "A Christmas Carol" by Charles Dickens (1843), public domain
EXAMPLE_TEXT = """Marley was dead: to begin with. There is no doubt whatever about that. The register of his
burial was signed by the clergyman, the clerk, the undertaker, and the chief mourner. Scrooge signed it:
and Scrooge's name was good upon 'Change, for anything he chose to put his hand to. Old Marley was as dead
as a door-nail. Mind! I don't mean to say that I know, of my own knowledge, what there is particularly dead
about a door-nail. I might have been inclined, myself, to regard a coffin-nail as the deadest piece of
ironmongery in the trade. But the wisdom of our ancestors is in the simile; and my unhallowed hands shall
not disturb it, or the Country's done for. You will therefore permit me to repeat, emphatically, that
Marley was as dead as a door-nail."""

GOLDEN_BAR_SCORE = 100   # main-voice bars scoring at least this (the starting score) become golden bars
PHRASE_LENGTH = 4
CORRECTION_THRESHOLD = 0.5

# Markov transition matrices between scale degrees I..VIII (rows: current degree, columns: next degree)
STATIC_MAJOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.30, 0.15, 0.25, 0.05, 0.20, 0.03, 0.02, 0.00],  # I
    [0.35, 0.05, 0.35, 0.10, 0.10, 0.03, 0.02, 0.00],  # II   -> quickly to a stable degree
    [0.25, 0.10, 0.25, 0.15, 0.20, 0.03, 0.02, 0.00],  # III  -> moves between stable degrees
    [0.10, 0.10, 0.35, 0.05, 0.35, 0.03, 0.02, 0.00],  # IV   -> to III or V
    [0.25, 0.05, 0.20, 0.10, 0.30, 0.05, 0.03, 0.02],  # V    -> to I or stays
    [0.10, 0.05, 0.10, 0.05, 0.35, 0.15, 0.15, 0.05],  # VI   -> to V
    [0.20, 0.05, 0.05, 0.03, 0.15, 0.10, 0.10, 0.32],  # VII  -> gently to I
    [0.30, 0.15, 0.25, 0.05, 0.20, 0.03, 0.02, 0.00],  # VIII
])
ASCENDING_MAJOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.05, 0.50, 0.20, 0.10, 0.10, 0.03, 0.02, 0.00],  # I
    [0.10, 0.05, 0.65, 0.10, 0.05, 0.03, 0.02, 0.00],  # II   -> III
    [0.10, 0.05, 0.05, 0.55, 0.20, 0.03, 0.02, 0.00],  # III  -> IV/V
    [0.05, 0.05, 0.10, 0.05, 0.65, 0.05, 0.03, 0.02],  # IV   -> V
    [0.05, 0.03, 0.05, 0.05, 0.05, 0.60, 0.12, 0.05],  # V    -> VI
    [0.03, 0.02, 0.03, 0.03, 0.05, 0.05, 0.60, 0.19],  # VI   -> VII
    [0.05, 0.02, 0.02, 0.02, 0.04, 0.05, 0.05, 0.75],  # VII  -> VIII (strong pull)
    [0.40, 0.20, 0.15, 0.10, 0.10, 0.03, 0.02, 0.00],  # VIII
])
DESCENDING_MAJOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.05, 0.10, 0.20, 0.10, 0.10, 0.05, 0.05, 0.35],  # I
    [0.55, 0.05, 0.10, 0.10, 0.10, 0.05, 0.03, 0.02],  # II   -> I
    [0.20, 0.55, 0.05, 0.10, 0.05, 0.03, 0.02, 0.00],  # III  -> II/I
    [0.05, 0.10, 0.65, 0.05, 0.10, 0.03, 0.02, 0.00],  # IV   -> III
    [0.05, 0.05, 0.15, 0.55, 0.05, 0.10, 0.03, 0.02],  # V    -> IV
    [0.03, 0.03, 0.05, 0.10, 0.60, 0.05, 0.10, 0.04],  # VI   -> V
    [0.10, 0.03, 0.03, 0.03, 0.10, 0.61, 0.05, 0.05],  # VII  -> VI (not up!)
    [0.05, 0.05, 0.10, 0.10, 0.20, 0.25, 0.20, 0.05],  # VIII
])
STATIC_NATURAL_MINOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.30, 0.12, 0.25, 0.05, 0.20, 0.05, 0.03, 0.00],  # I
    [0.35, 0.05, 0.35, 0.10, 0.08, 0.05, 0.02, 0.00],  # II   -> to I or III
    [0.25, 0.10, 0.25, 0.15, 0.20, 0.03, 0.02, 0.00],  # III  -> moves around
    [0.08, 0.10, 0.35, 0.05, 0.35, 0.05, 0.02, 0.00],  # IV   -> to III or V
    [0.25, 0.05, 0.18, 0.12, 0.25, 0.10, 0.05, 0.00],  # V    -> to I or VI (minor colour)
    [0.08, 0.05, 0.10, 0.05, 0.35, 0.15, 0.20, 0.02],  # VI   -> to V or VII (gently)
    [0.25, 0.05, 0.08, 0.03, 0.15, 0.35, 0.07, 0.02],  # VII  -> to VI more often than to I (low VII)
    [0.30, 0.12, 0.25, 0.05, 0.20, 0.05, 0.03, 0.00],  # VIII
])
ASCENDING_NATURAL_MINOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.05, 0.45, 0.25, 0.10, 0.10, 0.03, 0.02, 0.00],  # I
    [0.10, 0.05, 0.60, 0.12, 0.05, 0.05, 0.03, 0.00],  # II   -> III
    [0.10, 0.05, 0.05, 0.50, 0.25, 0.03, 0.02, 0.00],  # III  -> IV/V
    [0.05, 0.05, 0.10, 0.05, 0.60, 0.10, 0.03, 0.02],  # IV   -> V
    [0.05, 0.03, 0.05, 0.05, 0.05, 0.55, 0.17, 0.05],  # V    -> VI
    [0.03, 0.02, 0.03, 0.03, 0.05, 0.05, 0.55, 0.24],  # VI   -> VII
    [0.40, 0.05, 0.05, 0.03, 0.05, 0.10, 0.05, 0.27],  # VII  -> VIII, weaker than in major
    [0.35, 0.22, 0.18, 0.10, 0.10, 0.03, 0.02, 0.00],  # VIII
])
DESCENDING_NATURAL_MINOR = np.array([
    #  I     II    III   IV    V     VI    VII   VIII
    [0.05, 0.10, 0.20, 0.10, 0.10, 0.05, 0.05, 0.35],  # I
    [0.55, 0.05, 0.10, 0.10, 0.10, 0.05, 0.03, 0.02],  # II   -> I
    [0.20, 0.55, 0.05, 0.10, 0.05, 0.03, 0.02, 0.00],  # III  -> II/I
    [0.05, 0.10, 0.60, 0.05, 0.12, 0.05, 0.03, 0.00],  # IV   -> III
    [0.05, 0.05, 0.15, 0.50, 0.05, 0.15, 0.03, 0.02],  # V    -> IV
    [0.03, 0.03, 0.05, 0.08, 0.55, 0.05, 0.18, 0.03],  # VI   -> V (VII also possible)
    [0.10, 0.03, 0.03, 0.03, 0.08, 0.68, 0.05, 0.00],  # VII  -> VI (low VII goes down)
    [0.05, 0.05, 0.10, 0.10, 0.18, 0.27, 0.20, 0.05],  # VIII
])

TRANSITION_MATRICES = {
    ("positive", "ascending"): ASCENDING_MAJOR,
    ("positive", "static"): STATIC_MAJOR,
    ("positive", "descending"): DESCENDING_MAJOR,
    ("negative", "ascending"): ASCENDING_NATURAL_MINOR,
    ("negative", "static"): STATIC_NATURAL_MINOR,
    ("negative", "descending"): DESCENDING_NATURAL_MINOR,
}


class MelodyGenerator:
    """takes the parameters of a MelodyParameters instance, chooses the key, generates the melody
    sentence by sentence (generate_main_bars) and writes finished voices as a score (write_score);
    MotifFirstGenerator in motif_first.py adds the motif work and the second voice
    attributes:
        - params (MelodyParameters) : the analysed text parameters"""

    def __init__(self, params: "MelodyParameters"):
        self.params = params

    def choose_transition_matrix(self, direction: str, assessment: str) -> np.ndarray:
        """picks the transition matrix for the wanted melodic direction and mode
        args:
            - direction (str) : "ascending", "static" or "descending"
            - assessment (str) : "positive" for major or "negative" for minor
        returns:
            - (np.ndarray) : 8 x 8 degree-to-degree transition probabilities"""

        return TRANSITION_MATRICES[(assessment, direction)]

    def generate_main_bars(self) -> tuple[dict, list[dict]]:
        """generates the main voice sentence by sentence (one bar per sentence) and rates every
        bar: picks a starting key from the first nine keys of the circle of fifths and a melodic
        direction per bar; the second voice gets its own random number generator, seeded here,
        so the melody of a seed does not change when the second voice changes
        returns:
            - relative_scales (dict) : the major scale and its relative minor
            - bars (list) : one dict per bar with 'tokens', 'mode', 'key_points' and 'score'"""

        self.second_voice_random = random.Random(random.getrandbits(32))

        start_key_index = random.choice(np.arange(len(CIRCLE_OF_FIFTHS_MAJOR) - 3))
        root = CIRCLE_OF_FIFTHS_MAJOR[start_key_index]

        # TODO: an assessment other than "positive"/"negative" always falls back to minor,
        #       while the per-sentence loop below picks a random mode in that case
        mode = "major" if self.params.assessment == "positive" else "minor"

        scale_builder = ScaleBuilder()
        relative_scales = scale_builder.relative_scales(mode, root)

        tokenizer = Tokenizer(relative_scales)
        bar_scorer = BarScorer(relative_scales)

        bars = []
        direction = None
        randomize_next_direction = False
        initialize = True
        result = None
        for assessment, durations in zip(self.params.sentence_assessments, self.params.sentence_durations):
            if assessment not in ("positive", "negative"):
                assessment = random.choice(["positive", "negative"])
            mode = "major" if assessment == "positive" else "minor"

            # direction pattern: ascending and descending alternate; a static direction is
            # repeated once and then followed by a randomly chosen one
            if not randomize_next_direction:
                if direction == "static":
                    randomize_next_direction = True

                if direction == "descending":
                    direction = "ascending"
                elif direction == "ascending":
                    direction = "descending"
                else:
                    direction = "static"
            else:
                direction = random.choices(["static", "descending", "ascending"], [0.5, 0.2, 0.3])[0]
                randomize_next_direction = False

            transition_matrix = self.choose_transition_matrix(direction, assessment)
            main_voice_generator = MainVoiceGenerator(transition_matrix,
                                                      self.params.beats_per_bar, self.params.beat_unit,
                                                      durations)

            half_steps, scale = scale_builder.scale_for_mode(relative_scales, mode)

            if initialize:
                result = main_voice_generator.generate_melody(initialize=True, hand='r',
                                                              half_steps=half_steps, scale=scale)
                initialize = False
            else:
                result = main_voice_generator.generate_melody(False, 'r', half_steps, scale,
                                                              result.prev_note_index, result.prev_note_name,
                                                              result.prev_octave_mark, result.high_register_bars)

            main_bar_tokens = tokenizer.encode_bar(result.melody, mode=mode)
            bars.append({"tokens": main_bar_tokens, "mode": mode, "key_points": result.key_points,
                         "score": bar_scorer.score_bar(main_bar_tokens, mode=mode)})

        return relative_scales, bars

    def write_score(self, main_voice: str, second_voice: str, output_dir: str, name: str) -> None:
        """puts the two voices on a piano staff (treble and bass clef), adds tempo, time signature
        and the piano MIDI instrument, and writes the score as a MIDI file and a PDF
        args:
            - main_voice (str) : the main voice as a space-separated LilyPond note string
            - second_voice (str) : the second voice as a space-separated LilyPond note string
            - output_dir (str) : folder for the files (created if missing)
            - name (str) : file name without extension
        returns:
            - None : the score is saved as <name>.midi and <name>.pdf in output_dir"""

        main_staff = abjad.Staff([abjad.Voice(main_voice, name="Voice_1")], name="Staff_1")
        second_staff = abjad.Staff([abjad.Voice(second_voice, name="Voice_2")], name="Staff_2")

        tempo_bpm = random.randint(*self.params.tempos[self.params.tempo_name])
        print("Chosen tempo:", self.params.tempo_name, tempo_bpm)

        tempo = abjad.MetronomeMark(
            reference_duration=abjad.Duration(1, self.params.beat_unit),
            units_per_minute=int(tempo_bpm),
            textual_indication=self.params.tempo_name,
        )
        first_main_note = main_staff[0][0]
        first_second_note = second_staff[0][0]

        abjad.attach(tempo, first_main_note)
        abjad.attach(abjad.TimeSignature((self.params.beats_per_bar, self.params.beat_unit)), first_main_note)
        abjad.attach(abjad.TimeSignature((self.params.beats_per_bar, self.params.beat_unit)), first_second_note)

        abjad.attach(abjad.Clef("treble"), first_main_note)
        abjad.attach(abjad.Clef("bass"), first_second_note)

        piano = r'\set Staff.midiInstrument = #"acoustic grand"'
        abjad.attach(abjad.LilyPondLiteral(piano), first_main_note)
        abjad.attach(abjad.LilyPondLiteral(piano), first_second_note)

        piano_staff = abjad.StaffGroup([main_staff, second_staff], lilypond_type="PianoStaff", name="Piano_Staff")
        score = abjad.Score([piano_staff])
        lilypond_file = abjad.LilyPondFile(
            items=[
                abjad.Block(name="score", items=[
                    score,
                    abjad.Block(name="layout"),
                    abjad.Block(name="midi", items=[
                        r"""
                        \context {
                            \Score
                            midiChannelMapping = #'instrument
                        }
                        """
                    ]),
                ])
            ]
        )

        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, name)
        abjad.persist.as_midi(lilypond_file, output_path + ".midi")
        abjad.persist.as_pdf(lilypond_file, output_path + ".pdf")


def main():
    parser = argparse.ArgumentParser(description="Turn a text into a two-voice piano piece.")
    parser.add_argument("--text-file", help="text to set to music (default: the Dickens example)")
    parser.add_argument("--analyzer", choices=["vader", "ollama", "file"], default="vader",
                        help="how to analyse the text (default: vader, works offline)")
    parser.add_argument("--model", default="qwen2.5:7b", help="Ollama model, e.g. qwen2.5:3b")
    parser.add_argument("--analysis-file", help="saved analysis to use with --analyzer file")
    parser.add_argument("--save-analysis", help="save the analysis as JSON, to repeat the run later")
    parser.add_argument("--seed", type=int, help="random seed, to get the same piece again")
    parser.add_argument("--output-dir", default="output", help="folder for the MIDI and PDF files")
    parser.add_argument("--name", default="piece", help="file name of the result, without extension")
    args = parser.parse_args()

    if args.text_file:
        with open(args.text_file, encoding="utf-8") as file:
            text = file.read()
    else:
        text = EXAMPLE_TEXT

    if args.analyzer == "vader":
        analyzer = VaderAnalyzer()
    elif args.analyzer == "ollama":
        analyzer = OllamaAnalyzer(args.model)
    else:
        if not args.analysis_file:
            parser.error("--analyzer file needs --analysis-file")
        analyzer = FileAnalyzer(args.analysis_file)

    analysis = analyzer.analyze(text)
    if args.save_analysis:
        save_analysis(analysis, args.save_analysis)

    if args.seed is not None:
        random.seed(args.seed)

    params = MelodyParameters(analysis)
    from motif_first import MotifFirstGenerator  
    melody_generator = MotifFirstGenerator(params)
    main_voice, second_voice = melody_generator.generate_voices()
    assert len(main_voice) == len(second_voice)

    print_report(check_score(main_voice, second_voice, params.beat_unit))

    main_voice_text = " ".join(" ".join(bar) for bar in main_voice)
    second_voice_text = " ".join(" ".join(bar) for bar in second_voice)
    melody_generator.write_score(main_voice_text, second_voice_text, args.output_dir, args.name)
    print(f"Saved {args.name}.midi and {args.name}.pdf in {args.output_dir}")


if __name__ == '__main__':
    main()
