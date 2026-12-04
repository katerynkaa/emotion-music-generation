"""Turns analysis results (from any analyzer in text_analysis.py) into the parameters the
melody generation needs."""

from text_analysis import INTENSITY_CATEGORIES, TEMPOS

ALL_DURATIONS = ("1", "2", "4", "8", "16", "16", "16")


class MelodyParameters:
    """derives every parameter the melody generation needs from analysis results: global ones
    (time signature, tempo, assessment) and per-sentence ones (assessment and the note durations
    that fit into a bar)
    attributes:
        - analysis (dict) : the analysis results this was built from (can be saved and reused)
        - beats_per_bar (int), beat_unit (int), tempo_name (str), assessment (str) : global values
        - tempos (dict) : tempo name -> (min_bpm, max_bpm)
        - sentence_assessments (list) : 'positive'/'negative' for every sentence
        - sentence_durations (list) : for every sentence, the note durations that fit into a bar"""

    def __init__(self, analysis: dict):
        self.analysis = analysis
        self.tempos = TEMPOS

        overall = analysis["overall"]
        self.assessment = str(overall["assessment"]).lower()
        self.beats_per_bar = int(overall["beats_per_bar"])
        self.beat_unit = int(overall["beat_unit"])
        self.tempo_name = overall["tempo"] if overall["tempo"] in TEMPOS else "Moderato"

        print(f'Overall emotion: {overall["overall_emotion"]}'
              f'\nTime signature: {self.beats_per_bar}/{self.beat_unit}'
              f'\nTempo: {self.tempo_name}')

        # start from the longest duration that still fits into one bar
        start_index = next((index for index, duration in enumerate(ALL_DURATIONS)
                            if (self.beats_per_bar / self.beat_unit) >= 1 / int(duration)), 0)
        available_durations = list(ALL_DURATIONS[start_index:start_index + 5])
        print('Available note durations:', available_durations)

        duration_patterns = {
            "LIFELESS": (available_durations[:2] * 3)[:5],                                 # ["2","2","2","4","4"]
            "CALM": ([available_durations[0]] + available_durations[1:3] * 2)[:5],         # ["2","4","4","8","8"]
            "MODERATE": ([available_durations[1]] + available_durations[2:4] * 2)[:5],     # ["4","8","8","16","16"]
            "ENERGETIC": (available_durations[2:] * 2)[:5],                                # ["8","8","16","16","32"]
            "HECTIC": (available_durations[3:] * 3)[:5],
        }

        self.sentence_assessments: list = []
        self.sentence_durations: list = []
        for number, result in enumerate(analysis["sentences"], start=1):
            assessment = str(result["assessment"]).lower()
            category = str(result["category"]).upper()
            if category not in INTENSITY_CATEGORIES:
                print(f"Sentence {number}: using MODERATE instead of unknown category {category}")
                category = "MODERATE"
            durations = tuple(sorted(duration_patterns[category], key=int))
            self.sentence_assessments.append(assessment)
            self.sentence_durations.append(durations)
            print(f"Sentence {number}: {result['sentence_emotion']}, {assessment}, {category} -> {durations}")
