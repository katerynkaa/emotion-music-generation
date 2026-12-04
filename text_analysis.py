"""Turns a text into analysis results, in one of three ways:

- VaderAnalyzer: offline, with the VADER sentiment lexicon (pip install vaderSentiment); no model needed
- OllamaAnalyzer: with a local LLM through Ollama (pip install ollama, plus a downloaded model)
- FileAnalyzer: reads analysis results saved earlier as JSON, so a run can be repeated exactly

Every analyzer returns the same structure:
    {"overall": {"overall_emotion", "assessment", "beats_per_bar", "beat_unit", "tempo"},
     "sentences": [{"sentence", "sentence_emotion", "assessment", "category"}, ...]}"""

import json
import re
import statistics

EMOTION_WHEEL = {
    "Happy": {
        "Playful": ["Aroused", "Cheeky"],
        "Content": ["Free", "Joyful"],
        "Interested": ["Curious", "Inquisitive"],
        "Proud": ["Successful", "Confident"],
        "Accepted": ["Respected", "Valued"],
        "Powerful": ["Courageous", "Creative"],
        "Peaceful": ["Loving", "Thankful"],
        "Trusting": ["Sensitive", "Intimate"],
        "Optimistic": ["Hopeful", "Inspired"],
    },
    "Sad": {
        "Lonely": ["Isolated", "Abandoned"],
        "Vulnerable": ["Victimized", "Fragile"],
        "Despair": ["Grief", "Powerless"],
        "Guilty": ["Ashamed", "Remorseful"],
        "Depressed": ["Empty", "Inferior"],
        "Hurt": ["Disappointed", "Embarrassed"],
    },
    "Disgusted": {
        "Repelled": ["Awful", "Hesitant"],
        "Disappointing": ["Disapproving", "Embarrassed"],
        "Awful": ["Nauseated", "Detestable"],
        "Revolted": ["Horrified", "Appalled"],
    },
    "Angry": {
        "Critical": ["Dismissive", "Skeptical"],
        "Distant": ["Withdrawn", "Numb"],
        "Frustrated": ["Annoyed", "Infuriated"],
        "Aggressive": ["Hostile", "Provoked"],
        "Mad": ["Jealous", "Furious"],
        "Bitter": ["Violated", "Indignant"],
        "Humiliated": ["Ridiculed", "Disrespected"],
        "Let down": ["Betrayed", "Resentful"],
    },
    "Fearful": {
        "Threatened": ["Exposed", "Nervous"],
        "Rejected": ["Excluded", "Persecuted"],
        "Weak": ["Worthless", "Insignificant"],
        "Insecure": ["Inadequate", "Inferior"],
        "Anxious": ["Overwhelmed", "Worried"],
        "Scared": ["Helpless", "Frightened"],
    },
    "Bad": {
        "Bored": ["Indifferent", "Apathetic"],
        "Busy": ["Pressured", "Rushed"],
        "Stressed": ["Overwhelmed", "Out of control"],
        "Tired": ["Sleepy", "Unfocussed"],
    },
    "Surprised": {
        "Startled": ["Shocked", "Dismayed"],
        "Confused": ["Disillusioned", "Perplexed"],
        "Amazed": ["Astonished", "Awe"],
        "Excited": ["Eager", "Energetic"],
    },
}
TERTIARY_EMOTIONS = [emotion
                     for secondary in EMOTION_WHEEL.values()
                     for tertiary in secondary.values()
                     for emotion in tertiary]

TEMPOS = {
    'Larghissimo': (15, 25), 'Grave': (25, 45),
    'Lentissimo': (25, 48), 'Largo': (40, 60),
    'Lento': (45, 60), 'Larghetto': (60, 66),
    'Adagio': (66, 76), 'Adagietto': (72, 76),
    'Andante': (76, 108), 'Andantino': (80, 108),
    'Andante Moderato': (92, 112),
    'Moderato': (108, 120), 'Allegretto': (112, 124),
    'Allegro Moderato': (116, 120),
    'Allegro': (120, 168), 'Vivace': (140, 176),
    'Allegrissimo': (172, 176), 'Vivacissimo': (172, 176),
    'Presto': (168, 200), 'Prestissimo': (200, 220),
}
INTENSITY_CATEGORIES = ("LIFELESS", "CALM", "MODERATE", "ENERGETIC", "HECTIC")


def split_sentences(text: str) -> list[str]:
    """splits a text into sentences after ".", "!" or "?" followed by a space, keeping the
    punctuation (VADER uses "!" for intensity) and joining line breaks inside a sentence
    args:
        - text (str) : the input text
    returns:
        - (list) : the sentences, without empty ones"""

    # TODO: abbreviations like "Mr." still end a sentence
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [" ".join(part.split()) for part in parts if part.strip(" .!?\n")]


class FileAnalyzer:
    """reads analysis results saved earlier with save_analysis()
    attributes:
        - path (str) : path of the JSON file"""

    def __init__(self, path: str):
        self.path = path

    def analyze(self, text: str = "") -> dict:
        """loads the saved results; the text is not needed, because the file already contains
        the sentences
        returns:
            - (dict) : the analysis results"""

        with open(self.path, encoding="utf-8") as file:
            return json.load(file)


def save_analysis(analysis: dict, path: str) -> None:
    """saves analysis results as JSON, so the same piece can be generated again later
    args:
        - analysis (dict) : the analysis results
        - path (str) : where to save them"""

    with open(path, "w", encoding="utf-8") as file:
        json.dump(analysis, file, ensure_ascii=False, indent=2)


class VaderAnalyzer:
    """analyses a text offline with the VADER sentiment lexicon; VADER gives every sentence a
    compound score between -1 (very negative) and +1 (very positive), which is turned into the
    same parameters the LLM would return, using simple, documented rules (English texts only)"""

    NEUTRAL_LIMIT = 0.05      # |compound| below this counts as neutral

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.vader = SentimentIntensityAnalyzer()

    def _intensity(self, sentence: str, scores: dict) -> float:
        """estimates how agitated a sentence is; VADER only measures how positive or negative a
        sentence is, so the size of that score counts a little, and the signs of agitation
        count more: exclamation marks, words in capitals and short, punchy sentences
        (long, flowing sentences count as calmer)"""

        words = sentence.split()
        capital_words = sum(1 for word in words if len(word) > 1 and word.isupper())
        intensity = 0.4 * abs(scores["compound"])
        intensity += 0.3 * min(sentence.count("!"), 2) + 0.1 * min(capital_words, 3)
        if len(words) <= 5:
            intensity += 0.2
        elif len(words) >= 18:
            intensity -= 0.1
        return intensity

    def _category(self, sentence: str, scores: dict) -> str:
        """maps the intensity to one of the five categories; long, fully neutral sentences
        count as LIFELESS"""

        intensity = self._intensity(sentence, scores)
        if scores["neu"] >= 0.85 and len(sentence.split()) >= 12 and intensity < self.NEUTRAL_LIMIT:
            return "LIFELESS"
        if intensity < 0.15:
            return "CALM"
        if intensity < 0.4:
            return "MODERATE"
        if intensity < 0.7:
            return "ENERGETIC"
        return "HECTIC"

    def analyze(self, text: str) -> dict:
        """analyses every sentence, then derives the global parameters from all of them
        args:
            - text (str) : the input text
        returns:
            - (dict) : the analysis results"""

        raw_sentences = split_sentences(text)
        scored = [(sentence, self.vader.polarity_scores(sentence)) for sentence in raw_sentences]
        compounds = [scores["compound"] for _, scores in scored]

        overall_compound = statistics.fmean(compounds) if compounds else 0.0
        overall_assessment = "positive" if overall_compound >= 0 else "negative"

        sentences = []
        previous_assessment = overall_assessment
        for sentence, scores in scored:
            compound = scores["compound"]
            if abs(compound) < self.NEUTRAL_LIMIT:
                assessment = previous_assessment   # neutral: keep the mood of the sentence before
                emotion = "neutral"
            else:
                assessment = "positive" if compound > 0 else "negative"
                emotion = f"{assessment} ({compound:+.2f})"
            sentences.append({"sentence": sentence, "sentence_emotion": emotion,
                              "assessment": assessment, "category": self._category(sentence, scores)})
            previous_assessment = assessment

        # a mood that stays the same is a lasting state -> more beats per bar;
        # a mood that changes a lot is transient -> fewer beats per bar
        # (the spread of the scores is 0 for a steady text and rarely above 0.7)
        mood_spread = statistics.pstdev(compounds) if len(compounds) > 1 else 0.0
        beats_per_bar = max(2, min(7, round(7 - 7 * mood_spread)))

        # stable sentence lengths -> beat unit 2; very different lengths -> beat unit 8
        lengths = [len(sentence.split()) for sentence in raw_sentences] or [1]
        length_variation = statistics.pstdev(lengths) / statistics.fmean(lengths)
        beat_unit = 2 if length_variation < 0.35 else 4 if length_variation < 0.7 else 8

        # the tempo follows the average agitation, measured the same way as the categories
        intensities = [self._intensity(sentence, scores) for sentence, scores in scored]
        mean_intensity = max(0.0, statistics.fmean(intensities)) if intensities else 0.0
        target_bpm = 60 + 120 * min(mean_intensity, 1.0)
        tempo = min(TEMPOS, key=lambda name: abs(sum(TEMPOS[name]) / 2 - target_bpm))

        overall = {"overall_emotion": f"{overall_assessment} (mean compound {overall_compound:+.2f})",
                   "assessment": overall_assessment, "beats_per_bar": beats_per_bar,
                   "beat_unit": beat_unit, "tempo": tempo}
        return {"overall": overall, "sentences": sentences}


class OllamaAnalyzer:
    """analyses a text with a local LLM through Ollama
    attributes:
        - model_name (str) : the Ollama model, e.g. "qwen2.5:7b" or the smaller "qwen2.5:3b" """

    SYSTEM_PROMPT = "You are a music emotion analysis engine. Return valid JSON only."
    MODEL_OPTIONS = {"temperature": 0.15, "top_p": 0.7, "num_ctx": 1024}

    def __init__(self, model_name: str = "qwen2.5:7b"):
        self.model_name = model_name

    @staticmethod
    def clean_json_response(response_text: str) -> str:
        """removes the ```json fences the model sometimes puts around its answer"""

        response_text = response_text.strip()
        if response_text.startswith("```json"):
            response_text = response_text[7:]
        if response_text.startswith("```"):
            response_text = response_text[3:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        return response_text.strip()

    def _ask_model(self, prompt: str) -> dict:
        """sends a prompt to the local model and parses its JSON answer"""

        from ollama import chat  # imported here, so the other analyzers work without Ollama

        # TODO: add error handling; one malformed answer currently stops the whole program
        response = chat(
            model=self.model_name,
            messages=[{"role": "system", "content": self.SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            options=self.MODEL_OPTIONS,
        )
        return json.loads(self.clean_json_response(response['message']['content']))

    def analyze(self, text: str) -> dict:
        """asks the model about the whole text, then about every sentence
        args:
            - text (str) : the input text
        returns:
            - (dict) : the analysis results"""

        overall_prompt = f"""
            Analyze the emotional and rhythmic characteristics of this text: {text}
            AVAILABLE_EMOTIONS: {TERTIARY_EMOTIONS}
            AVAILABLE_TEMPOS: {list(TEMPOS)}

            RULES:
            - overall_emotion must EXACTLY match one from AVAILABLE_EMOTIONS
            - assess overall_emotion with EITHER 'positive' OR 'negative'
            - beats_per_bar MUST be one integer from [2,3,4,5,6,7]
                - if overall_emotion can be considered short/transient -> smaller beats_per_bar
                - if overall_emotion can be considered long-lasting/state -> larger beats_per_bar
            - beat_unit MUST be one integer from [2,4,8]
                - stable sentence lengths throughout the text -> smaller beat_unit
                - highly varying sentence lengths throughout the text -> larger beat_unit
            - tempo must EXACTLY match one from AVAILABLE_TEMPOS

            OUTPUT JSON ONLY:
            {{"overall_emotion": "", "assessment": "", "beats_per_bar": <int>, "beat_unit": <int>, "tempo": ""}}
            """
        overall = self._ask_model(overall_prompt)

        sentences = []
        for sentence in split_sentences(text):
            sentence_prompt = f"""
                Analyze this sentence: {sentence}.
                AVAILABLE_EMOTIONS: {TERTIARY_EMOTIONS}
                CATEGORIES: {", ".join(INTENSITY_CATEGORIES)}

                RULES:
                - sentence_emotion: pick EXACTLY one from AVAILABLE_EMOTIONS
                - assessment: evaluate sentence_emotion with EITHER 'positive' OR 'negative'
                - category: describe the intensity of sentence_emotion with EXACTLY one category from CATEGORIES

                OUTPUT JSON ONLY, no explanation:
                {{"sentence_emotion": "", "assessment": "", "category": ""}}
                """
            result = self._ask_model(sentence_prompt)
            result["sentence"] = sentence
            sentences.append(result)
        return {"overall": overall, "sentences": sentences}
