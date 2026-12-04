# Emotion-driven music from text

My system turns a text into a two-voice piano piece. It is LLM-powered, not LLM-based: the AI only handles the parameters, and all of the music generation is done in a very controlled manner, using music theory and composition basics. The outputs are a LilyPond score, a PDF and a MIDI file.

This started as a project for the seminar "Semantic music score generation", taught by Martin Hennecke at Saarland University (UdS).
![Score generated from the opening of A Christmas Carol](examples/dickens.png)

https://github.com/user-attachments/assets/2ac1b99f-ba81-4839-84e5-e195d44ab378

"Marley was dead: to begin with. There is no doubt whatever about that. The register of his
burial was signed by the clergyman, the clerk, the undertaker, and the chief mourner. Scrooge signed it:
and Scrooge's name was good upon 'Change, for anything he chose to put his hand to. Old Marley was as dead
as a door-nail. Mind! I don't mean to say that I know, of my own knowledge, what there is particularly dead
about a door-nail. I might have been inclined, myself, to regard a coffin-nail as the deadest piece of
ironmongery in the trade. But the wisdom of our ancestors is in the simile; and my unhallowed hands shall
not disturb it, or the Country's done for. You will therefore permit me to repeat, emphatically, that
Marley was as dead as a door-nail."

*The opening of Charles Dickens' "A Christmas Carol" (1843), analysed with VADER. Files: [MIDI](examples/dickens.midi) · [PDF score](examples/dickens.pdf) · [analysis](examples/dickens_analysis.json)*



## Why this approach: AI as a tool, not the whole method

I deliberately did not build an end-to-end model, such as a language model with a text-to-notes head or a network trained on scores by famous composers. Those would probably sound more polished sooner and be easier to benchmark against existing music. Here, the AI does one job: it labels the text. The music itself comes from rules I designed, based on music theory and composition principles: which notes are strong and which are weak, how the second voice answers the melody, which phrases are worth repeating. The rules are hand-coded and still limited, but every note can be traced back to a decision, and they can grow into a personal style instead of imitating the music a model was trained on. The aim is not another fully automated AI pipeline, but music with a human touch, where AI supports the process instead of replacing it.

## How it works

```mermaid
flowchart LR
    A[Text] --> B[Labeling<br/>VADER or a local LLM]
    B --> C[Parameters<br/>global and per sentence]
    C --> D[Main voice<br/>Markov chain]
    D --> G[Golden bars<br/>rated for euphony]
    G --> F[Motif work<br/>on the melody]
    F --> E[Second voice<br/>with stored counterparts]
    E --> H[LilyPond, PDF, MIDI]
```

1. **Parameters on two levels.** The whole text sets the tempo and the time signature. Each sentence becomes one bar: major if it is positive, minor if it is negative, and its intensity, from lifeless to hectic, decides the note lengths. VADER does the labeling offline; a local LLM can do it instead.
2. **Relative keys.** Positive and negative sentences share two relative keys, for example C major and A minor.
3. **Main voice.** A Markov chain writes the melody bar by bar, with hand-set matrices for ascending, descending and static bars, aiming for a wavy, euphonious line with only one culmination per bar.
4. **Golden bars.** Every bar is rated on euphony principles, starting from 100; bars that score at least 100 become golden standard bars.
5. **Motif work.** The golden bars give a dictionary of four-note phrases, which come back in the melody as repetitions, sequences and inversions, so a listener can recognize the phrasing.
6. **Second voice.** It is written note by note under the finished melody, close under it and in contrary motion where possible. Where a motif comes back, it fills in what it played under that motif before, if that fits without clashing.
7. **Output.** Repeated notes are tied, and [abjad](https://abjad.github.io/) writes the LilyPond score, the PDF and the MIDI file.

All rules and limits, in full: [docs/how_it_works.md](docs/how_it_works.md).

## Quick start

You need Python 3.12 or newer and [LilyPond](https://lilypond.org/download.html).

```bash
git clone https://github.com/katerynkaa/emotion-music-generation.git
cd emotion-music-generation
pip install -r requirements.txt
python main.py
```

This sets the Dickens example to music and saves `output/piece.midi` and `output/piece.pdf`. On Windows with several Python versions installed, use `py -3.12 -m pip install -r requirements.txt` and `py -3.12 main.py`.

<details>
<summary><b>If it stops at the very end</b> (LilyPond not found)</summary>

When the program prints the analysis and the voice-leading report but then crashes while saving the files, it can't find LilyPond: abjad calls the `lilypond` program to write both the MIDI and the PDF. Set `LILYPOND_BIN` to LilyPond's `bin` folder (on Windows, the folder that contains `lilypond.exe`):

```bash
# Git Bash / MSYS, macOS, Linux: export is needed, a plain LILYPOND_BIN=... line is not passed on to Python
export LILYPOND_BIN="/path/to/lilypond/bin"
# or for a single run
LILYPOND_BIN="/path/to/lilypond/bin" python main.py
```

```powershell
# PowerShell, for this terminal only
$env:LILYPOND_BIN = "C:\path\to\lilypond\bin"
# PowerShell, permanently (then open a new terminal; Git Bash / MSYS picks it up too)
setx LILYPOND_BIN "C:\path\to\lilypond\bin"
```

To keep the setting in Git Bash / MSYS, you can also add the `export` line to `~/.bashrc`. The line `WARNING: yacc table file version is out of date` comes from abjad's internal parser and is harmless.

</details>

More examples:

```bash
python main.py --text-file my_story.txt --seed 7
python main.py --analyzer ollama --model qwen2.5:3b --save-analysis analysis.json
python main.py --analyzer file --analysis-file examples/dickens_analysis.json --seed 4 --name dickens   # recreates the example above
```

<details>
<summary><b>All command-line options</b></summary>

| Option | What it does |
|---|---|
| `--text-file` | text to set to music (default: the Dickens example) |
| `--analyzer` | `vader` (default, offline), `ollama` (local LLM; needs `pip install ollama` and a downloaded model) or `file` (a saved analysis) |
| `--model` | Ollama model, e.g. `qwen2.5:3b` |
| `--analysis-file` | saved analysis to use with `--analyzer file` |
| `--save-analysis` | save the analysis as JSON, to repeat a run later |
| `--seed` | random seed, to get the same piece again |
| `--output-dir`, `--name` | where to save the MIDI and PDF, and under which name |

</details>

## Design decisions

- **Offline by default.** VADER runs on any laptop without downloading a multi-gigabyte model. The LLM is still an option, and every analysis can be saved and reused, so runs are reproducible.
- **A motive-based self-correction.** The piece corrects itself with its own best material: its golden phrases come back as repetitions, sequences and inversions, so a listener can recognize the phrasing, without any outside music.
- **Strong and weak notes in the Markov weights.** The weights are set by hand around the strong and weak notes of every key. The second degree, for example, usually resolves to the third, so it leads up to the third in the ascending matrix and down to the first in the descending one. Everything I don't want the melody to do is made less likely by lowering weights.
- **Melody and motifs first, then the second voice.** The melody is created bar by bar, a pattern I follow throughout, and its motifs are settled before the second voice starts, so the second voice can bring back its own counterpart whenever a motif returns.

## Evaluation: the baseline

These are the goals I set for the model. `python evaluate.py` generates 320 pieces with random parameters (8 time signatures × 40 seeds) and measures each goal; the results are the baseline for future versions.

| Goal | Measured as | Result |
|---|---|---|
| **Melody** | | |
| A wavy movement with subtle ups and downs | bars of 4 or more notes with 1 to 3 changes of direction | 60.8% |
| Only one culmination per bar | bars whose highest note is reached once | 77.8% |
| Mostly within one octave | bars that span at most an octave | 91.0% |
| No crazy jumps | leaps larger than a fifth | 3.4% of moves |
| No multiple jumps in one bar | bars with at most one leap larger than a third | 85.7% |
| An ending on a stable degree | bars ending on I, III or V | 63.6% |
| Golden standard bars | bars scoring 100 or more | 46.4% |
| **Second voice** | | |
| Close under the melody | notes 1 to 12 semitones under the melody (before the move to the bass) | 99.5%, never crossing |
| Smooth | leaps of at most a fifth | 98.2% of moves |
| Contrary motion where possible | moves in opposite directions, when both voices move | 31.5% |
| **Both voices** | | |
| No leaps larger than an octave | leaps | 0 |
| Consonance on the beat | beats with a third, sixth, fifth or octave between the voices | 100% |
| No parallel fifths or octaves | of the moves where both voices move | 0.0% |
| **Motifs** | | |
| Phrasing a listener can recognize | four-note groups of the melody that come back with their rhythm | 12% |
| Motifs in both voices | motif occurrences / bass counterparts reused, per piece | 9.6 / 3.0 |

The hard rules hold everywhere. The weakest goals so far are contrary motion, wave-like bars and endings on a stable degree, so those are the next things to work on.

## Limitations and next steps

- One bar per sentence, and no cadences or larger form yet. The only memory of what happened before is the last note of the previous bar: there is no window and no global awareness of the earlier bars.
- It works best with prose, where an idea spans many sentences and is more direct. Poems, such as slam poetry, gave long passages broken by short bursts of sixteenth notes.
- The rhythm is not learned, and there is no mechanism for adding rests or dotted notes (dotted notes only appear where a counterpart is shortened). Without them, the motifs and the shape of the music are hard to recognize beyond major or minor.
- A stored counterpart only moves by whole octaves, so under sequences and inversions it often clashes and a new one is written instead. Moving it along with the sequence could keep more of them.
- VADER only reads English, misses irony and doesn't measure intensity, so intensity is estimated from punctuation and sentence length.
- Whether listeners hear the intended emotion has not been tested yet.

Smaller limitations are listed in [docs/how_it_works.md](docs/how_it_works.md#more-limitations).

## Project structure

| File | Contents |
|---|---|
| `main.py` | command line, melody generation and writing the score |
| `text_analysis.py` | VADER, Ollama and saved-file analyzers |
| `parameters.py` | turns an analysis into musical parameters |
| `voices.py` | main voice (Markov chain) and second voice (scored candidates) |
| `rhythm.py` | note durations that fill each bar |
| `octaves.py` | octave marks and hand ranges |
| `tokenizer.py` | packs notes into integer tokens; golden bar rating, phrase dictionary and motif substitution |
| `motif_first.py` | puts it together: melody and motifs first, then the second voice with stored counterparts |
| `voice_leading.py` | two-voice rule checks and the report |
| `evaluate.py` | measures the goals of the model over many pieces |
| `test_generation.py` | tests (`python test_generation.py`) |
| `examples/` | example score, audio and analysis |
| `docs/how_it_works.md` | the full description of every step and the smaller limitations |

## Texts and usage

Use texts in the public domain, for example from [Project Gutenberg](https://www.gutenberg.org). In the EU a text is free once its author has been dead for more than 70 years; translations have their own copyright.

The system and its parts may only be used for teaching purposes by Martin Hennecke. Artistic reuse, redistribution, publication, commercial use and open-source reuse are not permitted. See `USAGE_PERMISSION.txt`.

---

Kateryna Lozinska · Master's student in Data Science and Artificial Intelligence, Saarland University
