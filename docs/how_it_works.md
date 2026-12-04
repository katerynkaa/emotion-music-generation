# How it works, in detail

The full description of every step. The [README](../README.md) has the short version.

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

1. **Parameters on two levels.** First the labeling is done on a global scale, on the entire poem or whatever input you use. It chooses the tempo, the beats per bar and the beat unit, and one emotion from the third level of the emotion wheel, just for the human reader to understand which emotion was assigned to the entire piece. Then comes the per-sentence analysis: again an emotion for the human observer, whether the sentence is positive or negative, and one of five categories from lifeless to hectic. Positive translates into major and negative into minor. The category governs the durations allowed inside one bar, from the longest notes in lifeless to the shortest in hectic: in 4/4, lifeless gets whole and half notes, calm whole, half and quarter notes, and hectic only eighths and sixteenths. By default the offline [VADER](https://github.com/cjhutto/vaderSentiment) analyzer does the labeling; a local LLM (Qwen 2.5 through [Ollama](https://ollama.com)) can do it instead.
2. **Relative keys.** Since sentences can be both positive and negative, the piece is created in two relative keys, for example C major and A minor.
3. **Main voice.** The melody is created bar by bar with a Markov chain over the scale degrees. I decided to control the direction of the melody: ascending, descending and static bars each use a different transition matrix, for major and for minor. I wanted some level of euphony inside the melody: a wavy movement with subtle ups and downs, only one culmination per bar, and a melody that exists mostly within the octave it started in. Pitch generation and octave generation are decoupled: the octave of each note is chosen to keep the distance to the previous note as small as possible. Choosing the largest durations that still fit into the bar gives something a little generic, so the durations are then rearranged to introduce more interesting rhythmic patterns.
4. **Golden bars.** Up to this point the process is mostly random: there is no objective "this sounds good, this does not". To assess a bar, I encode every note as one token (scale degree × 100 + octave × 1000 + duration) and rate the bar on euphony principles, starting from 100. A wave-like melody, no crazy jumps, no multiple jumps in one bar and an ending on a stable degree give extra points; a long bar that never changes direction loses points. Bars that score at least 100, the starting score, become golden standard bars.
5. **Self-correction with motif work.** The golden bars are broken down into phrases of four notes, which gives a dictionary of phrases to reuse, and the three most frequent phrases become the motifs of the piece. Where a pattern in the raw melody fits a golden phrase, the phrase is substituted, to create phrasing a human listener can recognize. A motif can also come back as a sequence (the same shape starting on another note) or as an inversion (mirrored), wherever the raw melody already moves in mostly the same directions. A motif keeps its own rhythm where it fits, if needed twice as fast or twice as slow, so the bar keeps its length and its average note length; otherwise it takes over the durations of the raw draft. Each substitution is moved by whole octaves to fit and stays in the right hand's range. This happens on the melody alone, and every motif occurrence is tracked: the place the motif came from, and every repetition, sequence and inversion of it.
6. **Second voice with a memory for motifs.** The second voice is written once the melody is finished, note by note along it. Where it can, it moves in contrary motion: if the main melody is ascending, the second voice descends, and vice versa. It stays 1 to 12 semitones under the melody and avoids big leaps; every candidate note is scored against these and other two-voice rules, and a fourth above it counts as a dissonance. Where a motif starts, the second voice fills in what it played under that motif before, moved by whole octaves if needed. The last second-voice note before the motif decides how: if the stored counterpart's 1st note lies within an octave of it, the whole counterpart is used; if only the 2nd does, notes 2 to 4, lasting 1/2, 1/4 and 1/4 of the motif; if the 3rd, notes 3 and 4, lasting half the motif each; if the 4th, the counterpart backwards (4-3-2-1). Lengths that are not a plain note are written with dots and ties. A counterpart only fits if every note stays within an octave under the melody and it adds no dissonance on a beat, no parallel fifths or octaves and no tritone or seventh leap. If several fit, the one with the best score wins; if none fits, a new counterpart is written and stored, up to four per motif. The finished voice is moved down an octave into the bass.
7. **Output.** In some spots the music was a little too fast and hard to follow, so when a voice repeats a note, the two are tied and the note sounds only once, which offloads a little of what is happening. [abjad](https://abjad.github.io/) then writes the LilyPond score, the PDF and the MIDI file, and a short voice-leading report is printed.

## More limitations

The main limitations are listed in the [README](../README.md#limitations-and-next-steps). These are the smaller ones:

- The main voice is a plain Markov chain: its melodic rules are encouraged, not enforced.
- Repeated notes are always tied, which can make a voice stand still.
- Pieces whose golden bars have fewer than four notes get no motifs at all.
- Notation: no key signature is printed, and flat keys are spelled with sharps.
- Sentence splitting breaks on abbreviations like "Mr.", and LLM answers are not validated.
