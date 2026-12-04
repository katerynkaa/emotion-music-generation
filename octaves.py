"""Octave handling: picks LilyPond octave marks so that consecutive notes never jump
by more than an octave and stay in a sensible range for each hand."""

ALL_NOTES = ("c", "cs", "d", "ds", "e", "f", "fs", "g", "gs", "a", "as", "b")
OCTAVE_MARKS = (",,,,", ",,,", ",,", ",", "", "'", "''", "'''")
RIGHT_HAND_MARKS = ("'", "''", "'''")
LEFT_HAND_MARKS = (",,,", ",,", ",", "")


class OctaveLogic:
    """chooses LilyPond octave marks for notes
    attributes:
        - all_notes (tuple) : the twelve chromatic note names in LilyPond style
        - all_notes_lookup (dict) : note name -> position in all_notes
        - octave_marks (list) : LilyPond octave marks from lowest to highest
        - octave_marks_lookup (dict) : octave mark -> position in octave_marks"""

    def __init__(self):
        self.all_notes = ALL_NOTES
        self.all_notes_lookup = {note: index for index, note in enumerate(ALL_NOTES)}
        self.octave_marks = list(OCTAVE_MARKS)
        self.octave_marks_lookup = {mark: index for index, mark in enumerate(OCTAVE_MARKS)}

    def octave_positions(self, scale_notes: list) -> list[int]:
        """marks for every note of a scale in which octave it lies, counting from 0 and
        moving up whenever the note names wrap around (e.g. from "b" to "c")
        args:
            - scale_notes (list) : note names of the scale in ascending order
        returns:
            - positions (list) : one octave number per note"""

        prev_index = -1
        positions = []
        current_octave = 0
        for note in scale_notes:
            note_index = self.all_notes_lookup[note]
            if note_index <= prev_index:
                current_octave += 1
            positions.append(current_octave)
            prev_index = note_index
        return positions

    def shift_octave(self, current_mark: str, octaves: int, hand: str) -> str:
        """moves an octave mark one octave down (-1), keeps it (0) or moves it up (1), then
        keeps the result inside the range of the given hand
        args:
            - current_mark (str) : the current LilyPond octave mark
            - octaves (int) : -1, 0 or 1
            - hand (str) : "l" for left, "r" for right
        returns:
            - result (str) : the new octave mark"""

        if current_mark not in self.octave_marks:
            raise ValueError(f"unknown octave mark: {current_mark}")

        current_index = self.octave_marks_lookup[current_mark]
        new_index = current_index
        if octaves == -1:
            new_index = max(0, current_index - 1)
        elif octaves == 1:
            new_index = min(len(self.octave_marks) - 1, current_index + 1)

        result = self.octave_marks[new_index]
        if hand.lower() == "r" and result not in RIGHT_HAND_MARKS:
            result = "'" if result == "" else "'''"
        if hand.lower() == "l" and result not in LEFT_HAND_MARKS:
            result = ",,," if result == ",,,," else ""
        return result

    def _fit_to_hand(self, new_index: int, hand: str) -> str:
        """clamps an octave position to the valid range and to the range of the given hand
        args:
            - new_index (int) : wanted position in octave_marks
            - hand (str) : "l" for left, "r" for right
        returns:
            - result (str) : the octave mark to use"""

        new_index = max(0, min(len(self.octave_marks) - 1, new_index))
        result = self.octave_marks[new_index]
        if hand.lower() == "r" and result not in RIGHT_HAND_MARKS:
            result = "'" if new_index < self.octave_marks_lookup["'"] else "'''"
        elif hand.lower() == "l" and result not in LEFT_HAND_MARKS:
            result = "" if new_index > self.octave_marks_lookup[""] else ",,,"
        return result

    def choose_octave_chromatic(self, prev_octave_mark: str, prev_note_index: int,
                                next_note_index: int, half_steps: list, hand: str) -> str:
        """chooses the octave of the next note by taking the shorter way round the chromatic
        circle, so the melody never jumps by more than an octave
        args:
            - prev_octave_mark (str) : octave mark of the previous note
            - prev_note_index (int) : index of the previous note in the note sequence
            - next_note_index (int) : index of the next note in the note sequence
            - half_steps (list) : half steps between neighbouring notes of the sequence
            - hand (str) : "l" for left, "r" for right
        returns:
            - (str) : octave mark for the next note"""

        if prev_note_index == next_note_index:
            return prev_octave_mark

        if prev_note_index < next_note_index:
            forward_steps = sum(half_steps[prev_note_index:next_note_index])
            backward_steps = sum(half_steps[next_note_index:]) + sum(half_steps[:prev_note_index])
            octave_change = 0 if forward_steps <= backward_steps else -1
        else:
            backward_steps = sum(half_steps[next_note_index:prev_note_index])
            forward_steps = sum(half_steps[prev_note_index:]) + sum(half_steps[:next_note_index])
            octave_change = 1 if forward_steps <= backward_steps else 0

        new_index = self.octave_marks_lookup[prev_octave_mark] + octave_change
        return self._fit_to_hand(new_index, hand)

    def choose_octave_in_scale(self, prev_octave_mark: str,
                               prev_note_index: int, prev_note_octave: int,
                               next_note_index: int, next_note_octave: int,
                               half_steps: list, hand: str) -> str:
        """chooses the octave of the next note inside the current scale, taking the shorter
        way between the two notes so the melody never jumps by more than an octave
        args:
            - prev_octave_mark (str) : octave mark of the previous note
            - prev_note_index (int) : index of the previous note in the scale
            - prev_note_octave (int) : octave position of the previous note inside the scale
            - next_note_index (int) : index of the next note in the scale
            - next_note_octave (int) : octave position of the next note inside the scale
            - half_steps (list) : half steps between neighbouring scale degrees
            - hand (str) : "l" for left, "r" for right
        returns:
            - (str) : octave mark for the next note"""

        if prev_note_index == next_note_index:
            return prev_octave_mark

        if prev_note_index < next_note_index:
            forward_steps = sum(half_steps[prev_note_index:next_note_index])
            backward_steps = sum(half_steps[next_note_index:]) + sum(half_steps[:prev_note_index])
        else:
            backward_steps = sum(half_steps[next_note_index:prev_note_index])
            forward_steps = sum(half_steps[prev_note_index:]) + sum(half_steps[:next_note_index])
        forward_is_shorter = forward_steps <= backward_steps

        octave_change = next_note_octave - prev_note_octave
        if prev_note_index < next_note_index and not forward_is_shorter:
            octave_change -= 1
        elif prev_note_index > next_note_index and forward_is_shorter:
            octave_change += 1

        new_index = self.octave_marks_lookup[prev_octave_mark] + octave_change
        return self._fit_to_hand(new_index, hand)
