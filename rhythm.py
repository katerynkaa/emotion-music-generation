"""Rhythm generation: fills a bar with note durations and rearranges them into beats."""

import random
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement

import numpy as np

# standard durations used to close a bar when none of the sentence's durations fits the gap
FILLER_DURATIONS = ("1", "2", "4", "8", "16", "32")


class RhythmGenerator:
    """generates note durations for a single bar using weighted random choices and
    time signature rules
    attributes:
        - time_signature (tuple) : (beats_per_bar, beat_unit), e.g. (3, 4)
        - durations (tuple) : available duration strings, sorted from long to short
          (e.g. ('2', '4', '4', '8', '8'))
        - bar_fill (Fraction) : how much of the bar is already filled; updated every
          time a new duration is chosen
        - duration_start_probabilities (np.array) : probability of each duration as a start
        - duration_transitions (np.array) : 5 x 5 matrix of duration weights"""

    def __init__(self, beats_per_bar, beat_unit, durations):
        self.time_signature = (beats_per_bar, beat_unit)
        self.durations = durations
        self.bar_fill = Fraction(0)

        self.duration_start_probabilities = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
        self.duration_transitions = np.array([[0.1, 0.1, 0.3, 0.2, 0.3],
                                              [0.1, 0.1, 0.3, 0.2, 0.3],
                                              [0.1, 0.1, 0.3, 0.2, 0.3],
                                              [0.1, 0.1, 0.2, 0.3, 0.3],
                                              [0.1, 0.1, 0.1, 0.4, 0.3]])

    def next_duration(self) -> tuple[Fraction, str | None]:
        """chooses the next note duration among those that still fit into the rest of the bar;
        if none of the sentence's durations fits, the gap is closed with the longest standard
        duration that does, so a bar is always filled completely
        returns:
            - (bar_fill, duration) : the updated bar fill and the chosen duration string,
              or (0, None) if the bar is already full; the bar fill is then reset to 0"""

        # TODO: the weight row is picked by how much space is left in the bar, not by the
        #       previous duration, so this is not a Markov chain yet
        bar_length = Fraction(self.time_signature[0], self.time_signature[1])
        remaining = bar_length - self.bar_fill

        filler = next((duration for duration in FILLER_DURATIONS if Fraction(1, int(duration)) <= remaining), None)
        if remaining <= 0 or filler is None:
            self.bar_fill = Fraction(0)
            return self.bar_fill, None

        first_fitting_index = next((index for index, duration in enumerate(self.durations)
                                    if Fraction(1, int(duration)) <= remaining), None)
        if first_fitting_index is None:
            # none of the sentence's durations fits the gap (e.g. 1/8 left, shortest note 1/4)
            self.bar_fill += Fraction(1, int(filler))
            return self.bar_fill, filler

        row = self.duration_transitions[first_fitting_index]
        last_index = len(self.durations) - 1
        if first_fitting_index == 0:
            weights = list(row)
            candidates = self.durations[first_fitting_index:]
        elif remaining <= bar_length / 2 and first_fitting_index < last_index:
            # less than half the bar is left: drop the shortest duration and make very short
            # notes rare, sharing the weight of the long ones evenly; the shortest duration is
            # kept when it is the only one that fits
            kept_weights = row[first_fitting_index:-1]
            weights = list(kept_weights + np.sum(row[:first_fitting_index]) / len(kept_weights))
            candidates = self.durations[first_fitting_index:-1]
            for index, duration in enumerate(candidates):
                if int(duration) >= 16:
                    weights[index] *= 0.1
        else:
            kept_weights = row[first_fitting_index:]
            weights = list(kept_weights + np.sum(row[:first_fitting_index]) / len(kept_weights))
            candidates = self.durations[first_fitting_index:]

        duration = random.choices(candidates, weights=weights, k=1)[0]
        self.bar_fill += Fraction(1, int(duration))
        return self.bar_fill, duration

    def find_beat_combinations(self, durations: list[int], beat_unit: int) -> list[list[int]]:
        """finds all combinations of the given durations that fill exactly one beat
        args:
            - durations (list) : durations shorter than one beat (e.g. [8, 16, 16, 8, 16, 16])
            - beat_unit (int) : the time signature denominator (e.g. 4 for a beat of 1/4)
        returns:
            - found (list) : every distinct combination, e.g. [[8, 8], [8, 16, 16], [16, 16, 16, 16]]"""

        beat_length = Fraction(1, beat_unit)
        available = Counter(durations)
        values = sorted(available)
        # a beat holds at most beat_length / shortest duration notes
        max_size = int(beat_length / Fraction(1, max(values)))

        found: list[list[int]] = []
        for size in range(1, max_size + 1):
            for combination in combinations_with_replacement(values, size):
                if any(combination.count(value) > available[value] for value in values):
                    continue
                if sum(Fraction(1, duration) for duration in combination) == beat_length:
                    found.append(list(combination))
        return found

    def remove_durations(self, durations: list[int], chosen: list[int]) -> list[int] | None:
        """removes the chosen durations from a list of durations
        args:
            - durations (list) : the durations still to be placed
            - chosen (list) : one combination from find_beat_combinations()
        returns:
            - remaining (list | None) : the durations without the chosen ones, or None if one of
              the chosen durations is not available any more"""

        remaining = durations.copy()
        for duration in chosen:
            if duration in remaining:
                remaining.remove(duration)
            else:
                return None
        return remaining

    def _random_beat_groups(self, short_durations: list[int], beat_unit: int) -> list[list[int]] | None:
        """splits the short durations into beats by picking random beat combinations
        args:
            - short_durations (list) : durations shorter than one beat
            - beat_unit (int) : the time signature denominator
        returns:
            - groups (list | None) : one list of durations per beat, or None if the random
              choices got stuck before every duration was placed"""

        beat_count = sum(Fraction(1, duration) for duration in short_durations) / Fraction(1, beat_unit)
        if beat_count.denominator != 1:
            return None

        possible_groups = self.find_beat_combinations(short_durations, beat_unit)
        remaining_durations = short_durations.copy()
        groups = []
        while len(groups) < beat_count:
            if not possible_groups:
                return None
            chosen_group = random.choice(possible_groups)
            updated = self.remove_durations(remaining_durations, chosen_group)
            if updated is None:
                possible_groups.remove(chosen_group)
            else:
                shuffled_group = chosen_group[:]
                random.shuffle(shuffled_group)
                groups.append(shuffled_group)
                remaining_durations = updated
        return groups

    def _sequential_beat_groups(self, short_durations: list[int], beat_unit: int) -> list[list[int]]:
        """splits the short durations into beats from the longest to the shortest; this always
        works for a full bar, because every duration is a power of two that divides the beat
        args:
            - short_durations (list) : durations shorter than one beat
            - beat_unit (int) : the time signature denominator
        returns:
            - groups (list) : one list of durations per beat"""

        beat_length = Fraction(1, beat_unit)
        groups = []
        current_group = []
        filled = Fraction(0)
        for duration in sorted(short_durations):
            current_group.append(duration)
            filled += Fraction(1, duration)
            if filled == beat_length:
                random.shuffle(current_group)
                groups.append(current_group)
                current_group, filled = [], Fraction(0)
        if current_group:
            raise ValueError(f"durations {short_durations} do not fill whole beats of 1/{beat_unit}")
        return groups

    def rearrange_bar(self, bar_durations: list) -> tuple[list, list]:
        """regroups the durations of a bar so that short notes form whole beats and the bar
        makes sense rhythmically
        args:
            - bar_durations (list) : the durations of the bar as strings, in the order generated
        returns:
            - key_points (list) : 1 for every note that starts a beat, 0 otherwise
            - durations (list) : the rearranged durations as strings, or the input unchanged
              if every duration is at least one beat long"""

        beat_unit = self.time_signature[1]
        note_count = len(bar_durations)

        long_durations = [int(duration) for duration in bar_durations if int(duration) <= beat_unit]
        short_durations = [int(duration) for duration in bar_durations if int(duration) > beat_unit]

        if not short_durations:
            key_points = np.ones(len(bar_durations))
            return key_points.tolist(), bar_durations

        beat_groups = [[duration] for duration in long_durations]
        short_groups = self._random_beat_groups(short_durations, beat_unit)
        if short_groups is None:
            short_groups = self._sequential_beat_groups(short_durations, beat_unit)
        beat_groups.extend(short_groups)

        random.shuffle(beat_groups)
        position = 0
        key_points = np.zeros(note_count)
        for group in beat_groups:
            key_points[position] = 1
            position += len(group)

        flat_durations = [str(duration) for group in beat_groups for duration in group]
        print("[Rhythm]", flat_durations)
        return key_points.tolist(), flat_durations
