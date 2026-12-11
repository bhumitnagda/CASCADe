from itertools import combinations


def check_parallel_fifths(chord1: dict[str, int], chord2: dict[str, int]) -> bool:
    voices = ("S", "A", "T", "B")
    for voice1, voice2 in combinations(voices, 2):
        d1 = chord2[voice1] - chord1[voice1]
        d2 = chord2[voice2] - chord1[voice2]
        if abs(chord1[voice1] - chord1[voice2]) % 12 == 7:
            if abs(chord2[voice1] - chord2[voice2]) % 12 == 7:
                if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                    return False
    return True


def check_parallel_octaves(chord1: dict[str, int], chord2: dict[str, int]) -> bool:
    voices = ("S", "A", "T", "B")
    for voice1, voice2 in combinations(voices, 2):
        d1 = chord2[voice1] - chord1[voice1]
        d2 = chord2[voice2] - chord1[voice2]
        if abs(chord1[voice1] - chord1[voice2]) % 12 == 0:
            if abs(chord2[voice1] - chord2[voice2]) % 12 == 0:
                if (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                    return False
    return True


def check_exposed_fifths_octaves(chord1: dict[str, int], chord2: dict[str, int]) -> bool:
    soprano_motion = chord2["S"] - chord1["S"]
    bass_motion = chord2["B"] - chord1["B"]
    if soprano_motion == 0 or bass_motion == 0:
        return True
    if soprano_motion * bass_motion <= 0:
        return True
    if abs(soprano_motion) <= 2:
        return True
    outer_interval = abs(chord2["S"] - chord2["B"]) % 12
    if outer_interval in (0, 7):
        return False
    return True


def check_melodic_leap_limit(
    chord1: dict[str, int],
    chord2: dict[str, int],
    aug2_pairs: set[tuple[int, int]] | None = None,
) -> bool:
    for voice in ("S", "A", "T", "B"):
        pc1 = chord1[voice] % 12
        pc2 = chord2[voice] % 12
        interval = chord2[voice] - chord1[voice]
        magnitude = abs(interval)
        if magnitude in (6, 10, 11) or magnitude > 12:
            return False
        if magnitude == 3 and aug2_pairs is not None:
            if (pc1, pc2) in aug2_pairs or (pc2, pc1) in aug2_pairs:
                return False
    return True


def check_dissonance_resolution(
    chord1: dict[str, int],
    chord2: dict[str, int],
    dissonant_voice: str | None = None,
) -> bool:
    if dissonant_voice is None:
        return True
    resolution = chord1[dissonant_voice] - chord2[dissonant_voice]
    return 1 <= resolution <= 2