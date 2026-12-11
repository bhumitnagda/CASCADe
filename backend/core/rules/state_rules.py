SATB_RANGES = {
    "S": (60, 81),
    "A": (55, 74),
    "T": (48, 69),
    "B": (40, 64),
}


def check_voice_range(chord: dict[str, int]) -> bool:
    return all(
        voice in chord and low <= chord[voice] <= high
        for voice, (low, high) in SATB_RANGES.items()
    )


def check_voice_spacing(chord: dict[str, int]) -> bool:
    return check_voice_crossing(chord) and check_upper_spacing(chord)


def check_voice_crossing(chord: dict[str, int]) -> bool:
    if not all(voice in chord for voice in ("S", "A", "T", "B")):
        return False
    return chord["S"] >= chord["A"] >= chord["T"] >= chord["B"]


def check_upper_spacing(chord: dict[str, int]) -> bool:
    if not all(voice in chord for voice in ("S", "A", "T", "B")):
        return False
    return chord["S"] - chord["A"] <= 12 and chord["A"] - chord["T"] <= 12


def check_chord_membership(
    chord: dict[str, int],
    allowed_pcs: set[int],
    third_pc: int,
    leading_tone_pc: int | None = None,
    seventh_pc: int | None = None,
) -> bool:
    pcs = [note % 12 for note in chord.values()]
    if not all(pc in allowed_pcs for pc in pcs):
        return False
    if third_pc not in pcs:
        return False
    if leading_tone_pc is not None and pcs.count(leading_tone_pc) > 1:
        return False
    if seventh_pc is not None and pcs.count(seventh_pc) > 1:
        return False
    return True