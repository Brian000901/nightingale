"""Source cue intervals; overlapping text is not necessarily sung in sequence."""


def overlapping_indices(windows):
    """Return indices of all cues with a positive-duration intersection."""
    overlap = set()
    longest = None
    for index in sorted(range(len(windows)), key=lambda i: windows[i][0]):
        start, end = windows[index]
        if longest is not None and start < windows[longest][1]:
            overlap.update((longest, index))
        if longest is None or end > windows[longest][1]:
            longest = index
    return overlap
