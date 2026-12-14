"""Reading the animal and the session of a scan from its file name.

The lab names a scan after the animal and the day of the scan, as in
`236_Day7`. The toy scan follows the BIDS pattern `sub-<animal>_ses-<session>`.
A name of another kind is left as it is: nothing is guessed.
"""

import re
from dataclasses import dataclass

_LAB_NAME = re.compile(
    r"^(?P<animal>[A-Za-z]*\d+)_day(?P<session>[0-9][\w-]*?)(\.nii)?(\.gz)?$", re.I
)
_BIDS_NAME = re.compile(r"^sub-(?P<animal>[A-Za-z0-9]+)_ses-(?P<session>[A-Za-z0-9]+)")


@dataclass(frozen=True)
class ScanLabel:
    """Which animal a scan shows and when.

    Attributes:
        animal: The name of the animal.
        session: The day or the session of the scan, as written in the file name.
        session_word: `"day"` or `"session"`, the word the file name uses.
    """

    animal: str
    session: str
    session_word: str

    @property
    def text(self) -> str:
        """The label as shown to a person, such as `Animal 236, day 7`."""
        return f"Animal {self.animal}, {self.session_word} {self.session}"


def scan_label(name: str) -> ScanLabel | None:
    """Read the animal and the session from the file name of a scan.

    Args:
        name: The file name.

    Returns:
        The label, or `None` when the name follows neither known pattern.
    """
    lab = _LAB_NAME.match(name)
    if lab:
        return ScanLabel(lab["animal"], lab["session"], "day")
    bids = _BIDS_NAME.match(name)
    if bids:
        return ScanLabel(bids["animal"], bids["session"], "session")
    return None


def session_order(label: ScanLabel) -> tuple[int, str]:
    """Give a key that sorts the sessions of one animal in time.

    Args:
        label: The label of a scan.

    Returns:
        The leading number of the session, then its full text.
    """
    number = re.match(r"\d+", label.session)
    return (int(number[0]) if number else 0, label.session)
