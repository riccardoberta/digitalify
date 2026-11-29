"""
Device profiles: what the planner and the operators need to know about an FPGA.

A :class:`Device` gathers, in one place, the facts that would otherwise be
hard-coded in the generator: the width of the DSP multiplier (which decides
how many pipeline registers a wide product needs), the resources available
(to size the folding) and a nominal clock (the default throughput target).

Profiles are looked up by part name (``"xc7a200t"``), by board alias
(``"nexys_video"``, ``"kv260"``) or by family (``"7series"``, generic sizes):

>>> from digitalify import get_device
>>> get_device("kv260").dsp
(27, 18)

A custom part is a :class:`Device` built by hand, or a variant of a known
one: ``dataclasses.replace(get_device("ultrascale_plus"), name="mine", luts=...)``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

#: Multiplier of one DSP block per family (signed operand widths), and a
#: nominal clock that a pipelined design reaches comfortably on that family.
FAMILIES = {
    #                  DSP block     multiplier  clock MHz
    "7series":        ("DSP48E1",    (25, 18),   200),
    "ultrascale":     ("DSP48E2",    (27, 18),   300),
    "ultrascale_plus": ("DSP48E2",   (27, 18),   300),
    "versal":         ("DSP58",      (27, 24),   350),
}


@dataclass(frozen=True)
class Device:
    """
    Parameters
    ----------
    name : str
        Part name (or family name for a generic profile).
    family : str
        One of :data:`FAMILIES`.
    luts, ffs, dsps : int
        Logic resources (6-input LUTs, flip-flops, DSP blocks).
    brams : float
        36 Kb block RAMs.
    urams : int
        288 Kb UltraRAMs (0 where the family has none).
    """

    name: str
    family: str
    luts: int
    ffs: int
    dsps: int
    brams: float
    urams: int = 0

    def __post_init__(self):
        if self.family not in FAMILIES:
            raise ValueError(f"Unknown device family '{self.family}'; known: {sorted(FAMILIES)}.")

    @property
    def dsp_block(self) -> str:
        return FAMILIES[self.family][0]

    @property
    def dsp(self) -> tuple[int, int]:
        """Signed operand widths ``(A, B)`` of one DSP multiplier."""
        return FAMILIES[self.family][1]

    @property
    def clock_mhz(self) -> float:
        """Nominal clock of a pipelined design (default throughput target)."""
        return float(FAMILIES[self.family][2])

    def fits_one_dsp(self, a_bits: int, b_bits: int) -> bool:
        """Whether a signed ``a_bits x b_bits`` product fits one DSP multiplier."""
        wa, wb = self.dsp
        return (a_bits <= wa and b_bits <= wb) or (a_bits <= wb and b_bits <= wa)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        return (f"{self.name} ({self.family}: {self.luts:,} LUT, {self.ffs:,} FF, "
                f"{self.dsps:,} {self.dsp_block} {self.dsp[0]}x{self.dsp[1]}, "
                f"{self.brams:g} BRAM36" + (f", {self.urams} URAM" if self.urams else "") + ")")


_PARTS = [
    Device("xc7a35t", "7series", 20_800, 41_600, 90, 50),
    Device("xc7a100t", "7series", 63_400, 126_800, 240, 135),
    Device("xc7a200t", "7series", 134_600, 269_200, 740, 365),
    Device("xc7z020", "7series", 53_200, 106_400, 220, 140),
    Device("xc7z045", "7series", 218_600, 437_200, 900, 545),
    Device("xck26", "ultrascale_plus", 117_120, 234_240, 1_248, 144, 64),
    Device("xczu3eg", "ultrascale_plus", 70_560, 141_120, 360, 216, 0),
    Device("xczu7ev", "ultrascale_plus", 230_400, 460_800, 1_728, 312, 96),
    Device("xczu9eg", "ultrascale_plus", 274_080, 548_160, 2_520, 912, 0),
    Device("xcvu9p", "ultrascale_plus", 1_182_240, 2_364_480, 6_840, 2_160, 960),
    Device("xcku040", "ultrascale", 242_400, 484_800, 1_920, 600, 0),
    Device("xcvc1902", "versal", 899_840, 1_799_680, 1_968, 967, 463),
    Device("xcve2302", "versal", 150_272, 300_544, 464, 151, 46),
]

#: Board → part.
BOARDS = {
    "basys3": "xc7a35t",
    "arty_a7_35": "xc7a35t",
    "arty_a7_100": "xc7a100t",
    "nexys_a7": "xc7a100t",
    "nexys_video": "xc7a200t",
    "pynq_z1": "xc7z020",
    "pynq_z2": "xc7z020",
    "zedboard": "xc7z020",
    "zc706": "xc7z045",
    "kv260": "xck26",
    "ultra96": "xczu3eg",
    "zcu104": "xczu7ev",
    "zcu102": "xczu9eg",
    "vcu118": "xcvu9p",
    "kcu105": "xcku040",
    "vck190": "xcvc1902",
    "vek280": "xcve2302",
}

DEVICES: dict[str, Device] = {d.name: d for d in _PARTS}

# Generic family profiles: mid-size resources, for "any part of this family".
DEVICES.update({
    "7series": Device("7series", "7series", 134_600, 269_200, 740, 365),
    "ultrascale": Device("ultrascale", "ultrascale", 242_400, 484_800, 1_920, 600),
    "ultrascale_plus": Device("ultrascale_plus", "ultrascale_plus", 230_400, 460_800, 1_728, 312, 96),
    "versal": Device("versal", "versal", 899_840, 1_799_680, 1_968, 967, 463),
})

#: Profile used when none is given: the generator's historical assumption
#: (7-series DSP48E1).
DEFAULT_DEVICE = DEVICES["xc7a200t"]


def get_device(device: str | Device | dict | None) -> Device:
    """Resolve a part name, board alias, family name, ``Device`` or dict
    (``Device`` fields) into a :class:`Device`; ``None`` → :data:`DEFAULT_DEVICE`.
    Part suffixes (``"xc7a200tsbg484-1"``) are accepted."""
    if device is None:
        return DEFAULT_DEVICE
    if isinstance(device, Device):
        return device
    if isinstance(device, dict):
        return Device(**device)
    key = str(device).strip().lower().replace("-", "_")
    key = BOARDS.get(key, key)
    if key in DEVICES:
        return DEVICES[key]
    for name in sorted(DEVICES, key=len, reverse=True):      # longest prefix: xc7a200t before xc7a20
        if key.startswith(name):
            return DEVICES[name]
    raise ValueError(f"Unknown device '{device}'. Known parts: {sorted(n for n in DEVICES if n.startswith('x'))}; "
                     f"boards: {sorted(BOARDS)}; families: {sorted(FAMILIES)}.")


def list_devices() -> list[str]:
    """Names accepted by :func:`get_device` (parts, families, boards)."""
    return sorted(DEVICES) + sorted(BOARDS)
