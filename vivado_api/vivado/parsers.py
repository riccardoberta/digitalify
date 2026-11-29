"""
Parsers for Vivado text reports.

Each function accepts the raw text of a report file and returns a dict
with the fields defined in models.py.  All values are None if the
relevant line could not be found (e.g. report was incomplete due to an error).

The reports are Vivado's default plain-text format (not XML).
"""

from __future__ import annotations
import re


# ---------------------------------------------------------------------------
# Utilization report  (report_utilization)
# ---------------------------------------------------------------------------
# Vivado table format example:
#
#  +-------------------------+------+-------+------------+-----------+-------+
#  |        Site Type        | Used | Fixed | Prohibited | Available | Util% |
#  +-------------------------+------+-------+------------+-----------+-------+
#  | Slice LUTs              |  123 |     0 |          0 |     20800 |  0.59 |
#  | LUT as Logic            |  123 |     0 |          0 |     20800 |  0.59 |
#  | LUT as Memory           |    0 |     0 |          0 |      9600 |  0.00 |
#  | Slice Registers         |   64 |     0 |          0 |     41600 |  0.15 |
#  |   Register as Flip Flop |   64 |     0 |          0 |     41600 |  0.15 |
#  | F7 Muxes                |    0 |     0 |          0 |     16300 |  0.00 |
#  | F8 Muxes                |    0 |     0 |          0 |      8150 |  0.00 |
#  +-------------------------+------+-------+------------+-----------+-------+
#
#  +----------------+------+-------+------------+-----------+-------+
#  |    Site Type   | Used | Fixed | Prohibited | Available | Util% |
#  +----------------+------+-------+------------+-----------+-------+
#  | DSPs           |    0 |     0 |          0 |        90 |  0.00 |
#  +----------------+------+-------+------------+-----------+-------+


def _table_value(text: str, label: str, col: int = 1) -> str | None:
    r"""
    Find a row in a Vivado ASCII table by *label* and return column *col*
    (0-indexed from after the first ``|``).

    ``\S*`` after the label allows an optional suffix such as the ``*``
    that Vivado appends to "Slice LUTs*" in synthesis-only reports to
    indicate the count is an estimate (pre-implementation).
    """
    pattern = rf"\|\s*{re.escape(label)}\S*\s*\|([^|]+)\|" + r"([^|]+)\|" * col
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    return m.group(col).strip()


def _int_val(text: str, label: str, col: int = 1) -> int | None:
    v = _table_value(text, label, col)
    if v is None:
        return None
    try:
        return int(v.replace(",", "").strip())
    except ValueError:
        return None


def _float_val(text: str, label: str, col: int = 1) -> float | None:
    v = _table_value(text, label, col)
    if v is None:
        return None
    try:
        return float(v.replace(",", "").strip())
    except ValueError:
        return None


def _float_pct(text: str, label: str) -> float | None:
    """Extract the Util% column (last numeric column) for *label*."""
    # Util% is the 5th column after the label
    v = _table_value(text, label, col=5)
    if v is None:
        return None
    try:
        return float(v.strip())
    except ValueError:
        return None


def parse_utilization(report: str) -> dict:
    return {
        "luts":       _int_val(report,  "Slice LUTs"),
        "lut_ram":    _int_val(report,  "LUT as Memory"),
        "flip_flops": _int_val(report,  "Slice Registers"),
        "dsps":       _int_val(report,  "DSPs"),
        "brams":      _float_val(report, "Block RAM Tile"),   # RAMB18 counts as 0.5
        "ios":        _int_val(report,  "Bonded IOB"),
        "lut_pct":    _float_pct(report,"Slice LUTs"),
        "ff_pct":     _float_pct(report,"Slice Registers"),
        "dsp_pct":    _float_pct(report,"DSPs"),
        "bram_pct":   _float_pct(report,"Block RAM Tile"),
    }


# ---------------------------------------------------------------------------
# Timing summary report  (report_timing_summary)
# ---------------------------------------------------------------------------
# The "Design Timing Summary" table puts setup, hold and pulse-width columns
# on ONE header line (column names are separated by 2+ spaces):
#
#     WNS(ns)      TNS(ns)  TNS Failing Endpoints  ...      WHS(ns)      THS(ns)  ...
#     -------      -------  ---------------------  ...      -------      -------  ...
#      -1.234     -12.000                      8  ...        0.045        0.000  ...

def _timing_summary(text: str) -> dict[str, str]:
    """Map column name → value of the first table whose header has WNS(ns)."""
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if "WNS(ns)" not in line:
            continue
        names = re.split(r"\s{2,}", line.strip())
        for data in lines[i + 1:]:
            stripped = data.strip()
            if not stripped:
                continue
            if all(c in "-+ " for c in stripped):
                continue   # separator line (data with negative values also starts with '-')
            values = stripped.split()
            if len(values) != len(names):
                return {}
            return dict(zip(names, values))
        return {}
    return {}


def parse_timing(report: str) -> dict:
    cols = _timing_summary(report)

    def _f(name):
        try:
            return float(cols[name])
        except (KeyError, ValueError):
            return None

    wns = _f("WNS(ns)")
    tns = _f("TNS(ns)")
    whs = _f("WHS(ns)")
    ths = _f("THS(ns)")

    timing_met: bool | None = None
    if wns is not None and tns is not None:
        timing_met = (wns >= 0.0 and tns == 0.0)

    return {
        "wns_ns":     wns,
        "tns_ns":     tns,
        "whs_ns":     whs,
        "ths_ns":     ths,
        "timing_met": timing_met,
    }


# ---------------------------------------------------------------------------
# Power report  (report_power)
# ---------------------------------------------------------------------------
# Key table section:
#
#  +--------------------------+----------------------------------+
#  | Total On-Chip Power (W)  | 0.172                            |
#  | Dynamic (W)              | 0.026                            |
#  | Device Static (W)        | 0.146                            |
#  | Junction Temperature (C) | 30.6                             |
#  | Confidence Level         | Low                              |
#  +--------------------------+----------------------------------+

def _power_field(text: str, label: str) -> str | None:
    pattern = rf"\|\s*{re.escape(label)}\s*\|\s*([^\|]+)\s*\|"
    m = re.search(pattern, text, re.IGNORECASE)
    if not m:
        return None
    return m.group(1).strip()


def _power_float(text: str, label: str) -> float | None:
    v = _power_field(text, label)
    if v is None:
        return None
    # Sometimes the value has units like "0.172 W" — strip non-numeric suffix
    numeric = re.match(r"[\d.]+", v)
    if not numeric:
        return None
    try:
        return float(numeric.group())
    except ValueError:
        return None


def parse_power(report: str) -> dict:
    return {
        "total_power_w":   _power_float(report, "Total On-Chip Power (W)"),
        "dynamic_power_w": _power_float(report, "Dynamic (W)"),
        "static_power_w":  _power_float(report, "Device Static (W)"),
        "junction_temp_c": _power_float(report, "Junction Temperature (C)"),
        "confidence":      _power_field(report, "Confidence Level"),
    }


# ---------------------------------------------------------------------------
# Hierarchical utilization  (report_utilization -hierarchical)
# ---------------------------------------------------------------------------
#  +-----------------+-------------+------------+------------+---------+------+-----+--------+--------+--------------+
#  |     Instance    |    Module   | Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 | RAMB18 | DSP48 Blocks |
#  +-----------------+-------------+------------+------------+---------+------+-----+--------+--------+--------------+
#  | net_top         |       (top) |       4756 |       4700 |      56 |    0 | ... |
#  |   net_lin0_inst | net_lin0    |       1200 |  ...
#
# Column sets differ between families (URAM, "DSP Blocks"), so columns are
# found by their header.

_HIER_COLUMNS = {
    "total luts": "luts", "logic luts": "logic_luts", "lutrams": "lut_ram", "srls": "srls",
    "ffs": "flip_flops", "ramb36": "ramb36", "ramb18": "ramb18", "uram": "urams",
    "urams": "urams", "dsp48 blocks": "dsps", "dsp blocks": "dsps", "dsps": "dsps",
}


def parse_hierarchy(report: str) -> list[dict] | None:
    """Rows of a hierarchical utilization report: the top (depth 0) and the
    instances below it, with their depth from the indentation.  Rows for the
    top's own logic (``(top)`` in parentheses as instance name) are skipped."""
    rows, header = [], None
    for line in report.splitlines():
        if not line.startswith("|"):
            continue
        cells = line.split("|")[1:-1]
        if header is None:
            if cells and cells[0].strip().lower() == "instance":
                header = [c.strip().lower() for c in cells]
            continue
        name_cell = cells[0]
        name = name_cell.strip()
        if not name or name.startswith("("):
            continue
        depth = (len(name_cell) - len(name_cell.lstrip(" ")) - 1) // 2
        row: dict = {"instance": name, "depth": depth}
        for key, cell in zip(header[1:], cells[1:]):
            cell = cell.strip()
            if key == "module":
                row["module"] = cell.strip("()") if cell else None
                continue
            field = _HIER_COLUMNS.get(key)
            if field is None:
                continue
            try:
                row[field] = int(float(cell.replace(",", "")))
            except ValueError:
                row[field] = None
        if row.get("ramb36") is not None or row.get("ramb18") is not None:
            row["brams"] = (row.get("ramb36") or 0) + (row.get("ramb18") or 0) / 2
        rows.append(row)
    return rows or None
