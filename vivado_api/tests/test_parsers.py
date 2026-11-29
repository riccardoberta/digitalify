"""Vivado report parsers."""

from vivado.parsers import parse_timing

# Layout of report_timing_summary (Vivado 2025.1): setup, hold and pulse-width
# columns share one header line.
TIMING_SUMMARY = """\
------------------------------------------------------------------------------------------------
| Design Timing Summary
| ---------------------
------------------------------------------------------------------------------------------------

    WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)  THS Failing Endpoints  THS Total Endpoints     WPWS(ns)     TPWS(ns)  TPWS Failing Endpoints  TPWS Total Endpoints
    -------      -------  ---------------------  -------------------      -------      -------  ---------------------  -------------------     --------     --------  ----------------------  --------------------
    -14.525     -792.920                     80                  165       -0.276       -9.738                     76                  165        1.500        0.000                       0                    82


Clock             WNS(ns)      TNS(ns)  TNS Failing Endpoints  TNS Total Endpoints      WHS(ns)      THS(ns)
-----             -------      -------  ---------------------  -------------------      -------      -------
clk                 9.000        0.000                      0                  165        0.100        0.000
"""


def test_setup_and_hold_come_from_their_own_columns():
    t = parse_timing(TIMING_SUMMARY)
    assert t == {
        "wns_ns": -14.525, "tns_ns": -792.92,
        "whs_ns": -0.276, "ths_ns": -9.738,
        "timing_met": False,
    }


def test_met_timing():
    report = TIMING_SUMMARY.replace("    -14.525     -792.920", "      1.250        0.000")
    t = parse_timing(report)
    assert t["wns_ns"] == 1.25 and t["timing_met"] is True


def test_missing_table_gives_none():
    t = parse_timing("No timing information: design has no clocks\n")
    assert t == {"wns_ns": None, "tns_ns": None, "whs_ns": None, "ths_ns": None,
                 "timing_met": None}


def test_fractional_bram_tiles():
    from vivado.parsers import parse_utilization
    report = """| Block RAM Tile    |  5.5 |     0 |          0 |       365 |  1.51 |
|   RAMB36/FIFO*    |    4 |     0 |          0 |       365 |  1.10 |
"""
    u = parse_utilization(report)
    assert u["brams"] == 5.5 and u["bram_pct"] == 1.51


def test_parse_hierarchy():
    from vivado.parsers import parse_hierarchy
    report = """1. Utilization by Hierarchy
---------------------------

+--------------------+--------------+------------+------------+---------+------+-------+--------+--------+--------------+
|      Instance      |    Module    | Total LUTs | Logic LUTs | LUTRAMs | SRLs |  FFs  | RAMB36 | RAMB18 | DSP48 Blocks |
+--------------------+--------------+------------+------------+---------+------+-------+--------+--------+--------------+
| net_top            |        (top) |       4756 |       4700 |      56 |    0 | 12713 |      1 |      1 |            4 |
|   (net_top)        |        (top) |          0 |          0 |       0 |    0 |     0 |      0 |      0 |            0 |
|   net_linear_0_inst | net_linear_0 |       1200 |       1190 |      10 |    0 |  3000 |      0 |      1 |            2 |
+--------------------+--------------+------------+------------+---------+------+-------+--------+--------+--------------+
"""
    rows = parse_hierarchy(report)
    assert [r["instance"] for r in rows] == ["net_top", "net_linear_0_inst"]
    assert rows[0]["depth"] == 0 and rows[1]["depth"] == 1
    assert rows[0]["brams"] == 1.5 and rows[1]["dsps"] == 2 and rows[1]["module"] == "net_linear_0"
    assert rows[1]["flip_flops"] == 3000 and rows[0]["module"] == "top"
