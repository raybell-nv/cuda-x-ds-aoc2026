"""Day 4 Part 1 as a join followed by reductions over slots, periods and rows."""

import numpy as np

from day04 import UNKNOWN


def tables(symbols, offsets):
    """Normalize the parsed rows and build a small, color-independent lookup."""
    widths = np.diff(offsets)
    if not len(widths) or widths.min() < 1 or widths.max() > 16:
        raise ValueError("Expected barcode widths from 1 to 16")
    barcode = np.repeat(np.arange(len(widths), dtype=np.int32), widths)
    slots = [
        (width, pos, period, pos % period)
        for width in range(1, int(widths.max()) + 1)
        for pos in range(width)
        for period in range(1, width + 1)
    ]
    return {
        "symbols": {
            "barcode": barcode,
            "width": widths[barcode].astype(np.int32, copy=False),
            "pos": np.arange(len(symbols), dtype=np.int32) - offsets[barcode],
            "color": symbols.astype(np.int32),
        },
        "slots": dict(
            zip(
                ("width", "pos", "period", "slot"),
                np.array(slots, np.int32).T,
                strict=True,
            )
        ),
    }


def dataframe(read, *, known_only=False):
    """Run in pandas, cudf.pandas or cuDF; optionally omit unknown-color rows.

    Filtering helps large joins but adds overhead on small GPU inputs.
    """
    symbols = read("symbols")
    barcodes = 0
    if known_only:
        # Every period still appears for every barcode with a known color.
        # Barcodes with no known colors have period 1 and are restored below.
        barcodes = symbols["barcode"].nunique()
        symbols = symbols[symbols["color"] != UNKNOWN]
        symbols = symbols.assign(lo=symbols["color"], hi=symbols["color"])
    else:
        known = symbols["color"] != UNKNOWN
        # Unknowns cannot change either bound. An entirely unknown slot has
        # lo=255 and hi=0, so it never triggers a conflict.
        symbols = symbols.assign(
            lo=symbols["color"].where(known, 255),
            hi=symbols["color"].where(known, 0),
        )
    symbols = symbols.drop(columns=["color"])
    expanded = symbols.merge(read("slots"), on=["width", "pos"])
    bounds = expanded.groupby(
        ["barcode", "period", "slot"], sort=False, as_index=False
    ).agg({"lo": "min", "hi": "max"})
    bounds["invalid"] = (bounds["lo"] < bounds["hi"]).astype("int32")
    periods = bounds.groupby(["barcode", "period"], sort=False, as_index=False).agg(
        {"invalid": "max"}
    )
    valid = periods[periods["invalid"] == 0]
    best = valid.groupby("barcode", sort=False)["period"].min()
    total = int(best.astype("int64").sum())
    return total + int(barcodes) - len(best) if known_only else total


def polars(scan):
    """Return one lazy query so the caller can select and verify the engine."""
    import polars as pl

    color = pl.col("color")
    return (
        scan("symbols")
        .with_columns(
            lo=pl.when(color == UNKNOWN).then(255).otherwise(color),
            hi=pl.when(color == UNKNOWN).then(0).otherwise(color),
        )
        .join(scan("slots"), on=["width", "pos"])
        .group_by("barcode", "period", "slot")
        .agg(pl.col("lo").min(), pl.col("hi").max())
        .with_columns(invalid=(pl.col("lo") < pl.col("hi")).cast(pl.Int32))
        .group_by("barcode", "period")
        .agg(pl.col("invalid").max())
        .filter(pl.col("invalid") == 0)
        .group_by("barcode")
        .agg(pl.col("period").min())
        .select(pl.col("period").cast(pl.Int64).sum())
    )


def sql(files):
    """Use the caller's table expressions for DuckDB and Sirius."""
    return f"""
        WITH bounds AS (
            SELECT barcode, period, slot,
                   min(CASE WHEN color = {UNKNOWN} THEN 255 ELSE color END) AS lo,
                   max(CASE WHEN color = {UNKNOWN} THEN 0 ELSE color END) AS hi
            FROM {files["symbols"]} AS s JOIN {files["slots"]} AS t USING (width, pos)
            GROUP BY barcode, period, slot
        ), valid AS (
            SELECT barcode, period FROM bounds
            GROUP BY barcode, period
            HAVING max(CASE WHEN lo < hi THEN 1 ELSE 0 END) = 0
        ), best AS (
            SELECT barcode, min(period) AS shortest FROM valid GROUP BY barcode
        )
        SELECT sum(shortest) FROM best
    """
