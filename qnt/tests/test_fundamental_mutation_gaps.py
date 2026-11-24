from __future__ import annotations

import datetime as dt
import warnings
from collections.abc import Collection, Iterator
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr

from qnt.data import secgov_fundamental as sf
from qnt.data import secgov_indicators as si
from qnt.data.secgov import SecFact
from qnt.data.secgov_indicators import (
    AssetInfo,
    IndicatorBuilder,
    IndicatorUtils,
    InstantIndicatorBuilder,
    PeriodIndicatorBuilder,
    Point,
    QuarterPoint,
    SeriesDict,
    _build_cik_indicators,
    _QuarterHistory,
    previous_3_quarters,
)
from qnt.tests.test_fundamental_synthetic_loop import (
    FACT_A,
    TIMES,
    Scenario,
    asset,
    identity_builder,
    install,
    make_market,
    values,
)

NAN = float("nan")
T0 = dt.datetime(2021, 3, 31)
VAL = 102.0
DAY = dt.timedelta(days=1)
MICRO = dt.timedelta(microseconds=1)


def entry(
    delta: float,
    length: float,
    value: float,
    shift: dt.timedelta = dt.timedelta(0),
    length_shift: dt.timedelta = dt.timedelta(0),
    origin: dt.datetime = T0,
) -> tuple[list[str], float]:
    start = origin + dt.timedelta(days=delta) + shift
    end = start + dt.timedelta(days=length) + length_shift
    return ([start.isoformat(), end.isoformat()], value)


def quarter(delta: float, value: float) -> tuple[list[str], float]:
    return entry(delta, 90, value)


def half(delta: float, value: float) -> tuple[list[str], float]:
    return entry(delta, 180, value)


def nine_months(delta: float, value: float) -> tuple[list[str], float]:
    return entry(delta, 270, value)


def prev(
    entries: list[tuple[list[str], float]], val: float = VAL, start: dt.datetime = T0
) -> float:
    return previous_3_quarters(list(entries), start, val)


# VAL=102, value=8. 26.0=(102-8-8-8)/3 (q1,q2,q3); 43.0=(102-8-8)/2 (q2,q3); 94.0=102-8 (q3);
# 25.5=102/4 (fallback)
QUARTER_PLACEMENT = [
    (0, 26.0),
    (5, 26.0),
    (-5, 26.0),
    (9, 26.0),
    (-9, 26.0),
    (10, 43.0),
    (-10, 43.0),
    (50, 43.0),
    (-30, 43.0),
    (90, 43.0),
    (109, 43.0),
    (-69, 43.0),
    (110, 94.0),
    (-70, 94.0),
    (-90, 94.0),
    (-149, 94.0),
    (150, 94.0),
    (209, 94.0),
    (-150, 25.5),
    (-151, 25.5),
    (210, 25.5),
    (211, 25.5),
    (300, 25.5),
    (-300, 25.5),
]
# 47.0=(102-8-0)/2 (q12, q3 empty); 94.0=102-8 (q23); 25.5=102/4 (fallback)
HALF_PLACEMENT = [
    (0, 47.0),
    (5, 47.0),
    (-5, 47.0),
    (9, 47.0),
    (-9, 47.0),
    (10, 94.0),
    (-10, 94.0),
    (50, 94.0),
    (-30, 94.0),
    (90, 94.0),
    (109, 94.0),
    (-69, 94.0),
    (110, 25.5),
    (-70, 25.5),
    (-90, 25.5),
    (150, 25.5),
    (300, 25.5),
]
# 8.0=q123 returned as is; 25.5=102/4 (fallback)
NINE_MONTHS_PLACEMENT = [
    (0, 8.0),
    (5, 8.0),
    (-5, 8.0),
    (9, 8.0),
    (-9, 8.0),
    (10, 25.5),
    (-10, 25.5),
    (20, 25.5),
    (-20, 25.5),
    (50, 25.5),
    (100, 25.5),
]


@pytest.mark.parametrize(("delta", "expected"), QUARTER_PLACEMENT)
def test_quarter_entry_windows(delta: int, expected: float) -> None:
    assert prev([quarter(delta, 8.0)]) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(("delta", "expected"), HALF_PLACEMENT)
def test_half_year_entry_windows(delta: int, expected: float) -> None:
    assert prev([half(delta, 8.0)]) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(("delta", "expected"), NINE_MONTHS_PLACEMENT)
def test_nine_month_entry_windows(delta: int, expected: float) -> None:
    assert prev([nine_months(delta, 8.0)]) == pytest.approx(expected, abs=1e-9)


# value 8, VAL=102: 25.5=102/4 (fallback), 26.0=quarter, 47.0=half, 8.0=nine months
LENGTHS = [
    (30, 25.5),
    (80, 25.5),
    (81, 26.0),
    (100, 26.0),
    (119, 26.0),
    (120, 25.5),
    (130, 25.5),
    (150, 25.5),
    (151, 47.0),
    (199, 47.0),
    (200, 25.5),
    (220, 25.5),
    (250, 25.5),
    (251, 8.0),
    (289, 8.0),
    (290, 25.5),
    (291, 25.5),
    (400, 25.5),
]


@pytest.mark.parametrize(("length", "expected"), LENGTHS)
def test_entry_length_bounds(length: int, expected: float) -> None:
    assert prev([entry(0, length, 8.0)]) == pytest.approx(expected, abs=1e-9)


@pytest.mark.parametrize(
    ("length", "expected"), [(50, 25.5), (151, 94.0), (199, 94.0), (130, 25.5), (289, 25.5)]
)
def test_entry_length_bounds_inside_second_window(length: int, expected: float) -> None:
    assert prev([entry(50, length, 8.0)]) == pytest.approx(expected, abs=1e-9)


def test_length_is_truncated_to_whole_days() -> None:
    one_micro_short = prev([entry(0, 81, 8.0, length_shift=-MICRO)])
    assert one_micro_short == pytest.approx(25.5)
    assert prev([entry(0, 120, 8.0, length_shift=-MICRO)]) == pytest.approx(26.0)
    assert prev([entry(0, 80, 8.0, length_shift=MICRO)]) == pytest.approx(25.5)
    assert prev([entry(0, 80, 8.0, length_shift=DAY - MICRO)]) == pytest.approx(25.5)


MICRO_EDGES = [
    (-10, MICRO * 5, 26.0),
    (-10, -MICRO * 5, 43.0),
    (10, -MICRO * 5, 26.0),
    (10, MICRO * 5, 43.0),
    (-70, MICRO * 5, 43.0),
    (-70, -MICRO * 5, 94.0),
    (110, -MICRO * 5, 43.0),
    (110, MICRO * 5, 94.0),
    (-150, MICRO * 5, 94.0),
    (-150, -MICRO * 5, 25.5),
    (210, -MICRO * 5, 94.0),
    (210, MICRO * 5, 25.5),
]


@pytest.mark.parametrize(("delta", "shift", "expected"), MICRO_EDGES)
def test_window_edges_are_exact_to_the_microsecond(
    delta: int, shift: dt.timedelta, expected: float
) -> None:
    assert prev([entry(delta, 90, 8.0, shift=shift)]) == pytest.approx(expected, abs=1e-9)


TIME_OF_DAY_EDGES = [
    (dt.datetime(2021, 3, 31, 0, 59, 59), dt.datetime(2021, 3, 21, 1, 0, 0), 26.0),
    (dt.datetime(2021, 3, 31, 1, 0, 0), dt.datetime(2021, 3, 21, 0, 59, 59), 43.0),
    (dt.datetime(2021, 3, 31, 0, 0, 0), dt.datetime(2021, 4, 10, 0, 0, 0), 43.0),
    (dt.datetime(2021, 3, 31, 0, 0, 59), dt.datetime(2021, 3, 21, 0, 5, 0), 26.0),
    (dt.datetime(2021, 3, 31, 0, 0, 59), dt.datetime(2021, 3, 21, 0, 0, 0), 43.0),
]


@pytest.mark.parametrize(("start", "entry_start", "expected"), TIME_OF_DAY_EDGES)
def test_time_of_day_counts_in_offset(
    start: dt.datetime, entry_start: dt.datetime, expected: float
) -> None:
    entries = [([entry_start.isoformat(), (entry_start + 90 * DAY).isoformat()], 8.0)]
    assert prev(entries, start=start) == pytest.approx(expected, abs=1e-9)


def test_branch_q1_uses_all_three_quarters() -> None:
    entries = [quarter(150, 13.0), quarter(50, 11.0), quarter(0, 7.0)]
    assert prev(entries, val=100.0) == pytest.approx(23.0)


def test_branch_q12_with_and_without_third_quarter() -> None:
    assert prev([quarter(-100, 13.0), half(0, 17.0)], val=100.0) == pytest.approx(35.0)
    assert prev([half(0, 17.0)], val=100.0) == pytest.approx(41.5)


def test_branch_q2_with_and_without_third_quarter() -> None:
    assert prev([quarter(-100, 13.0), quarter(50, 11.0)], val=100.0) == pytest.approx(38.0)
    assert prev([quarter(50, 11.0)], val=100.0) == pytest.approx(39.0)


def test_branch_q23_ignores_third_quarter() -> None:
    assert prev([quarter(-100, 13.0), half(50, 17.0)], val=100.0) == pytest.approx(83.0)
    assert prev([half(50, 17.0)], val=100.0) == pytest.approx(83.0)


def test_branch_q3_first_entry_wins() -> None:
    assert prev([quarter(-100, 13.0)], val=100.0) == pytest.approx(87.0)
    assert prev([quarter(-100, 13.0), quarter(-120, 5.0)], val=100.0) == pytest.approx(87.0)
    assert prev([quarter(-120, 5.0), quarter(-100, 13.0)], val=100.0) == pytest.approx(95.0)


def test_branch_fallback_is_quarter_of_value() -> None:
    assert prev([], val=102.0) == 25.5
    assert prev([quarter(400, 5.0)], val=102.0) == 25.5


def test_branch_priority() -> None:
    nine = nine_months(0, 55.0)
    assert prev([quarter(0, 7.0), half(0, 17.0), nine], val=100.0) == 55.0
    assert prev([quarter(0, 7.0), half(0, 17.0)], val=100.0) == pytest.approx(79.0 / 3)
    assert prev([half(0, 17.0), quarter(50, 11.0)], val=100.0) == pytest.approx(36.0)
    assert prev([quarter(50, 11.0), half(50, 17.0)], val=100.0) == pytest.approx(39.0)
    assert prev([quarter(-100, 13.0), half(50, 17.0)], val=100.0) == pytest.approx(83.0)


def test_zero_valued_quarters_are_falsy() -> None:
    assert prev([nine_months(0, 0.0), quarter(0, 7.0)], val=100.0) == pytest.approx(79.0 / 3)
    assert prev([quarter(0, 0.0)], val=100.0) == 25.0


def test_first_entry_in_a_window_wins() -> None:
    assert prev([quarter(0, 7.0), quarter(1, 9.0)], val=100.0) == pytest.approx(79.0 / 3)
    assert prev([quarter(1, 9.0), quarter(0, 7.0)], val=100.0) == pytest.approx(73.0 / 3)
    assert prev([half(0, 17.0), half(1, 19.0)], val=100.0) == pytest.approx(41.5)
    assert prev([nine_months(0, 55.0), nine_months(1, 66.0)], val=100.0) == 55.0


def test_history_picks_up_entries_appended_later() -> None:
    entries: list[tuple[str | list[str], float]] = []
    history = _QuarterHistory(entries)
    assert history.previous_3_quarters(T0, 100.0) == 25.0
    entries.append(quarter(0, 7.0))
    assert history.previous_3_quarters(T0, 100.0) == pytest.approx(79.0 / 3)
    entries.append(half(0, 20.0))
    assert history.previous_3_quarters(T0, 100.0) == pytest.approx(79.0 / 3)
    assert history.previous_3_quarters(T0 + 200 * DAY, 100.0) == 25.0
    assert history.previous_3_quarters(T0 - 120 * DAY, 100.0) == pytest.approx(93.0)


def test_history_equals_module_function() -> None:
    entries: list[tuple[str | list[str], float]] = [
        quarter(150, 13.0),
        quarter(50, 11.0),
        quarter(0, 7.0),
        half(-20, 3.0),
    ]
    history = _QuarterHistory(list(entries))
    assert history.previous_3_quarters(T0, 100.0) == previous_3_quarters(entries, T0, 100.0)


def mk_fact(
    name: str,
    period: tuple[str, str],
    length: float,
    value: float | None,
    report_type: str,
    report_date: str,
    report_id: str,
) -> SecFact:
    return {
        "cik": "c1",
        "report_id": report_id,
        "report_type": report_type,
        "report_date": report_date,
        "fact_name": name,
        "period": [period[0], period[1]],
        "period_length": length,
        "value": value,
        "segment": None,
    }


def year_facts(name: str, scale: float) -> list[SecFact]:
    result: list[SecFact] = []
    for year in (2018, 2019, 2020):
        k = (year - 2017) * scale
        result += [
            mk_fact(
                name, (f"{year}-01-01", f"{year}-03-31"), 89, 10 * k, "10-Q", f"{year}-05-10", "q1"
            ),
            mk_fact(
                name, (f"{year}-04-01", f"{year}-06-30"), 90, 20 * k, "10-Q", f"{year}-08-10", "q2"
            ),
            mk_fact(
                name, (f"{year}-07-01", f"{year}-09-30"), 91, 30 * k, "10-Q", f"{year}-11-10", "q3"
            ),
            mk_fact(
                name,
                (f"{year}-01-01", f"{year}-12-31"),
                364,
                100 * k,
                "10-K",
                f"{year + 1}-02-20",
                "k",
            ),
        ]
    return result


FACT_X = "us-gaap:RevenueX"
FACT_Y = "us-gaap:RevenueY"


def custom_ltm_plus_one(quarters: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
    base = IndicatorUtils.build_ltm_with_remove_gaps(quarters, annual)
    return [(None if v is None else v + 1.0, d) for v, d in base]


def custom_ltm_times_two(quarters: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
    base = IndicatorUtils.build_ltm_with_remove_gaps(quarters, annual)
    return [(None if v is None else v * 2.0, d) for v, d in base]


class MarkedBuilder(PeriodIndicatorBuilder):
    def build_series_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        return {"marker": float(len(fact_data))}


def reference(builder: IndicatorBuilder, facts: list[SecFact]) -> SeriesDict:
    return builder.build_series_dict([f for f in facts if f["fact_name"] in builder.facts])


def build_all(
    builders: list[IndicatorBuilder], facts: list[SecFact]
) -> tuple[dict[str, SeriesDict], dict[str, SeriesDict]]:
    expected = {b.alias: reference(b, [f.copy() for f in facts]) for b in builders}
    actual = _build_cik_indicators(builders, [f.copy() for f in facts])
    return expected, actual


def test_shared_fast_path_matches_reference_for_every_period() -> None:
    facts = year_facts(FACT_X, 1.0) + year_facts(FACT_Y, 3.0)
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("x_ltm", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("x_qf", [FACT_X], True, "qf"),
        PeriodIndicatorBuilder("x_af", [FACT_X], True, "af"),
        PeriodIndicatorBuilder("x_ltm2", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("y_ltm", [FACT_Y], True, "ltm"),
        PeriodIndicatorBuilder("xy_ltm", [FACT_X, FACT_Y], True, "ltm"),
        PeriodIndicatorBuilder("yx_ltm", [FACT_Y, FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("xx_qf", [FACT_X, FACT_X], True, "qf"),
        PeriodIndicatorBuilder("x_ltm_period", [FACT_X], False, "ltm"),
        PeriodIndicatorBuilder("x_qf_period", [FACT_X], False, "qf"),
        PeriodIndicatorBuilder("x_af_period", [FACT_X], False, "af"),
        InstantIndicatorBuilder("x_instant", [FACT_X], True),
    ]
    expected, actual = build_all(builders, facts)
    assert actual == expected
    assert actual["x_ltm"]
    assert actual["x_qf"] != actual["x_ltm"]
    assert actual["x_ltm"] != actual["y_ltm"]
    assert actual["x_ltm"] != actual["x_ltm_period"] or actual["x_qf"] != actual["x_qf_period"]


def test_shared_series_results_are_independent_copies() -> None:
    facts = year_facts(FACT_X, 1.0)
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("a", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("b", [FACT_X], True, "ltm"),
    ]
    actual = _build_cik_indicators(builders, facts)
    assert actual["a"] == actual["b"]
    assert actual["a"] is not actual["b"]
    actual["a"]["junk"] = 1.0
    assert "junk" not in actual["b"]


def test_custom_ltm_builders_use_their_own_strategy() -> None:
    facts = year_facts(FACT_X, 1.0)
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("plain", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("plus", [FACT_X], True, "ltm", custom_ltm_plus_one),
        PeriodIndicatorBuilder("twice", [FACT_X], True, "ltm", custom_ltm_times_two),
        PeriodIndicatorBuilder("plus_again", [FACT_X], True, "ltm", custom_ltm_plus_one),
        PeriodIndicatorBuilder("plain_after", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("plus_qf", [FACT_X], True, "qf", custom_ltm_plus_one),
    ]
    expected, actual = build_all(builders, facts)
    assert actual == expected
    assert actual["plus"] != actual["plain"]
    assert actual["twice"] != actual["plus"]
    assert actual["twice"] != actual["plain"]


def test_custom_ltm_first_does_not_leak_into_plain_builders() -> None:
    facts = year_facts(FACT_X, 1.0)
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("twice", [FACT_X], True, "ltm", custom_ltm_times_two),
        PeriodIndicatorBuilder("plain", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("plus", [FACT_X], True, "ltm", custom_ltm_plus_one),
    ]
    expected, actual = build_all(builders, facts)
    assert actual == expected
    assert actual["plain"] != actual["twice"]
    assert actual["plain"] != actual["plus"]


def test_period_builder_subclass_is_not_shared() -> None:
    facts = year_facts(FACT_X, 1.0)
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("plain", [FACT_X], True, "ltm"),
        MarkedBuilder("marked", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("plain_after", [FACT_X], True, "qf"),
    ]
    expected, actual = build_all(builders, facts)
    assert actual == expected
    assert actual["marked"] == {"marker": float(len(facts))}


def test_subclass_first_does_not_poison_plain_builders() -> None:
    facts = year_facts(FACT_X, 1.0)
    builders: list[IndicatorBuilder] = [
        MarkedBuilder("marked", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("plain", [FACT_X], True, "ltm"),
    ]
    expected, actual = build_all(builders, facts)
    assert actual == expected
    assert "marker" not in actual["plain"]


def test_missing_facts_give_empty_series() -> None:
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("none_ltm", [FACT_Y], True, "ltm"),
        InstantIndicatorBuilder("none_instant", [FACT_Y], True),
    ]
    expected, actual = build_all(builders, year_facts(FACT_X, 1.0))
    assert actual == expected == {"none_ltm": {}, "none_instant": {}}


def recovered_quarter(last_q_end: str) -> float | None:
    facts = [
        mk_fact(FACT_X, ("2020-01-01", "2020-03-31"), 90, 10.0, "10-Q", "2020-05-01", "r1"),
        mk_fact(FACT_X, ("2020-01-01", "2020-12-31"), 365, 400.0, "10-K", "2021-02-15", "r2"),
        mk_fact(FACT_X, ("2020-10-01", last_q_end), 90, 100.0, "10-K", "2021-02-15", "r2"),
    ]
    result = PeriodIndicatorBuilder("x", [FACT_X], True, "qf").build_series_dict(facts)
    assert result["2020-05-01"] == 10.0
    return result["2021-02-15"]


COMPUTED_RECOVERY = 400.0 - (400.0 - 30.0) / 3


@pytest.mark.parametrize(
    ("last_q_end", "expected"),
    [
        ("2020-12-31", 100.0),
        ("2020-12-26", 100.0),
        ("2020-12-27", 100.0),
        ("2021-01-05", 100.0),
        ("2021-01-04", 100.0),
        ("2020-12-25", COMPUTED_RECOVERY),
        ("2020-12-24", COMPUTED_RECOVERY),
        ("2021-01-06", COMPUTED_RECOVERY),
        ("2021-01-07", COMPUTED_RECOVERY),
        ("2021-01-20", COMPUTED_RECOVERY),
        ("2020-11-30", COMPUTED_RECOVERY),
    ],
)
def test_recovered_quarter_tolerance_is_five_days(last_q_end: str, expected: float) -> None:
    assert recovered_quarter(last_q_end) == pytest.approx(expected)


def run_direct(
    monkeypatch: pytest.MonkeyPatch,
    times: list[str],
    assets: list[str],
    points: list[tuple[str, float]],
    name: str | None = None,
) -> tuple[xr.DataArray, Scenario]:
    sc = Scenario(
        points={("c1", FACT_A): points}, cik_order=["c1"], assets=[asset(assets[0], "c1")]
    )
    strategy = install(monkeypatch, sc, [FACT_A])
    result = sf.get_computed_facts(
        make_market(times, assets, name),
        ["ind"],
        "ltm",
        identity_builder([FACT_A]),
        build_instant_strategy=strategy,
    )
    return result, sc


def test_unsorted_time_axis_after_first_label_raises_key_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = ["2020-01-02", "2020-01-06", "2020-01-03"]
    with pytest.raises(KeyError, match="2020-01-04"):
        run_direct(monkeypatch, times, ["AAA", "BBB"], [("2020-01-04", 1.0)])


def test_unsorted_time_axis_with_duplicates_does_not_warn_about_duplicates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    times = ["2020-01-02", "2020-01-06", "2020-01-06", "2020-01-03"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(KeyError):
            run_direct(monkeypatch, times, ["AAA", "BBB"], [("2020-01-04", 1.0)])
    assert not [w for w in caught if "duplicate" in str(w.message)]


def test_unsorted_time_axis_without_points_is_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    times = ["2020-01-02", "2020-01-06", "2020-01-03"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result, _ = run_direct(monkeypatch, times, ["AAA", "BBB"], [])
    assert not caught
    assert np.isnan(result.values).all()


def test_duplicate_warnings_point_to_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    times = ["2020-01-02", "2020-01-03", "2020-01-03", "2020-01-06"]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sc = Scenario(points={("c1", FACT_A): [("2020-01-03", 7.0)]}, cik_order=["c1"], assets=[])
        strategy = install(monkeypatch, sc, [FACT_A])
        sf.get_computed_facts(
            make_market(times, ["AAA", "BBB", "AAA"]),
            ["ind"],
            "ltm",
            identity_builder([FACT_A]),
            build_instant_strategy=strategy,
        )
    duplicate = [w for w in caught if "duplicate" in str(w.message)]
    assert [str(w.message).split("'")[1] for w in duplicate] == ["time", "asset"]
    assert all(issubclass(w.category, UserWarning) for w in duplicate)
    for w in duplicate:
        assert Path(w.filename).samefile(__file__)


@pytest.mark.parametrize(
    ("labels", "asset_id", "expected"),
    [
        ([7, "7"], "7", [NAN, 7.0]),
        (["7", 7], "7", [7.0, NAN]),
        ([7, "7"], 7, [7.0, NAN]),
        ([None, "None"], "None", [NAN, 7.0]),
        (np.array([7, 8]), 7, [7.0, NAN]),
    ],
)
def test_asset_labels_are_matched_by_value_not_by_text(
    monkeypatch: pytest.MonkeyPatch,
    labels: list[object] | npt.NDArray[np.int64],
    asset_id: str | int,
    expected: list[float],
) -> None:
    info = cast(AssetInfo, {"id": asset_id, "symbol": "x", "cik": "c1"})
    sc = Scenario(points={("c1", FACT_A): [("2020-01-03", 7.0)]}, cik_order=["c1"], assets=[info])
    strategy = install(monkeypatch, sc, [FACT_A])
    market = make_market(TIMES, ["AAA", "BBB"]).assign_coords(
        asset=labels if isinstance(labels, np.ndarray) else np.array(labels, dtype=object)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = sf.get_computed_facts(
            market, ["ind"], "ltm", identity_builder([FACT_A]), build_instant_strategy=strategy
        )
    assert not [w for w in caught if "duplicate" in str(w.message)]
    written = result.sel(field=FACT_A).transpose("time", "asset").values
    np.testing.assert_array_equal(written[1], np.array(expected))
    assert np.isnan(np.delete(written, 1, axis=0)).all()


def test_new_field_coordinate_goes_first_in_coords(monkeypatch: pytest.MonkeyPatch) -> None:
    market = make_market(TIMES, ["AAA", "BBB"]).assign_coords(sector=("asset", ["x", "y"]))
    stacked = sf.initialize_fundamental_data(market, ["a", "b"])
    assert list(stacked.coords) == ["field", "time", "asset", "sector"]
    result, _ = run_direct(monkeypatch, TIMES, ["AAA", "BBB"], [("2020-01-03", 7.0)])
    assert list(result.coords) == ["field", "time", "asset"]


def test_many_unique_assets_do_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    assets = [f"A{i}" for i in range(300)]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result, _ = run_direct(monkeypatch, TIMES, assets, [("2020-01-03", 7.0)])
    assert not [w for w in caught if "duplicate" in str(w.message)]
    np.testing.assert_array_equal(np.array(values(result, "A0")), np.array([NAN, 7.0, NAN, NAN]))


@pytest.mark.parametrize(
    ("name", "stocks_type"),
    [
        ("nasdaq100_close", "NASDAQ100"),
        ("my_s&p500_data", "SPX500"),
        ("something", ""),
        (None, ""),
    ],
)
def test_stocks_type_is_taken_from_the_data_name(
    monkeypatch: pytest.MonkeyPatch, name: str | None, stocks_type: str
) -> None:
    _, sc = run_direct(monkeypatch, TIMES, ["AAA", "BBB"], [("2020-01-03", 7.0)], name=name)
    assert [call[2] for call in sc.load_list_calls] == [stocks_type]


def test_non_string_data_name_gives_default_stocks_type(monkeypatch: pytest.MonkeyPatch) -> None:
    sc = Scenario(points={}, cik_order=[], assets=[])
    install(monkeypatch, sc, [FACT_A])
    market = make_market(TIMES, ["AAA", "BBB"])
    market.name = 100
    sf.get_computed_facts(market, ["ind"], "ltm", identity_builder([FACT_A]))
    assert [call[2] for call in sc.load_list_calls] == [""]


FILL_FIELDS = ["f0", "f1", "f2"]


def filled_expected(canon: npt.NDArray[np.float64], fields: list[str]) -> npt.NDArray[np.float64]:
    expected = canon.copy()
    for field in fields:
        j = FILL_FIELDS.index(field)
        for a in range(canon.shape[1]):
            for t in range(1, canon.shape[0]):
                if np.isnan(expected[t, a, j]):
                    expected[t, a, j] = expected[t - 1, a, j]
    return expected


@pytest.mark.parametrize(
    "dims",
    [
        ("field", "time", "asset"),
        ("time", "field", "asset"),
        ("time", "asset", "field"),
        ("asset", "field", "time"),
        ("asset", "time", "field"),
        ("field", "asset", "time"),
    ],
)
def test_ffill_fields_in_place_handles_any_axis_order(dims: tuple[str, str, str]) -> None:
    canon = np.arange(5 * 2 * 3, dtype=np.float64).reshape(5, 2, 3) + 1
    canon[1:3, :, :] = np.nan
    canon[4, 0, :] = np.nan
    coords = {
        "time": pd.date_range("2020-01-01", periods=5),
        "asset": ["AAA", "BBB"],
        "field": FILL_FIELDS,
    }
    canon_dims = ("time", "asset", "field")
    order = [canon_dims.index(d) for d in dims]
    arr = xr.DataArray(canon.transpose(order).copy(), dims=dims, coords=coords)
    sf._ffill_fields_in_place(arr, "time", ["f2", "f0"])
    result = arr.transpose(*canon_dims).values
    np.testing.assert_array_equal(result, filled_expected(canon, ["f0", "f2"]))
    np.testing.assert_array_equal(result[:, :, 1], canon[:, :, 1])


def test_ffill_fields_in_place_matches_field_dim_by_value() -> None:
    field_dim = "".join(["fie", "ld"])
    values = np.array([[[1.0, 2.0]], [[np.nan, np.nan]], [[3.0, np.nan]]])
    arr = xr.DataArray(
        values,
        dims=("time", field_dim, "asset"),
        coords={
            "time": pd.date_range("2021-01-01", periods=3),
            field_dim: ["f0"],
            "asset": ["a", "b"],
        },
    )
    assert arr.dims[1] is field_dim
    sf._ffill_fields_in_place(arr, "time", ["f0"])
    np.testing.assert_array_equal(arr.values[:, 0, :], [[1.0, 2.0], [1.0, 2.0], [3.0, 2.0]])


def test_ffill_fields_in_place_fills_every_copy_of_a_repeated_field() -> None:
    values = np.array([[[1.0], [2.0]], [[np.nan], [np.nan]]])
    arr = xr.DataArray(
        values,
        dims=("time", "field", "asset"),
        coords={
            "time": pd.date_range("2021-01-01", periods=2),
            "field": ["f0", "f0"],
            "asset": ["a"],
        },
    )
    sf._ffill_fields_in_place(arr, "time", ["f0"])
    np.testing.assert_array_equal(arr.values[:, :, 0], [[1.0, 2.0], [1.0, 2.0]])


def test_q1_branch_treats_zero_valued_second_and_third_quarters_as_zero() -> None:
    entries = [quarter(50, 0.0), quarter(0, 7.0)]
    assert prev(entries, val=100.0) == pytest.approx(31.0)


# Behaviour of the old code kept by the port (second review).

REVENUES = "us-gaap:Revenues"


def sec_report(
    name: str, period: str | list[str], length: float | None, report_date: str
) -> SecFact:
    return {
        "cik": "c1",
        "report_id": "r1",
        "report_type": "10-Q" if isinstance(period, list) else "10-K",
        "report_date": report_date,
        "fact_name": name,
        "period": period,
        "period_length": length,
        "value": 5.0,
        "segment": None,
    }


def serve_facts(monkeypatch: pytest.MonkeyPatch, facts: list[SecFact]) -> None:
    def fake_list(
        min_date: object = None, max_date: object = None, tail: object = None, stocks_type: str = ""
    ) -> list[AssetInfo]:
        return [asset("AAA", "c1")]

    def fake_facts(
        ciks: object, fact_names: object, **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        yield ("c1", [fact.copy() for fact in facts])

    monkeypatch.setattr(sf, "load_list", fake_list)
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    monkeypatch.setattr(si, "load_facts", fake_facts)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_load_indicators_keeps_the_time_unit_of_time_coord(
    monkeypatch: pytest.MonkeyPatch, unit: str
) -> None:
    serve_facts(monkeypatch, [sec_report(FACT_A, "2019-12-31", None, "2020-01-06")])
    times = pd.DatetimeIndex(TIMES).values.astype(f"datetime64[{unit}]")
    time_coord = xr.DataArray(times, dims="time", coords={"time": times})
    result = si.load_indicators([asset("AAA", "c1")], time_coord, ["assets"])
    assert result is not None
    assert result.coords["time"].dtype == np.dtype(f"datetime64[{unit}]")
    np.testing.assert_array_equal(result.coords["time"].values, times)
    np.testing.assert_array_equal(
        result.sel(asset="AAA", field="assets").values, [NAN, NAN, 5.0, 5.0]
    )


@pytest.mark.parametrize("names", [np.array(["a", "b"]), pd.Index(["a", "b"]), ("a", "b")])
def test_initialize_fundamental_data_takes_names_as_array_or_index(names: Collection[str]) -> None:
    result = sf.initialize_fundamental_data(make_market(TIMES, ["AAA"]), names)
    assert result.dims == ("field", "time", "asset")
    assert result.coords["field"].values.tolist() == ["a", "b"]
    assert result.shape == (2, len(TIMES), 1)
    assert np.isnan(result.values).all()


@pytest.mark.parametrize("names", [[], np.array([], dtype=str), pd.Index([], dtype=str)])
def test_initialize_fundamental_data_rejects_empty_names(names: Collection[str]) -> None:
    with pytest.raises(ValueError, match="facts_names must not be empty"):
        sf.initialize_fundamental_data(make_market(TIMES, ["AAA"]), names)


def test_computed_facts_keep_the_encoding_of_the_market_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_facts(monkeypatch, [sec_report(FACT_A, "2019-12-31", None, "2020-01-06")])
    encoding = {"dtype": "float32", "_FillValue": -1.0}
    market = make_market(TIMES, ["AAA"])
    market.encoding = dict(encoding)
    builders = identity_builder([FACT_A])
    assert sf.initialize_fundamental_data(market, ["a"]).encoding == encoding
    computed = sf.get_computed_facts(market, ["ind"], "ltm", builders)
    assert computed.encoding == encoding
    computed.encoding["zlib"] = True
    assert market.encoding == encoding
    np.testing.assert_array_equal(np.array(values(computed)), np.array([NAN, NAN, 5.0, NAN]))
    assert sf.load_indicators_for(market, ["ind"], "ltm", builders).encoding == {}


def test_load_indicators_places_a_report_date_written_without_dashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_facts(monkeypatch, [sec_report(REVENUES, ["2019-10-01", "2019-12-31"], 91, "20200205")])
    time_coord = make_market(["2020-02-04", "2020-02-05", "2020-02-06"], ["AAA"]).time
    result = si.load_indicators([asset("AAA", "c1")], time_coord, ["total_revenue_qf"])
    assert result is not None
    np.testing.assert_array_equal(
        result.sel(asset="AAA", field="total_revenue_qf").values, [NAN, 5.0, 5.0]
    )


def test_computed_facts_reject_a_report_date_written_without_dashes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    serve_facts(monkeypatch, [sec_report(REVENUES, ["2019-10-01", "2019-12-31"], 91, "20200205")])
    market = make_market(["2020-02-04", "2020-02-05", "2020-02-06"], ["AAA"])
    with pytest.raises(ValueError, match="'20200205' does not match format '%Y-%m-%d'"):
        sf.get_computed_facts(market, ["ind"], "qf", identity_builder([REVENUES]))
