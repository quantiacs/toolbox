from __future__ import annotations

import datetime as dt
import json
import math
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr

from qnt.data import secgov as sg, secgov_fundamental as sf, secgov_indicators as si
from qnt.data.common import DEFAULT_TAIL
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
    append_period_variants,
    load_indicator_dicts,
    load_indicators,
    standard_indicator_builders,
)
from qnt.tests.test_fundamental_mutation_gaps import COMPUTED_RECOVERY, prev, quarter
from qnt.tests.test_fundamental_synthetic_loop import TIMES, asset, identity_builder, make_market

NAN = float("nan")
D0 = dt.datetime(2001, 1, 1)
GAP = dt.timedelta(days=380)
FACT_X = "us-gaap:RevenueX"
FACT_Y = "us-gaap:RevenueY"
DEP = "us-gaap:Depreciation"
NET_INCOME = "us-gaap:NetIncomeLoss"


def at(days: int) -> dt.datetime:
    return D0 + dt.timedelta(days=days)


def iso(days: int) -> str:
    return at(days).date().isoformat()


def tail_key(date: str) -> str:
    return (dt.datetime.fromisoformat(date) + GAP).strftime("%Y-%m-%d")


def is_nan(value: float | None) -> bool:
    return value is not None and math.isnan(value)


def pairs(points: list[Point] | list[QuarterPoint]) -> list[tuple[object, ...]]:
    """Points as tuples, to compare values: the strategies return lists, as the old code did."""
    return [tuple(point) for point in points]


def same_value(left: float | None, right: float | None) -> bool:
    if left is None or right is None:
        return left is right
    return left == right or (math.isnan(left) and math.isnan(right))


def assert_series(actual: SeriesDict, expected: SeriesDict) -> None:
    assert actual.keys() == expected.keys()
    for key, value in expected.items():
        assert same_value(actual[key], value), (key, actual[key], value)


def sec_fact(
    name: str,
    period: str | list[str] | None,
    length: float | None,
    value: float | None,
    report_type: str,
    report_date: str,
    report_id: str = "r1",
    segment: object = None,
) -> SecFact:
    return {
        "cik": "c1",
        "report_id": report_id,
        "report_type": report_type,
        "report_date": report_date,
        "fact_name": name,
        "period": period,
        "period_length": length,
        "value": value,
        "segment": segment,
    }


def dep(
    period: list[str], length: float | None, value: float | None, report_type: str, report_date: str
) -> SecFact:
    return sec_fact(DEP, period, length, value, report_type, report_date)


class HasFloatValues(Protocol):
    @property
    def values(self) -> npt.NDArray[np.float64]: ...


def float_values(arr: object) -> npt.NDArray[np.float64]:
    return cast("HasFloatValues", arr).values


def period_builder(periods: str, use_report_date: bool = True) -> PeriodIndicatorBuilder:
    return PeriodIndicatorBuilder("x", [FACT_X], use_report_date, periods)


# build_series_fill_gaps


def test_fill_gaps_of_empty_series_is_empty() -> None:
    assert IndicatorUtils.build_series_fill_gaps([]) == []


def test_fill_gaps_sorts_by_date_and_closes_the_series_with_a_zero() -> None:
    series: list[Point] = [(20.0, at(10)), (10.0, at(20)), (30.0, at(0))]
    assert pairs(IndicatorUtils.build_series_fill_gaps(series)) == [
        (30.0, at(0)),
        (20.0, at(10)),
        (10.0, at(20)),
        (0, at(400)),
    ]


@pytest.mark.parametrize(("gap", "zero_day"), [(379, None), (380, 380), (381, 380), (500, 380)])
def test_fill_gaps_inserts_a_zero_380_days_after_the_previous_point(
    gap: int, zero_day: int | None
) -> None:
    expected: list[Point] = [(5.0, at(0))]
    if zero_day is not None:
        expected.append((0, at(zero_day)))
    expected += [(7.0, at(gap)), (0, at(gap + 380))]
    assert pairs(IndicatorUtils.build_series_fill_gaps([(5.0, at(0)), (7.0, at(gap))])) == expected


def test_fill_gaps_measures_each_gap_from_the_previous_point() -> None:
    series: list[Point] = [(1.0, at(0)), (2.0, at(400)), (3.0, at(500))]
    assert pairs(IndicatorUtils.build_series_fill_gaps(series)) == [
        (1.0, at(0)),
        (0, at(380)),
        (2.0, at(400)),
        (3.0, at(500)),
        (0, at(880)),
    ]


@pytest.mark.parametrize(("age", "closed"), [(379, False), (380, True)])
def test_fill_gaps_closes_the_series_only_when_the_last_point_is_380_days_old(
    age: int, closed: bool
) -> None:
    now = dt.datetime.today()
    second = now - dt.timedelta(days=990)
    last = now - dt.timedelta(days=age)
    series: list[Point] = [(1.0, now - dt.timedelta(days=1000)), (2.0, second), (3.0, last)]
    expected: list[Point] = [*series[:2], (0, second + GAP), (3.0, last)]
    if closed:
        expected.append((0, last + GAP))
    assert pairs(IndicatorUtils.build_series_fill_gaps(series)) == expected


# build_ltm_with_remove_gaps


def q(days: int, value: float | None) -> QuarterPoint:
    return (value, iso(days))


def ltm(quarters: list[QuarterPoint], annual: SeriesDict | None = None) -> list[tuple[object, ...]]:
    return pairs(IndicatorUtils.build_ltm_with_remove_gaps(quarters, annual or {}))


def test_ltm_is_a_sliding_sum_of_four_quarters_taken_in_date_order() -> None:
    quarters = [q(180, 4.0), q(360, 16.0), q(0, 8.0), q(270, 2.0), q(90, 1.0)]
    assert ltm(quarters) == [(15.0, at(270)), (23.0, at(360)), (0, at(740))]


def test_ltm_ignores_missing_and_nan_quarter_values_in_the_sum() -> None:
    quarters = [q(0, 1.0), q(90, None), q(180, NAN), q(270, 4.0)]
    assert ltm(quarters) == [(5.0, at(270)), (0, at(650))]


@pytest.mark.parametrize("gap", [100, 120])
def test_ltm_keeps_one_window_while_quarters_are_at_most_120_days_apart(gap: int) -> None:
    first = [q(0, 1.0), q(90, 2.0), q(180, 4.0), q(270, 8.0)]
    start = 270 + gap
    second = [q(start + 90 * i, value) for i, value in enumerate([16.0, 32.0, 64.0, 128.0])]
    assert ltm(first + second) == [
        (15.0, at(270)),
        (30.0, at(start)),
        (60.0, at(start + 90)),
        (120.0, at(start + 180)),
        (240.0, at(start + 270)),
        (0, at(start + 270 + 380)),
    ]


def test_ltm_restarts_the_window_after_a_gap_of_more_than_120_days() -> None:
    first = [q(0, 1.0), q(90, 2.0), q(180, 4.0), q(270, 8.0)]
    second = [q(391 + 90 * i, value) for i, value in enumerate([16.0, 32.0, 64.0, 128.0])]
    assert ltm(first + second) == [
        (15.0, at(270)),
        (0, at(650)),
        (240.0, at(661)),
        (0, at(1041)),
    ]


def test_ltm_adds_annual_values_for_dates_without_a_quarter_sum() -> None:
    quarters = [q(0, 8.0), q(90, 1.0), q(180, 4.0), q(270, 2.0), q(360, 16.0)]
    annual: SeriesDict = {iso(270): 100.0, iso(-100): 77.0}
    assert ltm(quarters, annual) == [
        (77.0, at(-100)),
        (15.0, at(270)),
        (23.0, at(360)),
        (0, at(740)),
    ]


def test_ltm_without_quarters_is_built_from_annual_values() -> None:
    assert ltm([], {iso(300): 5.0, iso(0): 3.0}) == [(3.0, at(0)), (5.0, at(300)), (0, at(680))]


# get_filtered and get_restored_by_segment


def lagged(name: str, lag: int, value: float) -> SecFact:
    end = dt.date(2020, 1, 1)
    report = (end + dt.timedelta(days=lag)).isoformat()
    return sec_fact(name, end.isoformat(), 90, value, "10-Q", report)


def test_get_filtered_drops_facts_reported_740_days_or_more_after_the_period_end() -> None:
    facts = [lagged(FACT_X, lag, float(lag)) for lag in (-5, 0, 739, 740, 741)]
    facts.append(lagged(FACT_Y, 0, 99.0))
    kept = IndicatorUtils.get_filtered(facts, [FACT_X])
    assert [fact["value"] for fact in kept] == [-5.0, 0.0, 739.0]


def test_get_filtered_accepts_a_custom_window() -> None:
    facts = [lagged(FACT_X, lag, float(lag)) for lag in (5, 9, 10, 11)]
    kept = IndicatorUtils.get_filtered(facts, [FACT_X], count_days_for_remove_old_period=10)
    assert [fact["value"] for fact in kept] == [5.0, 9.0]


def test_get_filtered_skips_facts_without_period_and_measures_from_the_period_end() -> None:
    facts = [
        sec_fact(FACT_X, None, 90, 1.0, "10-Q", "2020-04-01"),
        sec_fact(FACT_X, ["2015-01-01", "2020-03-31"], 90, 2.0, "10-Q", "2020-04-01"),
        sec_fact(FACT_X, ["2017-01-01", "2017-03-31"], 90, 3.0, "10-Q", "2020-04-01"),
        sec_fact(FACT_X, "2020-03-31", 90, 4.0, "10-Q", "2020-04-01"),
    ]
    kept = IndicatorUtils.get_filtered(facts, [FACT_X])
    assert [fact["value"] for fact in kept] == [2.0, 4.0]


def test_segment_facts_are_summed_by_period_type_and_length() -> None:
    first_quarter = ["2020-01-01", "2020-03-31"]
    second_quarter = ["2020-04-01", "2020-06-30"]
    facts = [
        sec_fact(FACT_X, first_quarter, 90, None, "10-Q", "2020-05-01", segment="S0"),
        sec_fact(FACT_X, first_quarter, 90, 3.0, "10-Q", "2020-05-01", segment="S1"),
        sec_fact(FACT_X, second_quarter, 91, 7.0, "10-Q", "2020-05-01", segment="S1"),
        sec_fact(FACT_X, first_quarter, 90, 5.0, "10-Q", "2020-05-01", segment="S2"),
        sec_fact(FACT_X, first_quarter, 90, 100.0, "10-K", "2020-05-01", segment="S1"),
        sec_fact(FACT_X, first_quarter, 90, None, "10-Q", "2020-05-01", segment="S3"),
        sec_fact(FACT_X, first_quarter, 90, 9.0, "10-Q", "2020-05-01", segment="S3"),
    ]
    restored = IndicatorUtils.get_restored_by_segment(facts)
    assert [fact["value"] for fact in restored] == [17.0, 7.0, 100.0]


def test_facts_without_segment_win_over_segment_facts() -> None:
    period = ["2020-01-01", "2020-03-31"]
    with_segment = sec_fact(FACT_X, period, 90, 3.0, "10-Q", "2020-05-01", segment="S1")
    plain = sec_fact(FACT_X, period, 90, 8.0, "10-Q", "2020-05-01")
    assert IndicatorUtils.get_restored_by_segment([with_segment, plain]) == [plain]


# get_ltm_amortization


def amortization_story() -> list[SecFact]:
    return [
        dep(["2019-01-01", "2019-03-31"], 89, 6.0, "10-Q", "2019-05-10"),
        dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20"),
        sec_fact(FACT_Y, ["2019-01-01", "2019-12-31"], 364, 999.0, "10-K", "2020-02-20"),
        dep(["2020-01-01", "2020-03-31"], 90, 7.0, "S-1", "2020-04-10"),
        dep(["2020-01-01", "2020-03-31"], 90, 4.0, "10-Q", "2020-05-10"),
        dep(["2018-07-01", "2018-09-30"], 91, 1.0, "10-Q", "2020-05-10"),
        dep(["2019-01-01", "2019-03-31"], 89, 2.0, "10-Q", "2020-05-10"),
        dep(["2019-01-01", "2019-06-30"], 180, 30.0, "10-Q", "2020-08-10"),
        dep(["2020-01-01", "2020-06-30"], 181, 41.0, "10-Q", "2020-08-10"),
        dep(["2019-01-01", "2019-09-30"], 272, 60.0, "10-Q/A", "2020-11-10"),
        dep(["2020-01-01", "2020-09-30"], 273, 75.0, "10-Q/A", "2020-11-10"),
        dep(["2019-12-01", "2020-11-30"], 364, 50.0, "10-Q", "2020-12-01"),
        dep(["2020-01-01", "2020-12-31"], 365, 120.0, "10-K", "2021-02-20"),
        dep(["2021-01-01", "2021-03-31"], 90, 9.0, "10-Q", "2021-05-10"),
        dep(["2020-01-01", "2020-06-30"], 181, 3.0, "10-Q", "2021-08-10"),
        dep(["2021-01-01", "2021-06-30"], 181, 8.0, "10-Q", "2021-08-10"),
        dep(["2020-01-01", "2020-06-30"], 181, 3.0, "10-Q", "2021-11-10"),
        dep(["2021-07-01", "2021-09-30"], 90, 8.0, "10-Q", "2021-11-10"),
        dep(["2021-07-01", "2021-09-30"], 90, 2.0, "10-Q", "2022-11-10"),
        dep(["2022-01-01", "2022-09-30"], 273, 5.0, "10-Q", "2022-11-10"),
    ]


def test_amortization_is_last_year_plus_current_minus_previous_year_to_date() -> None:
    expected: SeriesDict = {
        "2020-02-20": 100.0,
        "2020-05-10": 100.0 + 4.0 - 2.0,
        "2020-08-10": 100.0 + 41.0 - 30.0,
        "2020-11-10": 100.0 + 75.0 - 60.0,
        "2021-02-20": 120.0,
        "2021-05-10": 9.0,
        "2021-08-10": 0.0 + 8.0 - 3.0,
        "2021-11-10": NAN,
        "2022-11-10": NAN,
    }
    assert_series(IndicatorUtils.get_ltm_amortization(DEP, amortization_story()), expected)


@pytest.mark.parametrize(
    ("report_type", "length", "recognised"),
    [
        ("10-K", 341, True),
        ("10-K", 364, True),
        ("10-K", 379, True),
        ("10-K", 340, False),
        ("10-K", 380, False),
        ("10-K/A", 364, True),
        ("8-K", 364, True),
        ("10-Q", 364, False),
        ("10-Q/A", 364, False),
        ("S-1", 364, False),
    ],
)
def test_amortization_recognises_a_year_by_report_type_and_length(
    report_type: str, length: float, recognised: bool
) -> None:
    facts = [dep(["2019-01-01", "2019-12-31"], length, 50.0, report_type, "2020-02-20")]
    expected: SeriesDict = {"2020-02-20": 50.0} if recognised else {}
    assert_series(IndicatorUtils.get_ltm_amortization(DEP, facts), expected)


@pytest.mark.parametrize(("value", "length"), [(None, 364), (50.0, None)])
def test_amortization_does_not_take_a_year_without_value_or_length(
    value: float | None, length: float | None
) -> None:
    facts = [dep(["2019-01-01", "2019-12-31"], length, value, "10-K", "2020-02-20")]
    assert IndicatorUtils.get_ltm_amortization(DEP, facts) == {}


@pytest.mark.parametrize("lag", [739, 740])
def test_amortization_drops_a_year_reported_740_days_after_its_end(lag: int) -> None:
    report_date = (dt.date(2018, 1, 1) + dt.timedelta(days=lag)).isoformat()
    facts = [dep(["2017-01-01", "2018-01-01"], 364, 50.0, "10-K", report_date)]
    expected: SeriesDict = {report_date: 50.0} if lag == 739 else {}
    assert IndicatorUtils.get_ltm_amortization(DEP, facts) == expected


def year_then(*quarter_facts: SecFact) -> list[SecFact]:
    year = dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20")
    return [year, *quarter_facts]


def year_to_date_pair(length: float, report_type: str) -> list[SecFact]:
    return year_then(
        dep(["2019-01-01", "2019-03-31"], length, 3.0, report_type, "2020-05-10"),
        dep(["2020-01-01", "2020-03-31"], length, 8.0, report_type, "2020-05-10"),
    )


@pytest.mark.parametrize("length", [76, 100, 119, 151, 180, 209, 241, 270, 309])
def test_amortization_accepts_year_to_date_pairs_inside_the_quarter_ranges(length: float) -> None:
    result = IndicatorUtils.get_ltm_amortization(DEP, year_to_date_pair(length, "10-Q"))
    assert_series(result, {"2020-02-20": 100.0, "2020-05-10": 105.0})


@pytest.mark.parametrize("length", [30, 74, 75, 120, 130, 149, 150, 210, 220, 239, 240, 310, 330])
def test_amortization_rejects_year_to_date_pairs_outside_the_quarter_ranges(length: float) -> None:
    result = IndicatorUtils.get_ltm_amortization(DEP, year_to_date_pair(length, "10-Q"))
    assert_series(result, {"2020-02-20": 100.0, "2020-05-10": NAN})


@pytest.mark.parametrize(
    ("report_type", "accepted"),
    [("10-Q", True), ("10-Q/A", True), ("10-K", False), ("10-K/A", False), ("8-K", False)],
)
def test_amortization_pairs_need_a_quarterly_report_type(report_type: str, accepted: bool) -> None:
    result = IndicatorUtils.get_ltm_amortization(DEP, year_to_date_pair(100, report_type))
    assert_series(result, {"2020-02-20": 100.0, "2020-05-10": 105.0 if accepted else NAN})


@pytest.mark.parametrize(
    ("length", "year_long"),
    [
        (200, False),
        (339, False),
        (340, False),
        (341, True),
        (364, True),
        (379, True),
        (380, False),
        (500, False),
    ],
)
def test_amortization_leaves_year_long_facts_out_of_the_quarter_facts(
    length: float, year_long: bool
) -> None:
    facts = year_then(
        dep(["2019-01-01", "2019-12-31"], length, 3.0, "10-Q", "2020-05-10"),
        dep(["2020-01-01", "2020-03-31"], 90, 8.0, "10-Q", "2020-05-10"),
    )
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert_series(result, {"2020-02-20": 100.0, "2020-05-10": 8.0 if year_long else NAN})


@pytest.mark.parametrize(("older_value", "older_length"), [(None, 90), (4.0, None)])
def test_amortization_ignores_facts_without_value_or_length_among_quarter_facts(
    older_value: float | None, older_length: float | None
) -> None:
    facts = year_then(
        dep(["2019-01-01", "2019-03-31"], older_length, older_value, "10-Q", "2020-05-10"),
        dep(["2020-01-01", "2020-03-31"], 90, 8.0, "10-Q", "2020-05-10"),
    )
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert_series(result, {"2020-02-20": 100.0, "2020-05-10": 8.0})


# PeriodIndicatorBuilder


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (30, NAN),
        (74, NAN),
        (75, NAN),
        (76, 10.0),
        (119, 10.0),
        (120, NAN),
        (200, NAN),
        (339, NAN),
        (340, NAN),
        (341, 2.5),
        (379, 2.5),
        (380, NAN),
        (500, NAN),
    ],
)
def test_report_length_decides_between_quarter_year_and_neither(
    length: float, expected: float
) -> None:
    fact = sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], length, 10.0, "10-Q", "2020-05-01")
    points = period_builder("qf").build_quarter_points([fact])
    assert len(points) == 1
    assert points[0][1] == "2020-05-01"
    assert same_value(points[0][0], expected)


@pytest.mark.parametrize(
    ("report_type", "length", "value", "expected"),
    [
        ("10-Q", 90, 8.0, 8.0),
        ("10-Q/A", 90, 8.0, 8.0),
        ("10-K", 90, 8.0, 8.0),
        ("10-K/A", 90, 8.0, 8.0),
        ("8-K", 90, 8.0, NAN),
        ("S-1", 90, 8.0, NAN),
        ("10-Q", 90, None, NAN),
        ("10-Q", None, 8.0, NAN),
    ],
)
def test_only_reports_with_type_value_and_length_make_a_quarter(
    report_type: str, length: float | None, value: float | None, expected: float
) -> None:
    fact = sec_fact(FACT_X, ["2020-01-01", "2020-03-31"], length, value, report_type, "2020-05-01")
    points = period_builder("qf").build_quarter_points([fact])
    assert len(points) == 1
    assert same_value(points[0][0], expected)


def test_quarter_of_the_latest_period_is_taken_from_a_report() -> None:
    prior = sec_fact(FACT_X, ["2019-04-01", "2019-06-30"], 90, 3.0, "10-Q", "2020-08-01")
    current = sec_fact(FACT_X, ["2020-04-01", "2020-06-30"], 91, 8.0, "10-Q", "2020-08-01")
    assert pairs(period_builder("qf").build_quarter_points([current, prior])) == [
        (8.0, "2020-08-01")
    ]


def test_first_year_report_gives_a_quarter_of_the_latest_year_and_next_report_follows() -> None:
    fy2019 = sec_fact(FACT_X, ["2019-01-01", "2019-12-31"], 364, 360.0, "10-K", "2021-02-20")
    fy2020 = sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], 365, 400.0, "10-K", "2021-02-20")
    later = sec_fact(FACT_X, ["2021-01-01", "2021-03-31"], 90, 9.0, "10-Q", "2021-05-10")
    points = period_builder("qf").build_quarter_points([later, fy2019, fy2020])
    assert pairs(points) == [(100.0, "2021-02-20"), (9.0, "2021-05-10")]


A_DATE = dt.date(2020, 5, 1)


def year_report_after_quarter_reports(
    gap: int, with_earlier_quarter: bool = False
) -> list[tuple[object, ...]]:
    b_date = (A_DATE + dt.timedelta(days=gap)).isoformat()
    facts = [
        sec_fact(FACT_X, ["2020-01-01", "2020-03-31"], 90, 10.0, "10-Q", A_DATE.isoformat()),
        sec_fact(FACT_X, ["2019-01-01", "2019-12-31"], 364, 360.0, "10-K", b_date),
        sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], 365, 400.0, "10-K", b_date),
        sec_fact(FACT_X, ["2020-07-01", "2020-09-30"], 91, 70.0, "10-K", b_date),
        sec_fact(FACT_X, ["2020-10-01", "2020-12-31"], 91, 100.0, "10-K", b_date),
        sec_fact(FACT_X, ["2022-01-01", "2022-03-31"], 90, 9.0, "10-Q", "2022-05-01"),
    ]
    if with_earlier_quarter:
        facts.append(sec_fact(FACT_X, ["2019-01-01", "2019-03-31"], 90, 7.0, "10-Q", "2019-05-01"))
    return pairs(period_builder("qf").build_quarter_points(facts))


def test_year_report_within_360_days_takes_the_reported_fourth_quarter() -> None:
    b_date = (A_DATE + dt.timedelta(days=360)).isoformat()
    assert year_report_after_quarter_reports(360) == [
        (10.0, "2020-05-01"),
        (100.0, b_date),
        (9.0, "2022-05-01"),
    ]


def test_year_report_after_more_than_360_days_recovers_the_quarter_from_the_year() -> None:
    points = year_report_after_quarter_reports(361)
    b_date = (A_DATE + dt.timedelta(days=361)).isoformat()
    assert [point[1] for point in points] == ["2020-05-01", b_date, "2022-05-01"]
    assert points[0][0] == 10.0
    assert points[1][0] == pytest.approx(COMPUTED_RECOVERY)
    assert points[2][0] == 9.0


def test_year_report_gap_is_counted_from_the_previous_report() -> None:
    b_date = (A_DATE + dt.timedelta(days=360)).isoformat()
    assert year_report_after_quarter_reports(360, with_earlier_quarter=True) == [
        (7.0, "2019-05-01"),
        (10.0, "2020-05-01"),
        (100.0, b_date),
        (9.0, "2022-05-01"),
    ]


def test_year_report_without_a_quarter_recovers_it_from_the_latest_year() -> None:
    facts = [
        sec_fact(FACT_X, ["2020-01-01", "2020-03-31"], 90, 10.0, "10-Q", "2020-05-01"),
        sec_fact(FACT_X, ["2019-01-01", "2019-12-31"], 364, 360.0, "10-K", "2021-02-15"),
        sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], 365, 400.0, "10-K", "2021-02-15"),
    ]
    points = period_builder("qf").build_quarter_points(facts)
    assert [point[1] for point in points] == ["2020-05-01", "2021-02-15"]
    assert points[1][0] == pytest.approx(COMPUTED_RECOVERY)


def test_annual_series_takes_only_year_long_facts() -> None:
    period = ["2019-01-01", "2019-12-31"]
    facts = [
        sec_fact(FACT_X, period, 339, 339.0, "10-K", "2020-01-01"),
        sec_fact(FACT_X, period, 340, 340.0, "10-K", "2020-02-01"),
        sec_fact(FACT_X, period, 341, 341.0, "10-K", "2020-03-01"),
        sec_fact(FACT_X, period, 379, 379.0, "10-K", "2020-04-01"),
        sec_fact(FACT_X, period, 380, 380.0, "10-K", "2020-05-01"),
        sec_fact(FACT_X, period, 500, 500.0, "10-K", "2020-07-01"),
        sec_fact(FACT_X, period, None, 1.0, "10-K", "2020-06-01"),
    ]
    assert period_builder("af").build_series_dict(facts) == {
        "2020-03-01": 341.0,
        "2020-04-01": 379.0,
    }


def test_annual_series_takes_the_latest_year_of_a_report() -> None:
    facts = [
        sec_fact(FACT_X, ["2019-01-01", "2019-12-31"], 364, 1.0, "10-K", "2021-02-20"),
        sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], 365, 2.0, "10-K", "2021-02-20"),
    ]
    assert period_builder("af").build_series_dict(facts) == {"2021-02-20": 2.0}


def test_unsupported_periods_value_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported periods"):
        period_builder("monthly").build_series_dict([])


# InstantIndicatorBuilder


@pytest.mark.parametrize("use_report_date", [True, False])
def test_first_listed_fact_has_priority_inside_a_report(use_report_date: bool) -> None:
    period = ["2020-01-01", "2020-12-31"]
    only_c = sec_fact("x:C", period, None, 33.0, "10-K", "2021-02-20")
    only_b = sec_fact("x:B", period, None, 22.0, "10-K", "2021-02-20")
    builder = InstantIndicatorBuilder("i", ["x:A", "x:B", "x:C"], use_report_date)
    key = "2021-02-20" if use_report_date else "2020-12-31"
    assert builder.build_series_dict([only_c, only_b]) == {key: 22.0, tail_key(key): 0}


def test_instant_series_by_period_groups_facts_by_the_period_end() -> None:
    older_start = sec_fact("x:A", ["2020-01-01", "2020-12-31"], None, 1.0, "10-K", "2021-02-20")
    newer_start = sec_fact("x:A", ["2020-06-01", "2020-12-31"], None, 2.0, "10-K", "2021-02-20")
    builder = InstantIndicatorBuilder("i", ["x:A"], False)
    expected = {"2020-12-31": 2.0, tail_key("2020-12-31"): 0}
    assert builder.build_series_dict([older_start, newer_start]) == expected


def test_instant_series_takes_the_latest_period_of_a_report() -> None:
    current = sec_fact("x:A", "2020-12-31", None, 8.0, "10-K", "2021-02-20")
    prior = sec_fact("x:A", "2019-12-31", None, 5.0, "10-K", "2021-02-20")
    builder = InstantIndicatorBuilder("i", ["x:A"], True)
    expected = {"2021-02-20": 8.0, tail_key("2021-02-20"): 0}
    assert builder.build_series_dict([prior, current]) == expected


# standard builders


def test_standard_builders_are_keyed_by_the_report_date() -> None:
    assert all(builder.use_report_date for builder in standard_indicator_builders)


def test_period_variants_exist_for_period_indicators_only() -> None:
    by_alias = {builder.alias: builder for builder in standard_indicator_builders}
    for alias in ("income", "capex", "cashflow_op"):
        base = by_alias[alias]
        for suffix, periods in (("_ltm", "ltm"), ("_af", "af"), ("_qf", "qf")):
            variant = by_alias[alias + suffix]
            assert isinstance(variant, PeriodIndicatorBuilder)
            assert (variant.periods, variant.facts) == (periods, base.facts)
    assert "assets_ltm" not in by_alias
    assert "assets_af" not in by_alias


def test_append_period_variants_keeps_the_list_and_adds_three_variants() -> None:
    base = PeriodIndicatorBuilder("rev", [FACT_X], True, "ltm")
    existing = [PeriodIndicatorBuilder("old", [FACT_Y], True, "af")]
    result = append_period_variants(existing, base)
    assert [(builder.alias, builder.periods) for builder in result] == [
        ("old", "af"),
        ("rev_ltm", "ltm"),
        ("rev_af", "af"),
        ("rev_qf", "qf"),
    ]
    assert result[0] is existing[0]
    assert all(builder.facts == [FACT_X] for builder in result[1:])


# load_indicator_dicts


@dataclass
class FactsCall:
    ciks: list[str]
    facts: list[str]
    kwargs: dict[str, object]


def patch_load_facts(
    monkeypatch: pytest.MonkeyPatch, groups: list[tuple[str, list[SecFact]]]
) -> list[FactsCall]:
    calls: list[FactsCall] = []

    def fake(
        ciks: list[str], facts: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        calls.append(FactsCall(ciks, facts, kwargs))
        yield from groups

    monkeypatch.setattr(si, "load_facts", fake)
    return calls


def test_indicator_dicts_use_custom_builders_first_and_selected_standard_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets_fact = sec_fact("us-gaap:Assets", "2019-12-31", None, 5.0, "10-K", "2020-02-20")
    calls = patch_load_facts(monkeypatch, [("c1", [assets_fact])])
    custom = InstantIndicatorBuilder("mine", ["x:Mine"], True)
    result = list(
        load_indicator_dicts(
            ["c1"], ["assets", "income"], [custom], "2020-01-01", "2020-12-31", tail=100
        )
    )
    expected = {
        "mine": {},
        "assets": {"2020-02-20": 5.0, tail_key("2020-02-20"): 0},
        "income": {},
    }
    assert result == [("c1", expected)]
    assert list(result[0][1]) == ["mine", "assets", "income"]
    assert len(calls) == 1
    assert calls[0].ciks == ["c1"]
    assert sorted(calls[0].facts) == ["us-gaap:Assets", "us-gaap:NetIncomeLoss", "x:Mine"]
    kwargs = calls[0].kwargs
    assert kwargs["min_date"] == "2020-01-01"
    assert kwargs["max_date"] == "2020-12-31"
    assert kwargs["tail"] == 100
    assert kwargs["skip_segment"] is True
    assert kwargs["group_by_cik"] is True


def test_indicator_dicts_without_a_selection_use_every_standard_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_load_facts(monkeypatch, [("c1", [])])
    result = list(load_indicator_dicts(["c1"]))
    assert list(result[0][1]) == list(
        dict.fromkeys(builder.alias for builder in standard_indicator_builders)
    )
    assert set(calls[0].facts) == {
        fact for builder in standard_indicator_builders for fact in builder.facts
    }
    assert calls[0].kwargs["tail"] == DEFAULT_TAIL
    assert calls[0].kwargs["min_date"] is None


def test_indicator_dicts_with_an_empty_selection_use_no_standard_builder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_load_facts(monkeypatch, [("c1", [])])
    assert list(load_indicator_dicts(["c1"], [])) == [("c1", {})]
    assert calls[0].facts == []


def test_indicator_dicts_share_annual_series_with_the_latest_year_first(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    facts = [
        sec_fact(FACT_X, ["2019-01-01", "2019-12-31"], 364, 1.0, "10-K", "2021-02-20"),
        sec_fact(FACT_X, ["2020-01-01", "2020-12-31"], 365, 2.0, "10-K", "2021-02-20"),
    ]
    patch_load_facts(monkeypatch, [("c1", facts)])
    builders: list[IndicatorBuilder] = [PeriodIndicatorBuilder("fy", [FACT_X], True, "af")]
    assert list(load_indicator_dicts(["c1"], [], builders)) == [("c1", {"fy": {"2021-02-20": 2.0}})]


# load_indicators


@dataclass
class DictsCall:
    ciks: list[str]
    standard_indicators: Collection[str] | None
    builders: Iterable[IndicatorBuilder] | None
    min_date: str | dt.date | None
    max_date: str | dt.date | None


def patch_indicator_dicts(
    monkeypatch: pytest.MonkeyPatch, groups: list[tuple[str, dict[str, SeriesDict]]]
) -> list[DictsCall]:
    calls: list[DictsCall] = []

    def fake(
        ciks: list[str],
        standard_indicators: Collection[str] | None = None,
        builders: Iterable[IndicatorBuilder] | None = None,
        min_date: str | dt.date | None = None,
        max_date: str | dt.date | None = None,
    ) -> Iterator[tuple[str, dict[str, SeriesDict]]]:
        calls.append(DictsCall(ciks, standard_indicators, builders, min_date, max_date))
        yield from groups

    monkeypatch.setattr(si, "load_indicator_dicts", fake)
    return calls


LOAD_TIMES = ["2020-01-03", "2020-01-06", "2020-01-09"]


def cell(result: xr.DataArray, asset_id: str, field: str) -> list[float]:
    return [float(value) for value in float_values(result.sel(asset=asset_id, field=field))]


def assert_cell(result: xr.DataArray, asset_id: str, field: str, expected: list[float]) -> None:
    np.testing.assert_array_equal(np.array(cell(result, asset_id, field)), np.array(expected))


def test_load_indicators_builds_the_cube_in_cik_order_and_fills_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_indicator_dicts(
        monkeypatch,
        [
            (
                "c2",
                {"f1": {"2020-01-04": 5.0}, "f2": {"2020-01-02": 7.0, "2020-01-08": 9.0}, "f3": {}},
            ),
            (
                "c1",
                {"f1": {"2020-01-01": 1.0, "2020-01-10": 4.0}, "f2": {}, "f3": {"2020-01-06": 3.0}},
            ),
        ],
    )
    assets = [asset("AAA", "c1"), asset("BBB", "c2"), asset("NOC")]
    result = load_indicators(assets, make_market(LOAD_TIMES, ["AAA"]).time)
    assert result is not None
    assert result.dims == ("time", "field", "asset")
    assert result.name == "secgov_indicators"
    assert list(result.field.values) == ["f1", "f2", "f3"]
    assert list(result.asset.values) == ["BBB", "AAA"]
    assert [str(t)[:10] for t in result.time.values] == LOAD_TIMES
    assert_cell(result, "BBB", "f1", [NAN, 5.0, 5.0])
    assert_cell(result, "BBB", "f2", [7.0, 7.0, 9.0])
    assert_cell(result, "BBB", "f3", [NAN, NAN, NAN])
    assert_cell(result, "AAA", "f1", [1.0, 1.0, 1.0])
    assert_cell(result, "AAA", "f2", [NAN, NAN, NAN])
    assert_cell(result, "AAA", "f3", [NAN, 3.0, 3.0])
    assert len(calls) == 1
    assert calls[0].ciks == ["c1", "c2"]
    assert calls[0].standard_indicators is None
    assert calls[0].builders is None
    assert calls[0].min_date == dt.date(2020, 1, 3) - dt.timedelta(days=730)
    assert calls[0].max_date == dt.date(2020, 1, 9)


@pytest.mark.parametrize(
    ("assets", "expected_ciks"),
    [([asset("AAA", "c1")], ["c1"]), ([asset("NOC")], [])],
    ids=["no-dicts", "no-cik-assets"],
)
def test_load_indicators_returns_none_without_data_to_fill(
    monkeypatch: pytest.MonkeyPatch, assets: list[AssetInfo], expected_ciks: list[str]
) -> None:
    calls = patch_indicator_dicts(monkeypatch, [])
    assert load_indicators(assets, make_market(LOAD_TIMES, ["AAA"]).time) is None
    assert calls[0].ciks == expected_ciks


@pytest.mark.parametrize(("offset", "days"), [(10, 10), (dt.timedelta(days=5), 5)])
def test_load_indicators_single_asset_with_custom_offset_and_fill(
    monkeypatch: pytest.MonkeyPatch, offset: dt.timedelta | int, days: int
) -> None:
    calls = patch_indicator_dicts(
        monkeypatch, [("c1", {"f1": {"2020-01-03": 1.0, "2020-01-04": 2.0}})]
    )
    time_coord = make_market(["2020-01-03", "2020-01-06"], ["AAA"]).time
    assets = [asset("AAA", "c1")]
    seen: list[list[str]] = []

    def no_fill(arr: xr.DataArray) -> xr.DataArray:
        times = np.array(arr.coords["time"].values, dtype="datetime64[ns]")
        seen.append([str(moment)[:10] for moment in times])
        return arr

    unfilled = load_indicators(
        assets, time_coord, ["f"], [], start_date_offset=offset, fill_strategy=no_fill
    )
    assert unfilled is not None
    assert_cell(unfilled, "AAA", "f1", [1.0, NAN])
    assert seen == [["2020-01-03", "2020-01-04", "2020-01-06"]]
    assert calls[0].standard_indicators == ["f"]
    assert calls[0].builders == []
    assert calls[0].min_date == dt.date(2020, 1, 3) - dt.timedelta(days=days)
    filled = load_indicators(assets, time_coord)
    assert filled is not None
    assert_cell(filled, "AAA", "f1", [1.0, 2.0])


# secgov_fundamental.get_computed_facts


def patch_fundamental_loaders(
    monkeypatch: pytest.MonkeyPatch,
    assets: list[AssetInfo],
    groups: list[tuple[str, list[SecFact]]],
) -> None:
    def fake_list(
        min_date: object = None, max_date: object = None, tail: object = None, stocks_type: str = ""
    ) -> list[AssetInfo]:
        return assets

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        yield from groups

    monkeypatch.setattr(sf, "load_list", fake_list)
    monkeypatch.setattr(sf, "load_facts", fake_facts)


def test_computed_facts_route_amortization_and_period_facts_differently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20"),
        dep(["2019-01-01", "2019-03-31"], 89, 2.0, "10-Q", "2020-05-10"),
        dep(["2020-01-01", "2020-03-31"], 90, 4.0, "10-Q", "2020-05-10"),
        sec_fact(NET_INCOME, ["2019-01-01", "2019-12-31"], 364, 40.0, "10-K", "2020-02-20"),
        sec_fact(NET_INCOME, ["2020-01-01", "2020-03-31"], 90, 5.0, "10-Q", "2020-05-10"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    seen: list[tuple[list[QuarterPoint], SeriesDict]] = []

    def strategy(quarters: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
        seen.append((quarters, annual))
        return [(1.0, dt.datetime(2020, 5, 10))]

    result = sf.get_computed_facts(
        make_market(["2020-03-01", "2020-06-01", "2020-09-01"], ["AAA"]),
        ["ind"],
        "ltm",
        identity_builder([DEP, NET_INCOME]),
        build_period_strategy=strategy,
    )
    assert [(pairs(points), annual) for points, annual in seen] == [
        ([(10.0, "2020-02-20"), (5.0, "2020-05-10")], {"2020-02-20": 40.0})
    ]
    assert_cell(result, "AAA", DEP, [100.0, 102.0, NAN])
    assert_cell(result, "AAA", NET_INCOME, [NAN, 1.0, NAN])


# secgov_fundamental.load_indicators_for


def patch_computed_facts(
    monkeypatch: pytest.MonkeyPatch, fields: list[str], value: float
) -> list[tuple[list[str] | None, str, dict[str, sf.IndicatorSpec] | None]]:
    calls: list[tuple[list[str] | None, str, dict[str, sf.IndicatorSpec] | None]] = []

    def fake(
        data: xr.DataArray,
        names: list[str] | None = None,
        period: str = "ltm",
        builders: dict[str, sf.IndicatorSpec] | None = None,
    ) -> xr.DataArray:
        calls.append((names, period, builders))
        computed = sf.initialize_fundamental_data(data, fields)
        key = {"field": fields[0], "time": pd.Timestamp("2020-01-03"), "asset": "AAA"}
        computed.loc[key] = value
        return computed

    monkeypatch.setattr(sf, "get_computed_facts", fake)
    return calls


def test_load_indicators_for_builds_the_requested_indicators_and_fills_forward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_computed_facts(monkeypatch, [FACT_X], 5.0)
    builders = identity_builder([FACT_X])
    result = sf.load_indicators_for(make_market(TIMES, ["AAA", "BBB"]), ["ind"], "qf", builders)
    assert calls == [(["ind"], "qf", builders)]
    assert result.dims == ("time", "field", "asset")
    assert result.name == "secgov_indicators"
    assert list(result.field.values) == ["ind"]
    assert_cell(result, "AAA", "ind", [NAN, 5.0, 5.0, 5.0])
    assert_cell(result, "BBB", "ind", [NAN] * 4)


def test_load_indicators_for_defaults_to_all_indicators(monkeypatch: pytest.MonkeyPatch) -> None:
    facts = sorted({fact for spec in sf.GLOBAL_INDICATORS.values() for fact in spec["facts"]})
    calls = patch_computed_facts(monkeypatch, [*facts, sf.SHARES_PERIOD_FIELD], 5.0)
    market = make_market(TIMES, ["AAA", "BBB"])
    split_cumprod = xr.ones_like(market).assign_coords(field=["split_cumprod"])
    result = sf.load_indicators_for(xr.concat([market, split_cumprod], "field"))
    assert len(calls) == 1
    assert calls[0][0] == sf.get_all_indicator_names()
    assert calls[0][2] == sf.GLOBAL_INDICATORS
    assert list(result.field.values) == sf.get_all_indicator_names()


PRICE_INDICATORS = [
    "market_capitalization",
    "ev",
    "ev_divide_by_ebitda",
    "p_divide_by_e",
    "p_divide_by_bv",
    "p_divide_by_s",
    "ev_divide_by_s",
]


def test_load_indicators_for_without_split_cumprod_names_the_field_and_the_price_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_computed_facts(monkeypatch, [FACT_X], 5.0)
    market = make_market(TIMES, ["AAA"])
    expected = "'split_cumprod' for the indicators: " + ", ".join(PRICE_INDICATORS) + "$"
    with pytest.raises(ValueError, match=expected):
        sf.load_indicators_for(market)
    reused: dict[str, sf.IndicatorSpec] = {
        "cap": {"facts": [FACT_X], "build": sf.build_market_capitalization}
    }
    with pytest.raises(ValueError, match="'split_cumprod' for the indicators: cap$"):
        sf.load_indicators_for(market, ["cap", "cap"], "ltm", reused)
    assert calls == []


def test_load_indicators_for_without_split_cumprod_builds_the_other_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    names = [name for name in sf.get_all_indicator_names() if name not in PRICE_INDICATORS]
    specs = [sf.GLOBAL_INDICATORS[name] for name in names]
    facts = ["us-gaap:Assets", *(fact for spec in specs for fact in spec["facts"])]
    calls = patch_computed_facts(
        monkeypatch, list(dict.fromkeys([*facts, sf.SHARES_PERIOD_FIELD])), 5.0
    )
    result = sf.load_indicators_for(make_market(TIMES, ["AAA"]), names)
    assert len(calls) == 1
    assert list(result.field.values) == names
    assert_cell(result, "AAA", "assets", [NAN, 5.0, 5.0, 5.0])


TIME_ORDER_ERROR = "^the market data must have the dates in ascending order: load the data with forward_order=True$"
TIME_ORDER_FACTS = [
    sec_fact("us-gaap:Assets", "2019-12-31", None, 1000.0, "10-K", "2020-01-03"),
    sec_fact(
        "dei:EntityCommonStockSharesOutstanding", "2019-12-31", None, 10.0, "10-K", "2020-01-03"
    ),
]


def market_with_split_cumprod() -> xr.DataArray:
    market = make_market(TIMES, ["AAA"])
    split_cumprod = market.copy(data=np.array([[[0.5]], [[0.5]], [[1.0]], [[1.0]]]))
    return xr.concat([market, split_cumprod.assign_coords(field=["split_cumprod"])], "field")


def patch_recorded_loaders(
    monkeypatch: pytest.MonkeyPatch, groups: list[tuple[str, list[SecFact]]]
) -> list[str]:
    calls: list[str] = []

    def fake_list(
        min_date: object = None, max_date: object = None, tail: object = None, stocks_type: str = ""
    ) -> list[AssetInfo]:
        calls.append("load_list")
        return [asset("AAA", "c1")]

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        calls.append("load_facts")
        return iter(groups)

    monkeypatch.setattr(sf, "load_list", fake_list)
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    return calls


@pytest.mark.parametrize("order", [[3, 2, 1, 0], [1, 3, 0, 2]])
@pytest.mark.parametrize("name", ["market_capitalization", "assets"])
@pytest.mark.parametrize("facts", [TIME_ORDER_FACTS, []])
def test_load_indicators_for_rejects_time_not_in_ascending_order_before_loading(
    monkeypatch: pytest.MonkeyPatch, order: list[int], name: str, facts: list[SecFact]
) -> None:
    calls = patch_recorded_loaders(monkeypatch, [("c1", facts)])
    with pytest.raises(ValueError, match=TIME_ORDER_ERROR):
        sf.load_indicators_for(market_with_split_cumprod().isel(time=order), [name])
    assert calls == []


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("market_capitalization", [NAN, 2020.0, 2040.0, 2060.0]),
        ("assets", [NAN, 1000.0, 1000.0, 1000.0]),
    ],
)
def test_load_indicators_for_builds_indicators_for_time_in_ascending_order(
    monkeypatch: pytest.MonkeyPatch, name: str, expected: list[float]
) -> None:
    calls = patch_recorded_loaders(monkeypatch, [("c1", TIME_ORDER_FACTS)])
    result = sf.load_indicators_for(market_with_split_cumprod(), [name])
    assert calls == ["load_list", "load_facts"]
    assert_cell(result, "AAA", name, expected)


def test_computed_facts_keep_the_shares_day_for_market_capitalization_by_hand(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the fact day is inside the window, after a split; the fact is filed later
    shares = sec_fact(
        "dei:EntityCommonStockSharesOutstanding", "2020-01-03", None, 10.0, "10-K", "2020-01-06"
    )
    patch_recorded_loaders(monkeypatch, [("c1", [shares])])
    close = make_market(TIMES, ["AAA"])
    split_cumprod = close.copy(data=np.array([[[0.25]], [[0.5]], [[1.0]], [[1.0]]]))
    market = xr.concat([close, split_cumprod.assign_coords(field=["split_cumprod"])], "field")
    computed = sf.get_computed_facts(market, ["market_capitalization"])
    fact_day = float(np.datetime64("2020-01-03", "D").astype(np.int64))
    assert_cell(computed, "AAA", sf.SHARES_PERIOD_FIELD, [NAN, NAN, fact_day, NAN])
    merged = xr.concat(
        [computed.ffill("time"), market.sel(field="close"), market.sel(field="split_cumprod")],
        "field",
    )
    by_hand = sf.build_market_capitalization(merged)
    # 10 shares * close 102, 103 / split_cumprod 0.5 of the fact day
    expected = [NAN, NAN, 2040.0, 2060.0]
    np.testing.assert_array_equal(by_hand.sel(asset="AAA").values, np.array(expected))
    result = sf.load_indicators_for(market, ["market_capitalization"])
    assert_cell(result, "AAA", "market_capitalization", expected)


def test_load_indicators_for_custom_builder_over_ev_without_split_cumprod_names_the_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = patch_recorded_loaders(monkeypatch, [("c1", TIME_ORDER_FACTS)])

    def half_ev(data: xr.DataArray) -> xr.DataArray:
        return sf.build_ev(data) / 2

    facts = [
        *sf.FACT_GROUPS["debt"],
        *sf.FACT_GROUPS["cash_equivalents"],
        *sf.FACT_GROUPS["shares"],
    ]
    builders: dict[str, sf.IndicatorSpec] = {"half_ev": {"facts": facts, "build": half_ev}}
    with pytest.raises(
        ValueError,
        match="^fundamental_facts must have the field 'split_cumprod' for the market capitalization$",
    ):
        sf.load_indicators_for(make_market(TIMES, ["AAA"]), ["half_ev"], "ltm", builders)
    assert calls == ["load_list", "load_facts"]


# QuarterHistory windows not pinned by test_fundamental_mutation_gaps


def test_entries_outside_every_window_do_not_stop_the_scan() -> None:
    assert prev([quarter(300, 5.0), quarter(0, 8.0)]) == pytest.approx(26.0)


def test_zero_valued_third_quarter_counts_as_zero_in_the_second_quarter_branch() -> None:
    assert prev([quarter(150, 0.0), quarter(50, 11.0)], val=100.0) == pytest.approx(44.5)


# Behaviour of the old code kept by the port (review R1-R5)


@pytest.mark.parametrize("tail", [pd.Timedelta(days=30), np.timedelta64(30, "D")])
def test_load_forms_takes_pandas_and_numpy_timedelta_tail(
    monkeypatch: pytest.MonkeyPatch, tail: object
) -> None:
    bodies: list[dict[str, object]] = []

    def fake_request(uri: str, data: bytes | None) -> bytes:
        assert data is not None
        bodies.append(json.loads(data))
        return b"[]"

    monkeypatch.setattr(sg, "request_with_retry", fake_request)
    monkeypatch.setattr(sg, "track_event", lambda event: None)
    assert list(sg.load_forms(["c1"], max_date="2020-03-31", tail=tail)) == []
    assert bodies[0]["min_date"] == "2020-03-01"


def test_load_indicators_for_fills_every_copy_of_a_repeated_indicator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_computed_facts(monkeypatch, [FACT_X], 5.0)

    def only_second_day(data: xr.DataArray) -> xr.DataArray:
        values = data.sel(field=FACT_X)
        return values.where(values.time == values.time[1])

    builders: dict[str, sf.IndicatorSpec] = {"ind": {"facts": [FACT_X], "build": only_second_day}}
    result = sf.load_indicators_for(make_market(TIMES, ["AAA"]), ["ind", "ind"], "ltm", builders)
    assert list(result.field.values) == ["ind", "ind"]
    for position in range(2):
        np.testing.assert_array_equal(
            result.isel(field=position).sel(asset="AAA").values, [NAN, 5.0, 5.0, 5.0]
        )


def test_dates_without_zero_padding_are_read() -> None:
    fact = sec_fact(FACT_X, "2020-1-31", None, 1.0, "10-Q", "2020-2-5")
    assert IndicatorUtils.get_filtered([fact], [FACT_X]) == [fact]
    instant = InstantIndicatorBuilder("x", [FACT_X], True).build_series_dict([dict(fact)])
    assert instant == {"2020-02-05": 1.0, "2021-02-19": 0}
    quarter = sec_fact(FACT_X, ["2019-1-1", "2019-3-31"], 89, 100.0, "10-Q", "2019-5-10")
    year = sec_fact(FACT_X, ["2019-1-1", "2019-12-31"], 364, 470.0, "10-K", "2020-2-14")
    quarters = period_builder("qf").build_series_dict([quarter, year])
    assert quarters == {
        "2020-2-14": pytest.approx(470.0 - (470.0 - 300.0) / 3.0),
        "2019-5-10": 100.0,
    }


def test_computed_facts_place_a_report_date_without_zero_padding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = sec_fact(NET_INCOME, ["2020-1-1", "2020-3-31"], 90, 5.0, "10-Q", "2020-5-10")
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", [report])])
    market = make_market(["2020-03-01", "2020-06-01", "2020-09-01"], ["AAA"])
    result = sf.get_computed_facts(market, ["ind"], "qf", identity_builder([NET_INCOME]))
    assert_cell(result, "AAA", NET_INCOME, [NAN, 5.0, NAN])


def test_load_indicators_reads_dates_without_zero_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_indicator_dicts(monkeypatch, [("c1", {"f1": {"2020-1-4": 5.0}})])
    result = load_indicators([asset("AAA", "c1")], make_market(LOAD_TIMES, ["AAA"]).time)
    assert result is not None
    assert_cell(result, "AAA", "f1", [NAN, 5.0, 5.0])


def test_load_indicators_rejects_repeated_dates(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_indicator_dicts(monkeypatch, [("c1", {"f1": {"2020-01-04": 5.0}})])
    times = make_market(["2020-01-03", "2020-01-06", "2020-01-06"], ["AAA"]).time
    with pytest.raises(ValueError, match="duplicate"):
        load_indicators([asset("AAA", "c1")], times)


def test_ltm_and_gap_strategies_return_lists_as_before() -> None:
    quarters: list[QuarterPoint] = [
        (1.0, "2020-01-10"),
        (2.0, "2020-02-20"),
        (3.0, "2020-04-01"),
        (4.0, "2020-05-15"),
    ]
    points = IndicatorUtils.build_ltm_with_remove_gaps(quarters, {"2019-12-31": 7.0})
    assert points == [
        [7.0, dt.datetime(2019, 12, 31)],
        [10.0, dt.datetime(2020, 5, 15)],
        [0, dt.datetime(2021, 5, 30)],
    ]
    assert type(points[1][0]) is np.float64
    filled = IndicatorUtils.build_series_fill_gaps([(1.0, at(0)), (2.0, at(730))])
    assert filled == [(1.0, at(0)), [0, at(380)], (2.0, at(730)), [0, at(1110)]]


def test_custom_ltm_strategy_gets_mutable_quarter_points() -> None:
    seen: list[list[QuarterPoint]] = []

    def strategy(points: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
        seen.append(points)
        for point in points:
            point[0] = 1.0
        return []

    facts = [
        sec_fact(FACT_X, ["2019-01-01", "2019-03-31"], 89, 100.0, "10-Q", "2019-05-10"),
        sec_fact(FACT_X, ["2019-04-01", "2019-06-30"], 90, 110.0, "10-Q", "2019-08-09"),
    ]
    PeriodIndicatorBuilder("x", [FACT_X], True, "ltm", strategy).build_series_dict(facts)
    assert seen == [[[1.0, "2019-05-10"], [1.0, "2019-08-09"]]]
