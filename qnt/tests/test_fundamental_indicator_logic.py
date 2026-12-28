from __future__ import annotations

import copy
import datetime as dt
import json
import math
from collections.abc import Callable, Collection, Iterable, Iterator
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


def test_ltm_annual_values_replace_quarter_sums_and_fill_dates_without_one() -> None:
    quarters = [q(0, 8.0), q(90, 1.0), q(180, 4.0), q(270, 2.0), q(360, 16.0)]
    annual: SeriesDict = {iso(270): 100.0, iso(-100): 77.0}
    assert ltm(quarters, annual) == [
        (77.0, at(-100)),
        (100.0, at(270)),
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


def computed_tags(
    market: xr.DataArray, names: list[str], period: str = "ltm"
) -> xr.DataArray:
    """The series of every tag of the indicators and the gap fields of these tags."""
    tags = [tag for name in names for tag in sf._indicator_tags(sf.GLOBAL_INDICATORS[name])]
    fields = list(dict.fromkeys(tags))
    fields += [sf._GAP_FIELDS[tag] for tag in fields if tag in sf._GAP_FIELDS]
    return sf.get_computed_facts(
        market, ["tags"], period, {"tags": {"facts": fields, "build": lambda cube: cube}}
    )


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
    # the amortization: the year plus the year-to-date value less the same value a year before
    reports = [
        dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20"),
        dep(["2019-01-01", "2019-03-31"], 89, 2.0, "10-Q", "2020-05-10"),
        dep(["2020-01-01", "2020-03-31"], 90, 4.0, "10-Q", "2020-05-10"),
        sec_fact(EPS_DILUTED, ["2019-01-01", "2019-12-31"], 364, 40.0, "10-K", "2020-02-20"),
        sec_fact(EPS_DILUTED, ["2020-01-01", "2020-03-31"], 90, 5.0, "10-Q", "2020-05-10"),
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
        identity_builder([DEP, EPS_DILUTED]),
        build_period_strategy=strategy,
    )
    assert [(pairs(points), annual) for points, annual in seen] == [
        ([(10.0, "2020-02-20"), (5.0, "2020-05-10")], {"2020-02-20": 40.0})
    ]
    assert_cell(result, "AAA", DEP, [100.0, 102.0, NAN])
    assert_cell(result, "AAA", EPS_DILUTED, [NAN, 1.0, NAN])


CASH = "us-gaap:CashAndCashEquivalentsAtCarryingValue"
STI = "us-gaap:ShortTermInvestments"
AFS = "us-gaap:AvailableForSaleSecuritiesCurrent"
MSC = "us-gaap:MarketableSecuritiesCurrent"
AFSD = "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent"
CASH_TIMES = ["2020-01-02", "2020-02-03", "2020-05-01", "2020-08-03"]
BALANCE_DAYS = {"2020-01-31": "2019-12-31", "2020-04-30": "2020-03-31", "2020-07-30": "2020-06-30"}


def balance(name: str, value: float | None, report_date: str, segment: object = None) -> SecFact:
    period = BALANCE_DAYS[report_date]
    return sec_fact(name, period, None, value, "10-Q", report_date, report_date, segment)


def cash_reports() -> list[SecFact]:
    return [
        balance(CASH, 100.0, "2020-01-31"),
        balance(STI, 7.0, "2020-01-31"),
        balance(AFS, 3.0, "2020-01-31"),
        balance(MSC, 5.0, "2020-01-31"),
        balance(CASH, 110.0, "2020-04-30"),
        balance(CASH, 120.0, "2020-07-30"),
        balance(STI, 9.0, "2020-07-30"),
    ]


def computed_cash(
    monkeypatch: pytest.MonkeyPatch,
    reports: list[SecFact],
    indicator_names: list[str] | None = None,
    builders: dict[str, sf.IndicatorSpec] | None = None,
) -> xr.DataArray:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(CASH_TIMES, ["AAA"])
    if builders is None:
        return computed_tags(market, indicator_names or ["cash_and_cash_equivalents_full"])
    return sf.get_computed_facts(market, indicator_names, "ltm", builders)


def test_cash_report_without_a_cash_part_gives_the_part_zero_from_the_report_date(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = computed_cash(monkeypatch, cash_reports())
    assert_cell(result, "AAA", CASH, [NAN, 100.0, 110.0, 120.0])
    assert_cell(result, "AAA", STI, [NAN, 7.0, 0.0, 9.0])
    assert_cell(result, "AAA", AFS, [NAN, 3.0, 0.0, 0.0])
    assert_cell(result, "AAA", MSC, [NAN, 5.0, 0.0, 0.0])
    assert_cell(result, "AAA", AFSD, [NAN, 0.0, 0.0, 0.0])


def test_cash_parts_reset_reaches_short_term_investments_and_the_full_cash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", cash_reports())])
    result = sf.load_indicators_for(
        make_market(CASH_TIMES, ["AAA"]),
        ["short_term_investments", "cash_and_cash_equivalents_full"],
    )
    assert_cell(result, "AAA", "short_term_investments", [NAN, 7.0, 0.0, 9.0])
    assert_cell(result, "AAA", "cash_and_cash_equivalents_full", [0.0, 115.0, 110.0, 129.0])


def test_cash_parts_requested_alone_are_reset_by_the_cash_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = computed_cash(monkeypatch, cash_reports(), ["ind"], identity_builder([STI, AFS]))
    assert_cell(result, "AAA", STI, [NAN, 7.0, 0.0, 9.0])
    assert_cell(result, "AAA", AFS, [NAN, 3.0, 0.0, 0.0])


def test_cash_parts_reset_needs_a_cash_value_without_segment_and_ignores_part_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        balance(CASH, 100.0, "2020-01-31"),
        balance(STI, 7.0, "2020-01-31"),
        balance(CASH, None, "2020-04-30"),
        balance(CASH, 50.0, "2020-04-30", "segment-a"),
        balance(CASH, 120.0, "2020-07-30"),
        balance(STI, 9.0, "2020-07-30", "segment-a"),
    ]
    result = computed_cash(monkeypatch, reports)
    assert_cell(result, "AAA", STI, [NAN, 7.0, NAN, 0.0])


def test_cash_debt_securities_value_reaches_the_full_cash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [*cash_reports(), balance(AFSD, 4.0, "2020-04-30")]
    computed = computed_cash(monkeypatch, reports)
    assert_cell(computed, "AAA", AFSD, [NAN, 0.0, 4.0, 0.0])
    result = sf.load_indicators_for(
        make_market(CASH_TIMES, ["AAA"]), ["cash_and_cash_equivalents_full"]
    )
    assert_cell(result, "AAA", "cash_and_cash_equivalents_full", [0.0, 115.0, 114.0, 129.0])


@pytest.mark.parametrize(("last_report", "known"), [("2020-01-31", 2), ("2020-04-30", 3)])
def test_cash_parts_reset_does_not_depend_on_later_reports(
    monkeypatch: pytest.MonkeyPatch, last_report: str, known: int
) -> None:
    earlier = [fact for fact in cash_reports() if fact["report_date"] <= last_report]
    full = computed_cash(monkeypatch, cash_reports())
    prefix = computed_cash(monkeypatch, earlier)
    for field in (CASH, STI, AFS, MSC, AFSD):
        np.testing.assert_array_equal(
            np.array(cell(full, "AAA", field)[:known]),
            np.array(cell(prefix, "AAA", field)[:known]),
        )


def test_short_term_investments_requests_the_cash_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[list[str]] = []

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        requested.append(fact_names)
        yield ("c1", cash_reports())

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [])
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    result = sf.load_indicators_for(make_market(CASH_TIMES, ["AAA"]), ["short_term_investments"])
    assert [sorted(names) for names in requested] == [
        sorted({STI, *sf._CASH_FACTS, TOTAL_ASSETS, *sf._REPORT_DAY_FACTS})
    ]
    assert_cell(result, "AAA", "short_term_investments", [NAN, 7.0, 0.0, 9.0])


@pytest.mark.parametrize("name", ["short_term_investments", "liabilities_divide_by_ebitda"])
def test_indicators_that_do_not_read_the_cash_fallback_do_not_list_it_in_their_facts(
    name: str,
) -> None:
    # their facts only: the cash candidates are loaded with the cash (_requested_facts)
    assert "us-gaap:Cash" not in sf.GLOBAL_INDICATORS[name]["facts"]


def balance_day_reports(with_assets: bool) -> list[SecFact]:
    # the 2020-04-30 10-Q has the cash only in the comparative column (2019-12-31); the 2020-07-30
    # 10-Q has it for its balance sheet (2020-06-30) and for a later day
    assets = [
        sec_fact("us-gaap:Assets", "2019-12-31", None, 1000.0, "10-Q", "2020-01-31", "2020-01-31"),
        sec_fact("us-gaap:Assets", "2019-12-31", None, 1000.0, "10-Q", "2020-04-30", "2020-04-30"),
        sec_fact("us-gaap:Assets", "2020-03-31", None, 1100.0, "10-Q", "2020-04-30", "2020-04-30"),
        sec_fact("us-gaap:Assets", "2020-06-30", None, 1200.0, "10-Q", "2020-07-30", "2020-07-30"),
    ]
    return [
        *(assets if with_assets else []),
        balance(CASH, 100.0, "2020-01-31"),
        sec_fact(CASH, "2019-12-31", None, 100.0, "10-Q", "2020-04-30", "2020-04-30"),
        balance(CASH, 120.0, "2020-07-30"),
        sec_fact(CASH, "2020-07-15", None, 130.0, "10-Q", "2020-07-30", "2020-07-30"),
    ]


def test_balance_fact_of_a_day_other_than_the_balance_sheet_of_its_report_is_not_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = computed_cash(monkeypatch, balance_day_reports(True), ["ind"], identity_builder([CASH]))
    assert_cell(result, "AAA", CASH, [NAN, 100.0, NAN, 120.0])


def test_balance_fact_of_a_report_without_the_total_assets_is_taken_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = computed_cash(monkeypatch, balance_day_reports(False), ["ind"], identity_builder([CASH]))
    assert_cell(result, "AAA", CASH, [NAN, 100.0, 100.0, 130.0])


def test_balance_day_is_that_of_the_total_assets_without_segment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        {**fact, "segment": [{"dimension": "x:Axis", "value": "x:Member"}]}
        if fact["fact_name"] == "us-gaap:Assets"
        else fact
        for fact in balance_day_reports(True)
    ]
    result = computed_cash(monkeypatch, reports, ["ind"], identity_builder([CASH]))
    assert_cell(result, "AAA", CASH, [NAN, 100.0, 100.0, 130.0])


def test_shares_of_the_cover_page_day_are_not_a_comparative_column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact("us-gaap:Assets", "2020-03-31", None, 1100.0, "10-Q", "2020-04-30", "2020-04-30"),
        sec_fact(sf._SHARES_FACT, "2020-04-24", None, 50.0, "10-Q", "2020-04-30", "2020-04-30"),
    ]
    result = computed_cash(monkeypatch, reports, ["ind"], identity_builder([sf._SHARES_FACT]))
    assert_cell(result, "AAA", sf._SHARES_FACT, [NAN, NAN, 50.0, NAN])


def test_extinguishment_of_debt_of_the_comparative_column_is_taken(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # GainsLossesOnExtinguishmentOfDebt is a period, not a fact of the balance sheet: the 10-K
    # with it for the year before only keeps it
    reports = [
        sec_fact(TOTAL_ASSETS, "2020-12-31", None, 900.0, "10-K", "2021-02-20", "r1"),
        sec_fact(
            EXTINGUISHMENT, ["2019-01-01", "2019-12-31"], 364, 7.0, "10-K", "2021-02-20", "r1"
        ),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.get_computed_facts(
        make_market(["2021-02-22"], ["AAA"]), ["ind"], "ltm", identity_builder([EXTINGUISHMENT])
    )
    assert_cell(result, "AAA", EXTINGUISHMENT, [7.0])


def test_balance_fact_in_segments_alone_at_the_balance_day_is_not_the_sibling_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # r2 has the notes without segment for the day of the balance sheet of r1 only (its
    # comparative column) and in segments for its own: no zero; r3 has no notes: the zero
    notes = "us-gaap:JuniorSubordinatedNotes"
    reports = [
        sec_fact(TOTAL_ASSETS, "2020-12-31", None, 900.0, "10-K", "2021-02-20", "r1"),
        sec_fact(notes, "2020-12-31", None, 1000.0, "10-K", "2021-02-20", "r1"),
        sec_fact(TOTAL_ASSETS, "2021-12-31", None, 950.0, "10-K", "2022-02-24", "r2"),
        sec_fact(notes, "2020-12-31", None, 1000.0, "10-K", "2022-02-24", "r2"),
        sec_fact(notes, "2021-12-31", None, 1100.0, "10-K", "2022-02-24", "r2", "x"),
        sec_fact(TOTAL_ASSETS, "2022-12-31", None, 990.0, "10-K", "2023-02-24", "r3"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2021-02-22", "2022-02-25", "2023-02-27"]
    result = sf.get_computed_facts(
        make_market(times, ["AAA"]), ["ind"], "ltm", identity_builder([notes])
    )
    assert_cell(result, "AAA", notes, [1000.0, NAN, 0.0])


@pytest.mark.parametrize("time_period", ["ltm", "qf", "af"])
def test_balance_facts_request_the_total_assets(time_period: str) -> None:
    assert sf._ANNUAL_REPORT_FACT in sf._requested_facts([CASH], time_period)
    assert sf._ANNUAL_REPORT_FACT in sf._requested_facts(["us-gaap:LongTermDebt"], time_period)
    assert sf._ANNUAL_REPORT_FACT not in sf._requested_facts([sf._SHARES_FACT], time_period)
    assert sf._ANNUAL_REPORT_FACT not in sf._requested_facts(["us-gaap:Revenues"], "qf")


def test_balance_fact_requested_alone_equals_it_requested_with_the_total_assets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = balance_day_reports(True)
    alone = computed_cash(monkeypatch, reports, ["ind"], identity_builder([CASH]))
    both = computed_cash(monkeypatch, reports, ["ind"], identity_builder([CASH, "us-gaap:Assets"]))
    assert_cell(both, "AAA", CASH, cell(alone, "AAA", CASH))


IE = "us-gaap:InterestExpense"
IENO = "us-gaap:InterestExpenseNonoperating"
IEN = "us-gaap:InterestIncomeExpenseNet"
IENNO = "us-gaap:InterestIncomeExpenseNonoperatingNet"
TOTAL_ASSETS = "us-gaap:Assets"
INTEREST_PAIRS = [(IE, IENO), (IEN, IENNO)]
INTEREST_TIMES = ["2020-03-02", "2020-05-11", "2020-08-10", "2020-11-09", "2021-02-22", "2021-03-08"]
QUARTERS = {
    "2019Q1": ["2019-01-01", "2019-03-31"],
    "2019Q2": ["2019-04-01", "2019-06-30"],
    "2019Q3": ["2019-07-01", "2019-09-30"],
    "2019Q4": ["2019-10-01", "2019-12-31"],
    "2019H1": ["2019-01-01", "2019-06-30"],
    "2019M9": ["2019-01-01", "2019-09-30"],
    "2019": ["2019-01-01", "2019-12-31"],
    "2020Q1": ["2020-01-01", "2020-03-31"],
    "2020Q2": ["2020-04-01", "2020-06-30"],
    "2020Q3": ["2020-07-01", "2020-09-30"],
    "2020Q4": ["2020-10-01", "2020-12-31"],
    "2020H1": ["2020-01-01", "2020-06-30"],
    "2020M9": ["2020-01-01", "2020-09-30"],
    "2020": ["2020-01-01", "2020-12-31"],
}


def interest(name: str, period: str, value: float, report_type: str, report_date: str) -> SecFact:
    start, end = QUARTERS[period]
    length = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
    return sec_fact(name, QUARTERS[period], length, value, report_type, report_date, report_date)


def tag_change_reports(main: str, successor: str) -> list[SecFact]:
    # quarters 2019: 9, 10, 10, 11; 2020: 12, 13, 14, 13; each 10-Q gives the quarter, the
    # year-to-date value and the same values a year before
    return [
        interest(main, "2019Q1", 9.0, "10-Q", "2019-05-10"),
        interest(main, "2019Q2", 10.0, "10-Q", "2019-08-09"),
        interest(main, "2019H1", 19.0, "10-Q", "2019-08-09"),
        interest(main, "2019Q3", 10.0, "10-Q", "2019-11-08"),
        interest(main, "2019M9", 29.0, "10-Q", "2019-11-08"),
        interest(main, "2019", 40.0, "10-K", "2020-02-20"),
        interest(main, "2019Q4", 11.0, "10-K", "2020-02-20"),
        interest(successor, "2020Q1", 12.0, "10-Q", "2020-05-08"),
        interest(successor, "2019Q1", 9.0, "10-Q", "2020-05-08"),
        interest(successor, "2020Q2", 13.0, "10-Q", "2020-08-07"),
        interest(successor, "2020H1", 25.0, "10-Q", "2020-08-07"),
        interest(successor, "2019Q2", 10.0, "10-Q", "2020-08-07"),
        interest(successor, "2019H1", 19.0, "10-Q", "2020-08-07"),
        interest(successor, "2020Q3", 14.0, "10-Q", "2020-11-06"),
        interest(successor, "2020M9", 39.0, "10-Q", "2020-11-06"),
        interest(successor, "2019Q3", 10.0, "10-Q", "2020-11-06"),
        interest(successor, "2019M9", 29.0, "10-Q", "2020-11-06"),
        interest(successor, "2020", 52.0, "10-K", "2021-02-19"),
        interest(successor, "2020Q4", 13.0, "10-K", "2021-02-19"),
    ]


def computed_interest(
    monkeypatch: pytest.MonkeyPatch, reports: list[SecFact], facts: list[str]
) -> xr.DataArray:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    return sf.get_computed_facts(
        make_market(INTEREST_TIMES, ["AAA"]), ["ind"], "ltm", identity_builder(facts)
    )


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_successor_fact_of_a_report_without_the_main_tag_counts_as_the_main_fact(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    reports = [interest(successor, "2019", 40.0, "10-K", "2020-02-20")]
    result = computed_interest(monkeypatch, reports, [main, successor])
    assert_cell(result, "AAA", main, [40.0, NAN, NAN, NAN, NAN, 0.0])
    assert_cell(result, "AAA", successor, [40.0, NAN, NAN, NAN, NAN, 0.0])
    assert reports[0]["fact_name"] == successor


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_report_with_both_tags_takes_the_main_tag(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    reports = [
        *tag_change_reports(main, main),
        interest(successor, "2020Q1", 99.0, "10-Q", "2020-05-08"),
    ]
    result = computed_interest(monkeypatch, reports, [main, successor])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])
    assert_cell(result, "AAA", successor, [NAN, NAN, NAN, NAN, NAN, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_report_with_the_main_tag_in_a_segment_only_takes_the_successor(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    reports = [
        *tag_change_reports(main, successor),
        {**interest(main, "2020Q1", 99.0, "10-Q", "2020-05-08"), "segment": "x"},
    ]
    result = computed_interest(monkeypatch, reports, [main, successor])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_successor_report_filed_the_same_day_as_a_main_tag_report_still_counts(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    # reports are told apart by report_id: 40, 43, 46, 50, 52 as without the other report
    reports = [
        *tag_change_reports(main, successor),
        {**interest(main, "2019", 40.0, "8-K", "2020-05-08"), "report_id": "other-report"},
    ]
    result = computed_interest(monkeypatch, reports, [main, successor])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_successor_period_missing_from_the_main_tag_of_the_same_report_is_not_used(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    # the successor fact (77) is not used: the 2020-08-07 LTM stays 40 + 25 - 19 = 46
    reports = [
        *tag_change_reports(main, main),
        {
            **interest(successor, "2020Q2", 77.0, "10-Q", "2020-08-07"),
            "period": ["2020-04-02", "2020-06-30"],
        },
    ]
    result = computed_interest(monkeypatch, reports, [main, successor])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_ltm_continues_through_the_tag_change(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    # The year of the 2019 10-K (40) plus the year-to-date value of each successor 10-Q less the
    # same value a year before: 2020-05-08 40+12-9 = 43, 2020-08-07 40+25-19 = 46,
    # 2020-11-06 40+39-29 = 50, then the 2020 10-K: 52
    result = computed_interest(monkeypatch, tag_change_reports(main, successor), [main, successor])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])
    assert_cell(result, "AAA", successor, [NAN, NAN, NAN, NAN, 52.0, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
@pytest.mark.parametrize("requested", [False, True])
def test_main_series_is_unchanged_without_successor_facts(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str, requested: bool
) -> None:
    reports = [fact for fact in tag_change_reports(main, successor) if fact["fact_name"] == main]
    facts = [main, successor] if requested else [main]
    result = computed_interest(monkeypatch, reports, facts)
    assert_cell(result, "AAA", main, [40.0, NAN, NAN, NAN, NAN, 0.0])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
def test_main_series_takes_the_successor_facts_without_the_successor_requested(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str
) -> None:
    result = computed_interest(monkeypatch, tag_change_reports(main, successor), [main])
    assert_cell(result, "AAA", main, [40.0, 43.0, 46.0, 50.0, 52.0, NAN])


@pytest.mark.parametrize(("main", "successor"), INTEREST_PAIRS)
@pytest.mark.parametrize(("last_report", "known"), [("2020-05-08", 2), ("2020-11-06", 4)])
def test_successor_merge_does_not_depend_on_later_reports(
    monkeypatch: pytest.MonkeyPatch, main: str, successor: str, last_report: str, known: int
) -> None:
    reports = [
        *tag_change_reports(main, successor),
        interest(main, "2020", 52.0, "8-K", "2021-03-01"),
    ]
    earlier = [fact for fact in reports if fact["report_date"] <= last_report]
    full = computed_interest(monkeypatch, reports, [main, successor])
    prefix = computed_interest(monkeypatch, earlier, [main, successor])
    for field in (main, successor):
        np.testing.assert_array_equal(
            np.array(cell(full, "AAA", field)[:known]),
            np.array(cell(prefix, "AAA", field)[:known]),
        )


@pytest.mark.parametrize(
    ("indicator", "main", "successor", "loaded"),
    [
        (
            "interest_expense",
            IE,
            IENO,
            [
                "us-gaap:InvestmentIncomeInterest",
                IE,
                IENO,
                IEN,
                IENNO,
                *sf._INTEREST_EXPENSE_FACTS[1:],
                TOTAL_ASSETS,
            ],
        ),
        (
            "interest_income_expense_net",
            IEN,
            IENNO,
            [
                "us-gaap:InvestmentIncomeInterest",
                IE,
                IENO,
                IEN,
                IENNO,
                *sf._INTEREST_EXPENSE_FACTS[1:],
                TOTAL_ASSETS,
            ],
        ),
    ],
)
def test_interest_indicators_request_the_successor_and_continue_through_the_tag_change(
    monkeypatch: pytest.MonkeyPatch, indicator: str, main: str, successor: str, loaded: list[str]
) -> None:
    requested: list[list[str]] = []

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        requested.append(fact_names)
        yield ("c1", tag_change_reports(main, successor))

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [])
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    result = sf.load_indicators_for(make_market(INTEREST_TIMES, ["AAA"]), [indicator])
    assert [sorted(names) for names in requested] == [sorted({*loaded, *sf._REPORT_DAY_FACTS})]
    assert_cell(result, "AAA", indicator, [40.0, 43.0, 46.0, 50.0, 52.0, 52.0])


def test_interest_fact_group_lists_each_successor_after_its_main_tag() -> None:
    assert sf.FACT_GROUPS["interest"] == ["us-gaap:InvestmentIncomeInterest", IE, IENO, IEN, IENNO]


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
    calls = patch_computed_facts(
        monkeypatch, [*facts, sf.SHARES_PERIOD_FIELD, *sf._GAP_FIELDS.values()], 5.0
    )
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
        monkeypatch,
        list(dict.fromkeys([*facts, sf.SHARES_PERIOD_FIELD, *sf._GAP_FIELDS.values()])),
        5.0,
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
    computed = computed_tags(market, ["market_capitalization"])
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


# Annual series: facts without segment of the latest year; LTM takes them from 10-K and 10-K/A


FY2019 = ["2019-01-01", "2019-12-31"]
FY2020 = ["2020-01-01", "2020-12-31"]
FY2021 = ["2021-01-01", "2021-12-31"]


def test_annual_series_skips_segment_and_forecast_facts_and_takes_the_latest_year() -> None:
    facts = [
        sec_fact(FACT_X, FY2021, 365, 3100.0, "10-K", "2021-02-20", segment="forecast"),
        sec_fact(FACT_X, FY2019, 364, 5.0, "10-K", "2021-02-20", segment="S1"),
        sec_fact(FACT_X, FY2019, 364, 1.0, "10-K", "2021-02-20"),
        sec_fact(FACT_X, FY2020, 365, 24879.0, "10-K", "2021-02-20"),
        sec_fact(FACT_X, FY2020, 365, -4220.0, "10-K", "2021-02-20", segment="S2"),
    ]
    assert period_builder("af").build_series_dict(facts) == {"2021-02-20": 24879.0}


def test_annual_series_has_no_point_for_a_10q_with_segment_year_facts_only() -> None:
    facts = [
        sec_fact(FACT_X, FY2020, 365, 24879.0, "10-K", "2021-02-20"),
        sec_fact(FACT_X, ["2021-01-01", "2021-03-31"], 89, 3669.0, "10-Q", "2021-04-30"),
        sec_fact(FACT_X, FY2020, 365, -4220.0, "10-Q", "2021-04-30", segment="S1"),
        sec_fact(FACT_X, FY2021, 365, 7.0, "10-Q", "2021-04-30", segment="S2"),
    ]
    assert period_builder("af").build_series_dict(facts) == {"2021-02-20": 24879.0}


QUARTER_REPORTS = [
    (["2020-01-01", "2020-03-31"], 1.0, "2020-05-01"),
    (["2020-04-01", "2020-06-30"], 2.0, "2020-08-01"),
    (["2020-07-01", "2020-09-30"], 4.0, "2020-11-01"),
    (["2020-10-01", "2020-12-31"], 8.0, "2021-02-01"),
]


def eight_k_facts() -> list[SecFact]:
    quarters = [
        sec_fact(FACT_X, period, 91, value, "10-Q", day, f"q{day}")
        for period, value, day in QUARTER_REPORTS
    ]
    return [
        *quarters,
        sec_fact(FACT_X, FY2020, 365, 999.0, "8-K", "2021-02-01", "k1"),
        sec_fact(FACT_X, ["2018-01-01", "2018-12-31"], 364, 777.0, "8-K", "2019-02-10", "k2"),
    ]


def test_annual_value_of_an_8k_reaches_the_annual_series_but_not_the_ltm() -> None:
    ltm_expected: SeriesDict = {"2021-02-01": 15.0, tail_key("2021-02-01"): 0}
    af_expected: SeriesDict = {"2021-02-01": 999.0, "2019-02-10": 777.0}
    assert period_builder("ltm").build_series_dict(eight_k_facts()) == ltm_expected
    assert period_builder("af").build_series_dict(eight_k_facts()) == af_expected
    builders: list[IndicatorBuilder] = [
        PeriodIndicatorBuilder("x_ltm", [FACT_X], True, "ltm"),
        PeriodIndicatorBuilder("x_af", [FACT_X], True, "af"),
    ]
    shared = si._build_cik_indicators(builders, eight_k_facts())
    assert shared == {"x_ltm": ltm_expected, "x_af": af_expected}


def ten_k_facts(report_type: str) -> list[SecFact]:
    return [
        sec_fact(FACT_X, ["2020-01-01", "2020-03-31"], 90, 10.0, "10-Q", "2020-05-01", "q1"),
        sec_fact(FACT_X, ["2020-04-01", "2020-06-30"], 90, 20.0, "10-Q", "2020-08-01", "q2"),
        sec_fact(FACT_X, ["2020-07-01", "2020-09-30"], 91, 30.0, "10-Q", "2020-11-01", "q3"),
        sec_fact(FACT_X, ["2020-10-01", "2020-12-31"], 91, 41.0, report_type, "2021-02-15", "k"),
        sec_fact(FACT_X, FY2020, 365, 100.0, report_type, "2021-02-15", "k"),
        sec_fact(FACT_X, FY2021, 365, 130.0, report_type, "2021-02-15", "k", segment="forecast"),
    ]


@pytest.mark.parametrize("report_type", ["10-K", "10-K/A"])
def test_ltm_on_the_day_of_a_10k_is_the_reported_year_not_the_quarter_sum(report_type: str) -> None:
    expected: SeriesDict = {"2021-02-15": 100.0, tail_key("2021-02-15"): 0}
    assert period_builder("ltm").build_series_dict(ten_k_facts(report_type)) == expected
    shared = si._build_cik_indicators([period_builder("ltm")], ten_k_facts(report_type))
    assert shared == {"x": expected}


def test_custom_ltm_strategy_gets_annual_values_of_10k_reports_only() -> None:
    seen: list[SeriesDict] = []

    def strategy(points: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
        seen.append(dict(annual))
        return []

    facts = [
        *ten_k_facts("10-K"),
        sec_fact(FACT_X, FY2019, 364, 90.0, "10-K/A", "2020-03-01", "ka"),
        sec_fact(FACT_X, FY2020, 365, 101.0, "8-K", "2021-01-20", "e"),
        sec_fact(FACT_X, ["2019-10-01", "2020-09-30"], 365, 95.0, "10-Q", "2020-11-01", "q3"),
    ]
    PeriodIndicatorBuilder("x", [FACT_X], True, "ltm", strategy).build_series_dict(facts)
    assert seen == [{"2021-02-15": 100.0, "2020-03-01": 90.0}]
    assert period_builder("af").build_series_dict(facts) == {
        "2021-02-15": 100.0,
        "2021-01-20": 101.0,
        "2020-11-01": 95.0,
        "2020-03-01": 90.0,
    }


# Amortization: duplicate facts of one period in a report


def dep_in(period: list[str], value: float, report_type: str, report_date: str) -> SecFact:
    length = (dt.date.fromisoformat(period[1]) - dt.date.fromisoformat(period[0])).days
    return dep(period, length, value, report_type, report_date)


Q1_2019 = ["2019-01-01", "2019-03-31"]
Q1_2020 = ["2020-01-01", "2020-03-31"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ((2513.0, 2500.0), 2513.0),
        ((11000000000.0, 11234000000.0), 11234000000.0),
        ((8100.0, 8200.0), None),
    ],
    ids=["exact_and_rounded", "float_values", "equal_precision_takes_the_last"],
)
def test_amortization_year_duplicates_keep_the_most_precise_value(
    values: tuple[float, float], expected: float | None, reverse: bool
) -> None:
    ordered = values[::-1] if reverse else values
    facts = [dep_in(FY2019, value, "10-K", "2020-02-20") for value in ordered]
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert result == {"2020-02-20": ordered[-1] if expected is None else expected}


@pytest.mark.parametrize("reverse", [False, True])
def test_amortization_previous_period_duplicates_keep_the_most_precise_value(
    reverse: bool,
) -> None:
    previous = [2987.0, 3000.0][::-1] if reverse else [2987.0, 3000.0]
    facts = [
        dep_in(FY2019, 100000.0, "10-K", "2020-02-20"),
        *[dep_in(Q1_2019, value, "10-Q", "2020-05-10") for value in previous],
        dep_in(Q1_2020, 8123.0, "10-Q", "2020-05-10"),
    ]
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert result == {"2020-02-20": 100000.0, "2020-05-10": 100000.0 + 8123.0 - 2987.0}


@pytest.mark.parametrize("reverse", [False, True])
def test_amortization_current_quarter_duplicate_does_not_become_the_previous_period(
    reverse: bool,
) -> None:
    current = [7795.0, 7800.0][::-1] if reverse else [7795.0, 7800.0]
    facts = [
        dep_in(FY2019, 100000.0, "10-K", "2020-02-20"),
        dep_in(Q1_2019, 6123.0, "10-Q", "2020-05-10"),
        *[dep_in(Q1_2020, value, "10-Q", "2020-05-10") for value in current],
    ]
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert result == {"2020-02-20": 100000.0, "2020-05-10": 100000.0 + 7795.0 - 6123.0}


def test_amortization_duplicates_of_the_only_quarter_count_as_one_quarter() -> None:
    facts = year_then(
        dep_in(Q1_2020, 7795.0, "10-Q", "2020-05-10"),
        dep_in(Q1_2020, 7800.0, "10-Q", "2020-05-10"),
    )
    result = IndicatorUtils.get_ltm_amortization(DEP, facts)
    assert result == {"2020-02-20": 100.0, "2020-05-10": 7795.0}


# gap zero: IndicatorUtils.gap_zero_days and the "<tag>:gap" fields of secgov_fundamental

IBT = (
    "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
    "MinorityInterestAndIncomeLossFromEquityMethodInvestments"
)
EQUITY_FULL = "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
EQUITY = "us-gaap:StockholdersEquity"
LIABILITIES = "us-gaap:Liabilities"
TOTAL = "us-gaap:LiabilitiesAndStockholdersEquity"
EPS_DILUTED = "us-gaap:EarningsPerShareDiluted"
IBT_EX = (
    "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxes"
    "ExtraordinaryItemsNoncontrollingInterest"
)
INCOME_TAX = "us-gaap:IncomeTaxExpenseBenefit"
PROFIT_LOSS = "us-gaap:ProfitLoss"
NET_INCOME_COMMON = "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic"
MINORITY_INCOME = "us-gaap:NetIncomeLossAttributableToNoncontrollingInterest"
GAP_TAGS = (
    IBT,
    IBT_EX,
    NET_INCOME,
    INCOME_TAX,
    EQUITY_FULL,
    EQUITY,
    EPS_DILUTED,
    LIABILITIES,
    TOTAL,
    IEN,
)
GAP_FIELDS = {tag: f"{tag}:gap" for tag in GAP_TAGS}


def instant_series(points: list[tuple[int, float]]) -> SeriesDict:
    facts = [
        sec_fact(FACT_X, iso(days - 30), None, value, "10-Q", iso(days), f"r{days}")
        for days, value in points
    ]
    return InstantIndicatorBuilder("x", [FACT_X], True).build_series_dict(facts)


def test_gap_zero_days_of_a_series_without_gap_zeros_are_empty() -> None:
    assert IndicatorUtils.gap_zero_days({}) == set()
    assert IndicatorUtils.gap_zero_days({iso(0): 5.0, iso(100): 0.0, iso(479): 0.0}) == set()


def test_gap_zero_days_are_the_zeros_of_a_gap_and_of_the_end_of_the_series() -> None:
    series = instant_series([(0, 1.0), (500, 2.0), (600, 0.0)])
    assert series == {iso(0): 1.0, iso(380): 0, iso(500): 2.0, iso(600): 0.0, iso(980): 0}
    assert IndicatorUtils.gap_zero_days(series) == {iso(380), iso(980)}


def test_gap_zero_days_of_a_gap_of_exactly_380_days_follow_the_value_the_series_keeps() -> None:
    filled = IndicatorUtils.build_ltm_with_remove_gaps([], {iso(0): 5.0, iso(380): 7.0})
    ltm_series = si._ltm_series(filled)
    assert ltm_series == {iso(0): 5.0, iso(380): 0, iso(760): 0}
    assert IndicatorUtils.gap_zero_days(ltm_series) == {iso(380), iso(760)}
    instant = instant_series([(0, 5.0), (380, 7.0)])
    assert instant == {iso(0): 5.0, iso(380): 7.0, iso(760): 0}
    assert IndicatorUtils.gap_zero_days(instant) == {iso(760)}


GAP_INPUT_FIELDS = sorted(
    {fact for spec in sf.GLOBAL_INDICATORS.values() for fact in sf._indicator_tags(spec)}
    | set(sf._GAP_FIELDS.values())
)


def builder_input(columns: dict[str, list[float]]) -> xr.DataArray:
    size = len(next(iter(columns.values())))
    data = np.full((size, len(GAP_INPUT_FIELDS)), np.nan)
    for name, column in columns.items():
        data[:, GAP_INPUT_FIELDS.index(name)] = column
    return xr.DataArray(
        data,
        dims=("time", "field"),
        coords={"time": pd.date_range("2020-01-01", periods=size), "field": GAP_INPUT_FIELDS},
    )


def fallback_columns(tag: str, fallback: list[float]) -> dict[str, list[float]]:
    if tag == IBT:
        return {NET_INCOME: fallback, "us-gaap:IncomeTaxExpenseBenefit": [0.0] * len(fallback)}
    if tag == EQUITY_FULL:
        return {EQUITY: fallback}
    if tag == EPS_DILUTED:
        return {"us-gaap:EarningsPerShare": fallback}
    return {TOTAL: [value + 30.0 for value in fallback], EQUITY: [30.0] * len(fallback)}


@pytest.mark.parametrize(
    ("tag", "build"),
    [
        (IBT, sf.build_income_before_taxes),
        (EQUITY_FULL, sf.build_equity),
        (EPS_DILUTED, sf.build_eps),
        (LIABILITIES, sf.build_liabilities),
    ],
)
def test_builders_take_the_fallback_on_the_gap_zero_of_the_first_candidate(
    tag: str, build: Callable[[xr.DataArray], xr.DataArray]
) -> None:
    # gap zero with a fallback, gap zero without one, the tag back, a reported zero
    f = builder_input(
        {
            tag: [50.0, 0.0, 0.0, 60.0, 0.0, NAN],
            GAP_FIELDS[tag]: [0.0, 1.0, 1.0, 0.0, 0.0, NAN],
            **fallback_columns(tag, [14.0, 22.0, NAN, 33.0, 44.0, 55.0]),
        }
    )
    np.testing.assert_array_equal(build(f).values, [50.0, 22.0, 0.0, 60.0, 0.0, 55.0])


def gap_reports() -> list[SecFact]:
    def report(name: str, value: float, report_date: str) -> SecFact:
        period = (dt.date.fromisoformat(report_date) - dt.timedelta(days=31)).isoformat()
        return sec_fact(name, period, None, value, "10-Q", report_date, report_date)

    days = ["2019-01-31", "2019-07-31", "2020-01-31", "2020-07-31"]
    return [
        report(LIABILITIES, 10.0, "2019-01-31"),
        *[report(TOTAL, 100.0 + 10 * i, day) for i, day in enumerate(days)],
        *[report(EQUITY, 30.0, day) for day in days],
    ]


GAP_TIMES = ["2019-02-01", "2019-08-01", "2020-02-03", "2020-02-18", "2020-08-03"]


def test_computed_facts_mark_the_gap_zero_of_a_first_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", gap_reports())])
    result = computed_tags(make_market(GAP_TIMES, ["AAA"]), ["liabilities"])
    assert list(result.field.values) == [
        LIABILITIES,
        TOTAL,
        EQUITY_FULL,
        EQUITY,
        f"{LIABILITIES}:gap",
        f"{TOTAL}:gap",
        f"{EQUITY_FULL}:gap",
        f"{EQUITY}:gap",
    ]
    assert_cell(result, "AAA", LIABILITIES, [10.0, NAN, NAN, 0.0, NAN])
    assert_cell(result, "AAA", f"{LIABILITIES}:gap", [0.0, NAN, NAN, 1.0, NAN])
    # the full equity is a gap zero on the days of the StockholdersEquity reports without it
    assert_cell(result, "AAA", EQUITY_FULL, [0.0, 0.0, 0.0, NAN, 0.0])
    assert_cell(result, "AAA", f"{EQUITY_FULL}:gap", [1.0, 1.0, 1.0, NAN, 1.0])


def test_indicator_after_the_gap_zero_of_the_first_candidate_is_the_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", gap_reports())])
    result = sf.load_indicators_for(make_market(GAP_TIMES, ["AAA"]), ["liabilities"])
    assert_cell(result, "AAA", "liabilities", [10.0, 10.0, 10.0, 90.0, 100.0])


def test_gap_field_is_nan_on_a_report_without_value_after_the_gap_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Liabilities: 10 on 2019-01-31, gap zero 380 days later (2020-02-15), no value on 2020-07-31;
    # the gap field there is NaN, so the gap zero is carried on and the fallback 130 - 30 is taken
    reports = [
        *gap_reports(),
        sec_fact(LIABILITIES, "2020-06-30", None, None, "10-Q", "2020-07-31", "2020-07-31"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(GAP_TIMES, ["AAA"])
    facts = computed_tags(market, ["liabilities"])
    assert_cell(facts, "AAA", LIABILITIES, [10.0, NAN, NAN, 0.0, NAN])
    assert_cell(facts, "AAA", f"{LIABILITIES}:gap", [0.0, NAN, NAN, 1.0, NAN])
    result = sf.load_indicators_for(market, ["liabilities"])
    assert_cell(result, "AAA", "liabilities", [10.0, 10.0, 10.0, 90.0, 100.0])


def test_gap_field_of_an_own_strategy_without_gap_zeros_is_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        *gap_reports()[:1],
        sec_fact(LIABILITIES, "2020-01-31", None, 0.0, "10-Q", "2020-02-18", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])

    def strategy(points: list[Point]) -> list[Point]:
        return sorted(points, key=lambda point: point[1])

    result = sf.get_computed_facts(
        make_market(GAP_TIMES, ["AAA"]),
        ["ind"],
        "ltm",
        identity_builder([LIABILITIES, f"{LIABILITIES}:gap"]),
        build_instant_strategy=strategy,
    )
    assert_cell(result, "AAA", LIABILITIES, [10.0, NAN, NAN, 0.0, NAN])
    assert_cell(result, "AAA", f"{LIABILITIES}:gap", [0.0, NAN, NAN, 0.0, NAN])


# end of a series at a 10-K without the tag; income before taxes; EBITDA; net interest

INTEREST_INCOME = "us-gaap:InvestmentIncomeInterest"
OPERATING_INCOME = "us-gaap:OperatingIncomeLoss"
DA_NET = "us-gaap:DepreciationAmortizationAndAccretionNet"
NONOPERATING = "us-gaap:NonoperatingIncomeExpense"
EXTINGUISHMENT = "us-gaap:GainsLossesOnExtinguishmentOfDebt"


def year_fact(
    name: str, year_end: str, value: float, report_type: str, report_date: str, report_id: str
) -> SecFact:
    end = dt.date.fromisoformat(year_end)
    period = [(end - dt.timedelta(days=364)).isoformat(), year_end]
    return sec_fact(name, period, 364, value, report_type, report_date, report_id)


def assets_fact(report_type: str, report_date: str, report_id: str) -> SecFact:
    # the balance sheet of the last quarter end before the report day
    day = dt.date.fromisoformat(report_date)
    end = dt.date(day.year, (day.month - 1) // 3 * 3 + 1, 1) - dt.timedelta(days=1)
    return sec_fact(TOTAL_ASSETS, end.isoformat(), None, 100.0, report_type, report_date, report_id)


def test_ltm_series_of_an_ending_tag_ends_at_the_first_10k_with_the_assets_and_without_the_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 10-K r1 has both tags; 10-K r2 has no assets fact, 10-Q q1 is not a 10-K, 10-K r3 has no IBT
    reports = [
        year_fact(IBT, "2018-12-31", 40.0, "10-K", "2019-02-20", "r1"),
        year_fact(NET_INCOME, "2018-12-31", 30.0, "10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2019-02-20", "r1"),
        year_fact(NET_INCOME, "2019-06-30", 33.0, "10-K", "2019-08-20", "r2"),
        assets_fact("10-Q", "2019-11-08", "q1"),
        year_fact(NET_INCOME, "2019-12-31", 36.0, "10-K", "2020-02-20", "r3"),
        assets_fact("10-K", "2020-02-20", "r3"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2019-03-01", "2019-08-21", "2019-11-11", "2020-02-21", "2020-03-09"]
    result = sf.get_computed_facts(
        make_market(times, ["AAA"]), ["ind"], "ltm", identity_builder([IBT, NET_INCOME, f"{IBT}:gap", f"{NET_INCOME}:gap"])
    )
    # IBT: the end zero on 2020-02-20, the gap zero 380 days after 2019-02-20 (2020-03-06)
    assert_cell(result, "AAA", IBT, [40.0, NAN, NAN, 0.0, 0.0])
    assert_cell(result, "AAA", f"{IBT}:gap", [0.0, NAN, NAN, 1.0, 1.0])
    # NetIncomeLoss is not an ending tag: no end zero although r1..r3 differ in content
    assert_cell(result, "AAA", NET_INCOME, [30.0, 33.0, NAN, 36.0, NAN])
    assert_cell(result, "AAA", f"{NET_INCOME}:gap", [0.0, 0.0, NAN, 0.0, NAN])


def test_ltm_series_of_an_ending_tag_continues_with_its_successor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        interest(IE, "2019", 40.0, "10-K", "2020-02-20"),
        assets_fact("10-K", "2020-02-20", "2020-02-20"),
        assets_fact("10-Q", "2020-05-08", "2020-05-08"),
        interest(IENO, "2020", 52.0, "10-K", "2021-02-19"),
        assets_fact("10-K", "2021-02-19", "2021-02-19"),
        assets_fact("10-K", "2022-02-18", "2022-02-18"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2021-02-22", "2022-02-22"]
    result = sf.get_computed_facts(
        make_market(times, ["AAA"]), ["ind"], "ltm", identity_builder([IE, IENO])
    )
    assert_cell(result, "AAA", IE, [40.0, NAN, 52.0, 0.0])
    assert_cell(result, "AAA", IENO, [NAN, NAN, 52.0, NAN])


def test_ltm_series_of_an_ending_tag_does_not_end_in_quarter_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        interest(IE, "2019", 40.0, "10-K", "2020-02-20"),
        interest(IE, "2019Q4", 11.0, "10-K", "2020-02-20"),
        assets_fact("10-K", "2020-02-20", "2020-02-20"),
    ]
    with_next_10k = [*reports, assets_fact("10-K", "2021-02-19", "2021-02-19")]
    market = make_market(["2020-02-21", "2021-02-22"], ["AAA"])

    def computed(facts: list[SecFact], period: str) -> list[float]:
        patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", facts)])
        result = sf.get_computed_facts(market, ["ind"], period, identity_builder([IE]))
        return cell(result, "AAA", IE)

    np.testing.assert_array_equal(computed(reports, "ltm"), [40.0, NAN])
    np.testing.assert_array_equal(computed(with_next_10k, "ltm"), [40.0, 0.0])
    np.testing.assert_array_equal(computed(with_next_10k, "qf"), computed(reports, "qf"))


def test_ltm_series_whose_last_value_is_zero_does_not_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        year_fact(IBT, "2018-12-31", 0.0, "10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.get_computed_facts(
        make_market(["2019-03-01", "2020-02-21"], ["AAA"]), ["ind"], "ltm", identity_builder([IBT, f"{IBT}:gap"])
    )
    assert_cell(result, "AAA", IBT, [0.0, NAN])
    assert_cell(result, "AAA", f"{IBT}:gap", [0.0, NAN])


def test_ltm_series_does_not_end_on_a_day_with_a_value_of_another_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        year_fact(IBT, "2018-12-31", 40.0, "10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r2"),
        year_fact(IBT, "2019-12-31", 45.0, "10-K/A", "2020-02-20", "a2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.get_computed_facts(
        make_market(["2019-03-01", "2020-02-21"], ["AAA"]), ["ind"], "ltm", identity_builder([IBT, f"{IBT}:gap"])
    )
    assert_cell(result, "AAA", IBT, [40.0, 45.0])
    assert_cell(result, "AAA", f"{IBT}:gap", [0.0, 0.0])


def test_indicators_with_ending_tags_load_the_assets_fact_for_ltm_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requested: list[list[str]] = []

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        requested.append(fact_names)
        yield from ()

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [])
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    market = make_market(TIMES, ["AAA"])
    for names, period in (
        (["income_before_taxes"], "ltm"),
        (["income_before_taxes"], "qf"),
        (["net_income"], "ltm"),
        (["assets", "income_before_income_taxes"], "ltm"),
    ):
        computed_tags(market, names, period)
    income = [IBT, NET_INCOME, INCOME_TAX, IBT_EX, PROFIT_LOSS, NET_INCOME_COMMON]
    # the main lines that give the currency of a report are loaded with every request
    assert [sorted(names) for names in requested] == [
        sorted({*income, TOTAL_ASSETS, *sf._REPORT_DAY_FACTS}),
        sorted({*income, *sf._REPORT_DAY_FACTS}),
        sorted({NET_INCOME, NET_INCOME_COMMON, PROFIT_LOSS, MINORITY_INCOME, *sf._REPORT_DAY_FACTS}),
        sorted({TOTAL_ASSETS, *income, *sf._REPORT_DAY_FACTS}),
    ]


def test_income_before_taxes_indicators_take_the_two_tags_in_their_own_order() -> None:
    # columns: both tags; only EX; MI gap zero; both gap zeros; none; only MI; nothing usable
    f = builder_input(
        {
            IBT: [10.0, NAN, 0.0, 0.0, NAN, 15.0, 0.0],
            GAP_FIELDS[IBT]: [0.0, NAN, 1.0, 1.0, NAN, 0.0, 1.0],
            IBT_EX: [20.0, 21.0, 22.0, 0.0, NAN, NAN, NAN],
            GAP_FIELDS[IBT_EX]: [0.0, 0.0, 0.0, 1.0, NAN, NAN, NAN],
            NET_INCOME: [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, NAN],
            INCOME_TAX: [2.0, 2.0, 2.0, 2.0, 2.0, 2.0, 2.0],
        }
    )
    np.testing.assert_array_equal(
        sf.build_income_before_taxes(f).values, [10.0, 21.0, 22.0, 3.0, 3.0, 15.0, 0.0]
    )
    np.testing.assert_array_equal(
        sf.build_income_before_income_taxes(f).values, [20.0, 21.0, 22.0, 3.0, 3.0, 15.0, 0.0]
    )


@pytest.mark.parametrize("tag", [IBT, IBT_EX])
@pytest.mark.parametrize("indicator", ["income_before_taxes", "income_before_income_taxes"])
def test_income_before_taxes_of_a_single_ended_tag_without_net_income_is_zero(
    monkeypatch: pytest.MonkeyPatch, tag: str, indicator: str
) -> None:
    reports = [
        year_fact(tag, "2018-12-31", 40.0, "10-K", "2019-02-20", "r1"),
        year_fact(INCOME_TAX, "2018-12-31", 5.0, "10-K", "2019-02-20", "r1"),
        assets_fact("10-K", "2019-02-20", "r1"),
        year_fact(INCOME_TAX, "2019-12-31", 6.0, "10-K", "2020-02-20", "r2"),
        assets_fact("10-K", "2020-02-20", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2019-03-01", "2019-11-11", "2020-02-21", "2020-03-09"], ["AAA"])
    result = sf.load_indicators_for(market, [indicator])
    assert_cell(result, "AAA", indicator, [40.0, 40.0, 0.0, 0.0])


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (sf.build_income_before_taxes, [0.0, 0.0, 9.0, 12.0]),
        (sf.build_income_before_income_taxes, [0.0, 0.0, 9.0, 12.0]),
    ],
)
def test_income_before_taxes_is_not_computed_from_a_gap_zero_part(
    build: Callable[[xr.DataArray], xr.DataArray], expected: list[float]
) -> None:
    # gap zero of net income; gap zero of the tax; a reported EX; parts without gap zeros
    f = builder_input(
        {
            IBT: [NAN, 0.0, 0.0, NAN],
            GAP_FIELDS[IBT]: [NAN, 1.0, 1.0, NAN],
            IBT_EX: [NAN, NAN, 9.0, NAN],
            GAP_FIELDS[IBT_EX]: [NAN, NAN, 0.0, NAN],
            NET_INCOME: [0.0, 7.0, 0.0, 7.0],
            GAP_FIELDS[NET_INCOME]: [1.0, 0.0, 1.0, 0.0],
            INCOME_TAX: [5.0, 0.0, 5.0, 5.0],
            GAP_FIELDS[INCOME_TAX]: [0.0, 1.0, 0.0, 0.0],
        }
    )
    np.testing.assert_array_equal(build(f).values, expected)


def test_equity_is_not_taken_from_a_gap_zero_fallback() -> None:
    f = builder_input(
        {
            EQUITY_FULL: [NAN, 0.0, 0.0, 40.0],
            GAP_FIELDS[EQUITY_FULL]: [NAN, 1.0, 1.0, 0.0],
            EQUITY: [0.0, 0.0, 30.0, 30.0],
            GAP_FIELDS[EQUITY]: [1.0, 1.0, 0.0, 0.0],
        }
    )
    np.testing.assert_array_equal(sf.build_equity(f).values, [0.0, 0.0, 30.0, 40.0])


def test_liabilities_are_not_computed_from_a_gap_zero_total_or_equity() -> None:
    # gap zero of the total; gap zero of the full equity; parts without gap zeros;
    # reported liabilities; gap zero of StockholdersEquity
    f = builder_input(
        {
            LIABILITIES: [NAN, 0.0, 0.0, 10.0, NAN],
            GAP_FIELDS[LIABILITIES]: [NAN, 1.0, 1.0, 0.0, NAN],
            TOTAL: [0.0, 100.0, 100.0, 100.0, 100.0],
            GAP_FIELDS[TOTAL]: [1.0, 0.0, 0.0, 0.0, 0.0],
            EQUITY_FULL: [NAN, 0.0, NAN, NAN, NAN],
            GAP_FIELDS[EQUITY_FULL]: [NAN, 1.0, NAN, NAN, NAN],
            EQUITY: [30.0, NAN, 30.0, 30.0, 0.0],
            GAP_FIELDS[EQUITY]: [0.0, NAN, 0.0, 0.0, 1.0],
        }
    )
    np.testing.assert_array_equal(sf.build_liabilities(f).values, [0.0, 0.0, 70.0, 10.0, 0.0])


def test_indicator_whose_fallback_ended_without_a_tag_value_is_zero_not_the_last_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # StockholdersEquity: 30 on 2019-01-31, its gap zero 380 days later (2020-02-15)
    reports = [sec_fact(EQUITY, "2018-12-31", None, 30.0, "10-Q", "2019-01-31", "2019-01-31")]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(GAP_TIMES, ["AAA"]), ["equity"])
    assert_cell(result, "AAA", "equity", [30.0, 30.0, 30.0, 0.0, 0.0])


def test_ebitda_use_income_before_taxes_adds_the_gross_interest_expense() -> None:
    # the expense; income less net without the expense (NaN, then 0); no net; nothing
    f = builder_input(
        {
            IBT: [100.0] * 5,
            GAP_FIELDS[IBT]: [0.0] * 5,
            DA_NET: [10.0] * 5,
            IE: [7.0, NAN, 0.0, NAN, NAN],
            IEN: [-3.0, -3.0, -3.0, 0.0, NAN],
            INTEREST_INCOME: [2.0, 2.0, NAN, 2.0, NAN],
        }
    )
    np.testing.assert_array_equal(
        sf.build_ebitda_use_income_before_taxes(f).values, [117.0, 115.0, 113.0, 110.0, 110.0]
    )


def test_ebitda_use_operating_income_adds_the_non_operating_result() -> None:
    # reported MI; EX after the gap zero of MI; NonoperatingIncomeExpense;
    # net interest plus the gain on extinguishment; nothing; MI before EX
    f = builder_input(
        {
            OPERATING_INCOME: [50.0] * 6,
            DA_NET: [10.0] * 6,
            IE: [4.0] * 6,
            IBT: [80.0, 0.0, NAN, 0.0, NAN, 80.0],
            GAP_FIELDS[IBT]: [0.0, 1.0, NAN, 1.0, NAN, 0.0],
            IBT_EX: [NAN, 70.0, NAN, NAN, NAN, 70.0],
            GAP_FIELDS[IBT_EX]: [NAN, 0.0, NAN, NAN, NAN, 0.0],
            NONOPERATING: [NAN, NAN, 12.0, NAN, NAN, NAN],
            EXTINGUISHMENT: [NAN, NAN, 5.0, 5.0, NAN, NAN],
            IEN: [NAN, NAN, -6.0, -6.0, NAN, NAN],
        }
    )
    np.testing.assert_array_equal(
        sf.build_ebitda_use_operating_income(f).values, [94.0, 84.0, 76.0, 63.0, 64.0, 94.0]
    )


def test_interest_income_expense_net_is_computed_only_where_the_net_series_ended() -> None:
    # reported; never reported; ended, with the expense; ended, zero or no expense; ended, no income
    f = builder_input(
        {
            IEN: [-5.0, NAN, 0.0, 0.0, 0.0, 0.0],
            GAP_FIELDS[IEN]: [0.0, NAN, 1.0, 1.0, 1.0, 1.0],
            IE: [8.0, 8.0, 8.0, 0.0, NAN, 8.0],
            INTEREST_INCOME: [1.0, 1.0, 1.0, 1.0, NAN, NAN],
        }
    )
    np.testing.assert_array_equal(
        sf.build_interest_income_expense_net(f).values, [-5.0, NAN, -7.0, 0.0, 0.0, -8.0]
    )


def test_net_interest_after_the_10k_without_the_net_tag_is_income_less_expense(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        interest(IEN, "2019", -5.0, "10-K", "2020-02-20"),
        interest(IE, "2019", 8.0, "10-K", "2020-02-20"),
        interest(INTEREST_INCOME, "2019", 1.0, "10-K", "2020-02-20"),
        assets_fact("10-K", "2020-02-20", "2020-02-20"),
        interest(IE, "2020", 9.0, "10-K", "2021-02-19"),
        interest(INTEREST_INCOME, "2020", 2.0, "10-K", "2021-02-19"),
        assets_fact("10-K", "2021-02-19", "2021-02-19"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2020-08-03", "2021-02-22", "2021-03-08"], ["AAA"])
    result = sf.load_indicators_for(market, ["interest_income_expense_net"])
    assert_cell(result, "AAA", "interest_income_expense_net", [-5.0, -5.0, -7.0, -7.0])


# the candidates of the indicators: LTM from the year-to-date values, freshness, siblings

REVENUES = "us-gaap:Revenues"
CONTRACT_REVENUE = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
DEBT_CURRENT = "us-gaap:LongTermDebtCurrent"
DEBT_NONCURRENT = "us-gaap:LongTermDebtNoncurrent"


def period_fact(
    name: str,
    start: str,
    end: str,
    value: float,
    report_type: str,
    report_date: str,
    segment: object = None,
) -> SecFact:
    length = (dt.date.fromisoformat(end) - dt.date.fromisoformat(start)).days
    return sec_fact(
        name, [start, end], length, value, report_type, report_date, report_date, segment
    )


def year_to_date_reports(name: str) -> list[SecFact]:
    return [
        period_fact(name, "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(name, "2020-01-01", "2020-03-31", 30.0, "10-Q", "2020-05-08"),
        period_fact(name, "2019-01-01", "2019-03-31", 20.0, "10-Q", "2020-05-08"),
        period_fact(name, "2020-04-01", "2020-06-30", 40.0, "10-Q", "2020-08-07"),
        period_fact(name, "2020-01-01", "2020-06-30", 70.0, "10-Q", "2020-08-07"),
        period_fact(name, "2019-04-01", "2019-06-30", 25.0, "10-Q", "2020-08-07"),
        period_fact(name, "2019-01-01", "2019-06-30", 50.0, "10-Q", "2020-08-07"),
        # an amendment of the first quarter: an older period, no point
        period_fact(name, "2020-01-01", "2020-03-31", 31.0, "10-Q/A", "2020-09-01"),
        period_fact(name, "2019-01-01", "2019-03-31", 20.0, "10-Q/A", "2020-09-01"),
        # no value a year before without segment: no point
        period_fact(name, "2020-01-01", "2020-09-30", 100.0, "10-Q", "2020-11-06"),
        period_fact(name, "2019-01-01", "2019-09-30", 75.0, "10-Q", "2020-11-06", "x"),
    ]


def test_ltm_from_year_to_date_is_the_year_before_plus_the_change_of_the_year_to_date() -> None:
    series = IndicatorUtils.get_ltm_from_year_to_date(year_to_date_reports(CONTRACT_REVENUE))
    assert_series(
        series,
        {
            "2020-02-20": 100.0,
            "2020-05-08": 110.0,
            "2020-08-07": 120.0,
            tail_key("2020-08-07"): 0,
        },
    )


def fiscal_year_change_reports(name: str) -> list[SecFact]:
    """Calendar years to 2020, the 10-KT of the transition period January-September 2021 (with
    its last quarter too), then the fiscal years from October."""
    return [
        period_fact(name, "2020-01-01", "2020-12-31", 100.0, "10-K", "2021-02-26"),
        period_fact(name, "2021-01-01", "2021-09-30", 79.0, "10-KT", "2021-11-30"),
        period_fact(name, "2021-07-01", "2021-09-30", 25.0, "10-KT", "2021-11-30"),
        period_fact(name, "2020-01-01", "2020-09-30", 75.0, "10-KT", "2021-11-30"),
        period_fact(name, "2020-01-01", "2020-12-31", 100.0, "10-KT", "2021-11-30"),
        period_fact(name, "2021-10-01", "2021-12-31", 20.0, "10-Q", "2022-02-08"),
        period_fact(name, "2020-10-01", "2020-12-31", 28.0, "10-Q", "2022-02-08"),
        period_fact(name, "2021-10-01", "2022-03-31", 40.0, "10-Q", "2022-05-10"),
        period_fact(name, "2020-10-01", "2021-03-31", 104.0, "10-Q", "2022-05-10"),
        period_fact(name, "2021-10-01", "2022-09-30", 60.0, "10-K", "2022-11-29"),
    ]


def test_ltm_from_year_to_date_goes_on_through_a_change_of_the_fiscal_year() -> None:
    # the 10-KT as a 10-Q: 100 + 79 - 75; the first 10-Q of the new fiscal year: the year to
    # 2021-09-30 is the transition period (the longest period of the 10-KT, not its quarter)
    # plus October-December 2020 (79 + 28), the LTM is 107 + 20 - 28 = 79 + 20; the next 10-Q
    # takes the same year
    series = IndicatorUtils.get_ltm_from_year_to_date(fiscal_year_change_reports(REVENUES))
    assert_series(
        series,
        {
            "2021-02-26": 100.0,
            "2021-11-30": 104.0,
            "2022-02-08": 99.0,
            "2022-05-10": 43.0,
            "2022-11-29": 60.0,
            tail_key("2022-11-29"): 0,
        },
    )


def test_ltm_from_year_to_date_takes_no_transition_period_from_a_10q() -> None:
    reports = [
        {**fact, "report_type": "10-Q"} if fact["report_type"] == "10-KT" else fact
        for fact in fiscal_year_change_reports(REVENUES)
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports, fill_gaps=False)
    assert series == {"2021-02-26": 100.0, "2021-11-30": 104.0, "2022-11-29": 60.0}


def test_ltm_from_year_to_date_keeps_the_year_of_its_own_of_a_transition_period() -> None:
    # the year to 2021-09-30 of the 10-Q (110), not 79 + 28: 110 + 20 - 28, 110 + 40 - 104
    reports = [
        *fiscal_year_change_reports(REVENUES),
        period_fact(REVENUES, "2020-10-01", "2021-09-30", 110.0, "10-Q", "2022-02-08"),
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports, fill_gaps=False)
    assert series["2022-02-08"] == 102.0 and series["2022-05-10"] == 46.0


def test_ltm_from_year_to_date_needs_lengths_that_make_a_year_for_a_transition_year() -> None:
    # July-December 2020 with the transition period is no year
    reports = [
        *(f for f in fiscal_year_change_reports(REVENUES) if f["report_date"] != "2022-02-08"),
        period_fact(REVENUES, "2020-07-01", "2020-12-31", 50.0, "10-Q", "2022-05-10"),
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports, fill_gaps=False)
    assert series == {"2021-02-26": 100.0, "2021-11-30": 104.0, "2022-11-29": 60.0}


def test_ltm_from_year_to_date_takes_a_transition_period_of_a_year_as_a_year() -> None:
    reports = [
        period_fact(REVENUES, "2019-01-01", "2019-12-31", 90.0, "10-K", "2020-02-26"),
        period_fact(REVENUES, "2020-01-01", "2020-12-27", 100.0, "10-KT", "2021-02-26"),
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports, fill_gaps=False)
    assert series == {"2020-02-26": 90.0, "2021-02-26": 100.0}


def test_ltm_from_year_to_date_needs_the_year_before() -> None:
    reports = year_to_date_reports(CONTRACT_REVENUE)[1:3]
    assert IndicatorUtils.get_ltm_from_year_to_date(reports) == {}


def test_ltm_of_a_new_candidate_is_built_from_the_year_to_date_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = year_to_date_reports(CONTRACT_REVENUE)
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["total_revenue"])
    assert_cell(result, "AAA", CONTRACT_REVENUE, [100.0, 110.0, 120.0, NAN, NAN])


def test_quarters_of_a_new_candidate_do_not_sum_the_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        period_fact(name, "2020-01-01", "2020-03-31", value, "10-Q", "2020-05-08", segment)
        for name in (REVENUES, CONTRACT_REVENUE)
        for value, segment in ((30.0, "a"), (40.0, "b"))
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = computed_tags(make_market(["2020-05-11"], ["AAA"]), ["total_revenue"], "qf")
    assert_cell(result, "AAA", REVENUES, [70.0])
    assert_cell(result, "AAA", CONTRACT_REVENUE, [NAN])


def segment_only_reports(tag: str) -> list[SecFact]:
    """The year-to-date reports with every fact in two equal halves of segments."""
    return [
        {**fact, "value": fact["value"] / 2, "segment": segment}
        for fact in year_to_date_reports(tag)
        for segment in ("a", "b")
    ]


@pytest.mark.parametrize(
    ("indicator", "tag"),
    [
        ("total_revenue", REVENUES),
        ("net_income", NET_INCOME),
        ("interest_expense", IE),
        ("depreciation_and_amortization", DEP),
        ("depreciation_and_amortization", "us-gaap:DepreciationAndAmortization"),
    ],
)
@pytest.mark.parametrize("period", ["ltm", "qf"])
def test_tag_with_segment_facts_only_is_built_as_before_from_the_sums_of_the_segments(
    monkeypatch: pytest.MonkeyPatch, indicator: str, tag: str, period: str
) -> None:
    # the old way: the amortization strategy for the amortization, else the period builder,
    # both with the sums of the segments; each day of the axis follows a report day
    reports = segment_only_reports(tag)
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    report_days = ["2020-02-20", "2020-05-08", "2020-08-07", "2020-09-01", "2020-11-06"]
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), [indicator], period)
    if tag in sf.GLOBAL_CUSTOM_LTM_US_GAAPS:
        expected = IndicatorUtils.get_ltm_amortization(tag, segment_only_reports(tag))
    else:
        builder = PeriodIndicatorBuilder(
            tag, [tag], True, period, IndicatorUtils.build_ltm_with_remove_gaps
        )
        expected = builder.build_series_dict(
            IndicatorUtils.get_filtered(segment_only_reports(tag), [tag])
        )
    values = [expected.get(day, NAN) for day in report_days]
    assert not all(is_nan(value) for value in values)
    assert_cell(result, "AAA", tag, values)


@pytest.mark.parametrize(("period", "year"), [("ltm", 90.0), ("qf", 22.5)])
def test_tag_with_one_fact_without_segment_is_built_from_the_facts_without_segment(
    monkeypatch: pytest.MonkeyPatch, period: str, year: float
) -> None:
    # the 10-K of 2020-02-20 has its segments (100) and a fact without segment (90): the whole
    # series from the facts without segment (qf: the year a quarter), the reports with segments
    # alone give no point
    reports = [
        *segment_only_reports(REVENUES),
        period_fact(REVENUES, "2019-01-01", "2019-12-31", 90.0, "10-K", "2020-02-20"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["total_revenue"], period)
    assert_cell(result, "AAA", REVENUES, [year, NAN, NAN, NAN, NAN])


def test_tag_whose_facts_without_segment_give_no_point_is_built_as_before(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # a 10-Q fact without segment and no year before: no point from the year-to-date values,
    # so the whole series is built as the quarters with the sums of the segments
    def reports() -> list[SecFact]:
        return [
            *segment_only_reports(REVENUES),
            period_fact(REVENUES, "2020-07-01", "2020-09-30", 7.0, "10-Q", "2020-11-06"),
        ]

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports())])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["total_revenue"])
    builder = PeriodIndicatorBuilder(
        REVENUES, [REVENUES], True, "ltm", IndicatorUtils.build_ltm_with_remove_gaps
    )
    expected = builder.build_series_dict(IndicatorUtils.get_filtered(reports(), [REVENUES]))
    report_days = ["2020-02-20", "2020-05-08", "2020-08-07", "2020-09-01", "2020-11-06"]
    values = [expected.get(day, NAN) for day in report_days]
    assert not all(is_nan(value) for value in values)
    assert_cell(result, "AAA", REVENUES, values)


def axis_segment(axis: str, member: str) -> list[dict[str, str]]:
    return [{"type": "explicit", "dimension": axis, "value": member}]


SEGMENT_SHAPES = {
    # each segment fact is the half of the total
    "one axis": [axis_segment("us-gaap:StatementBusinessSegmentsAxis", m) for m in ("x:A", "x:B")],
    "two axes": [
        axis_segment("us-gaap:StatementBusinessSegmentsAxis", "x:A"),
        axis_segment("us-gaap:StatementBusinessSegmentsAxis", "x:B"),
        axis_segment("us-gaap:StatementGeographicalAxis", "x:North"),
        axis_segment("us-gaap:StatementGeographicalAxis", "x:South"),
    ],
    "a member twice": [axis_segment("us-gaap:StatementBusinessSegmentsAxis", "x:A")] * 2,
}


@pytest.mark.parametrize("shape", sorted(SEGMENT_SHAPES))
def test_report_with_a_tag_in_segments_alone_gives_no_sums_of_the_segments(
    monkeypatch: pytest.MonkeyPatch, shape: str
) -> None:
    # segments of one axis, of two axes, a member twice; then the amendment gives its point (111)
    reports = [
        *(
            {**fact, "value": fact["value"] / 2, "segment": segment}
            for fact in year_to_date_reports(REVENUES)
            if fact["report_date"] == "2020-08-07"
            for segment in SEGMENT_SHAPES[shape]
        ),
        *(f for f in year_to_date_reports(REVENUES) if f["report_date"] != "2020-08-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["total_revenue"])
    assert_cell(result, "AAA", REVENUES, [100.0, 110.0, NAN, 111.0, NAN])


def test_report_with_the_tag_and_its_successor_in_segments_alone_gives_no_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    successor = sf._SUCCESSOR_FACTS[IE]
    halves = [
        {**fact, "fact_name": name, "value": fact["value"] / 2, "segment": segment}
        for fact in year_to_date_reports(IE)
        if fact["report_date"] == "2020-08-07"
        for name in (IE, successor)
        for segment in SEGMENT_SHAPES["one axis"]
    ]
    reports = [
        *(f for f in year_to_date_reports(IE) if f["report_date"] != "2020-08-07"),
        *halves,
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["interest_expense"])
    assert_cell(result, "AAA", IE, [100.0, 110.0, NAN, 111.0, NAN])


@pytest.mark.parametrize("successor_in_segments", [True, False])
def test_tag_in_segments_alone_takes_the_successor_facts_without_segment_alone(
    monkeypatch: pytest.MonkeyPatch, successor_in_segments: bool
) -> None:
    # the segments of the successor are not added to those of the tag
    successor = sf._SUCCESSOR_FACTS[IE]
    if successor_in_segments:
        successor_facts = [{**fact, "fact_name": successor} for fact in segment_only_reports(IE)]
    else:
        successor_facts = year_to_date_reports(successor)
    reports = [*segment_only_reports(IE), *successor_facts]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["interest_expense"])
    if successor_in_segments:
        # as the tag alone in segments: the quarters with the sums of its segments, not twice them
        expected = [NAN, NAN, NAN, 126.0, 101.0]
    else:
        # the successor facts without segment: the year-to-date values
        expected = [100.0, 110.0, 120.0, NAN, NAN]
    assert_cell(result, "AAA", IE, expected)


def test_tag_whose_reports_give_no_point_is_built_as_before_from_the_sums_of_the_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # quarters in segments alone, no year: no point from the year-to-date values, so the whole
    # series is built as the quarters with the sums of the segments
    def quarters() -> list[SecFact]:
        return [
            {**period_fact(REVENUES, start, end, value, "10-Q", day), "segment": segment}
            for start, end, value, day in (
                ("2020-01-01", "2020-03-31", 10.0, "2020-05-08"),
                ("2020-04-01", "2020-06-30", 20.0, "2020-08-07"),
                ("2020-07-01", "2020-09-30", 30.0, "2020-11-06"),
                ("2020-10-01", "2020-12-31", 40.0, "2021-02-05"),
            )
            for segment in ("a", "b")
        ]

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", quarters())])
    times = ["2020-05-11", "2020-08-10", "2020-11-09", "2021-02-08"]
    result = computed_tags(make_market(times, ["AAA"]), ["total_revenue"])
    builder = PeriodIndicatorBuilder(
        REVENUES, [REVENUES], True, "ltm", IndicatorUtils.build_ltm_with_remove_gaps
    )
    expected = builder.build_series_dict(IndicatorUtils.get_filtered(quarters(), [REVENUES]))
    report_days = ["2020-05-08", "2020-08-07", "2020-11-06", "2021-02-05"]
    values = [expected.get(day, NAN) for day in report_days]
    assert all(is_nan(value) for value in values[:-1]) and values[-1] == 200.0
    assert_cell(result, "AAA", REVENUES, values)


def test_income_before_taxes_in_segments_alone_is_the_sibling_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the amendment of the first quarter is then not older than the last period taken
    reports = [
        *(
            {**fact, "value": fact["value"] / 2, "segment": segment}
            if fact["report_date"] == "2020-08-07"
            else fact
            for fact in year_to_date_reports(IBT)
            for segment in (("a", "b") if fact["report_date"] == "2020-08-07" else (None,))
        ),
        period_fact(IBT_EX, "2020-01-01", "2020-06-30", 70.0, "10-Q", "2020-08-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["income_before_taxes"])
    assert_cell(result, "AAA", IBT, [100.0, 110.0, 0.0, 111.0, NAN])


@pytest.mark.parametrize("period", ["ltm", "qf"])
def test_tax_gives_the_income_before_taxes_no_zero_before_its_first_value(
    monkeypatch: pytest.MonkeyPatch, period: str
) -> None:
    # the tax from the 10-K of 2020-02-20, the income before taxes from the 10-K of 2021-02-19:
    # NaN before it, the sibling zero after it (10-Q of 2021-05-07 without the income)
    reports = [
        period_fact(INCOME_TAX, "2019-01-01", "2019-12-31", 5.0, "10-K", "2020-02-20"),
        period_fact(INCOME_TAX, "2020-01-01", "2020-03-31", 1.0, "10-Q", "2020-05-08"),
        period_fact(INCOME_TAX, "2020-01-01", "2020-12-31", 6.0, "10-K", "2021-02-19"),
        period_fact(IBT, "2020-01-01", "2020-12-31", 30.0, "10-K", "2021-02-19"),
        period_fact(INCOME_TAX, "2021-01-01", "2021-03-31", 2.0, "10-Q", "2021-05-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2021-02-22", "2021-05-10"]
    result = computed_tags(make_market(times, ["AAA"]), ["income_before_taxes"], period)
    first = 30.0 if period == "ltm" else 7.5  # qf: the first year a quarter
    assert_cell(result, "AAA", IBT, [NAN, NAN, first, 0.0])


@pytest.mark.parametrize("period", ["ltm", "qf"])
@pytest.mark.parametrize("tag", [REVENUES, DEP])
def test_sums_of_the_segments_do_not_change_the_loaded_facts(
    monkeypatch: pytest.MonkeyPatch, period: str, tag: str
) -> None:
    reports = segment_only_reports(tag)
    before = copy.deepcopy(reports)
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    indicator = "total_revenue" if tag == REVENUES else "depreciation_and_amortization"
    computed_tags(make_market(["2020-05-11"], ["AAA"]), [indicator], period)
    assert reports == before


def test_ltm_amortization_from_the_year_to_date_has_no_gap_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # DepreciationDepletionAndAmortization ends with the 10-Q of 2020-08-07, Depreciation goes on
    # in the 10-K of 2021-02-20: 380 days after 2020-08-07 the amortization is not zero
    dda = "us-gaap:DepreciationDepletionAndAmortization"
    reports = [
        *year_to_date_reports(dda),
        period_fact(DEP, "2020-01-01", "2020-12-31", 50.0, "10-K", "2021-02-20"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-08-10", "2021-02-22", "2021-08-23"]
    facts = computed_tags(make_market(times, ["AAA"]), ["depreciation_and_amortization"])
    assert_cell(facts, "AAA", dda, [100.0, 120.0, NAN, NAN])
    result = sf.load_indicators_for(make_market(times, ["AAA"]), ["depreciation_and_amortization"])
    assert_cell(result, "AAA", "depreciation_and_amortization", [100.0, 120.0, 50.0, 50.0])


@pytest.mark.parametrize(
    ("indicator", "segment_tag", "other"),
    [
        ("total_revenue", REVENUES, CONTRACT_REVENUE),
        ("interest_expense", IE, "us-gaap:InterestExpenseDebt"),
        ("depreciation_and_amortization", DEP, "us-gaap:DepreciationAndAmortization"),
    ],
)
def test_tag_with_segment_facts_only_has_no_series_where_another_candidate_has_one(
    monkeypatch: pytest.MonkeyPatch, indicator: str, segment_tag: str, other: str
) -> None:
    reports = [*segment_only_reports(segment_tag), *year_to_date_reports(other)]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10"]
    result = computed_tags(make_market(times, ["AAA"]), [indicator])
    assert_cell(result, "AAA", segment_tag, [NAN, NAN, NAN])
    assert_cell(result, "AAA", other, [100.0, 110.0, 120.0])


def test_interest_expense_debt_does_not_depend_on_the_other_requested_indicators(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ied = "us-gaap:InterestExpenseDebt"
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]

    def loaded(indicators: list[str]) -> list[float]:
        reports = [*segment_only_reports(ied), *year_to_date_reports(IE)]
        patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
        result = sf.load_indicators_for(make_market(times, ["AAA"]), indicators)
        return cell(result, "AAA", "interest_expense_debt")

    alone = loaded(["interest_expense_debt"])
    assert not all(is_nan(value) for value in alone)
    np.testing.assert_array_equal(
        np.array(alone), np.array(loaded(["interest_expense_debt", "interest_expense"]))
    )


@pytest.mark.parametrize("tag", [CONTRACT_REVENUE, PROFIT_LOSS])
def test_candidate_with_segment_facts_only_has_no_series(
    monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    indicator = "total_revenue" if tag == CONTRACT_REVENUE else "net_income"
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", segment_only_reports(tag))])
    times = ["2020-02-21", "2020-05-11", "2020-08-10"]
    result = computed_tags(make_market(times, ["AAA"]), [indicator])
    assert_cell(result, "AAA", tag, [NAN, NAN, NAN])


def fresh_revenue_reports(last_segment: object) -> list[SecFact]:
    return [
        period_fact(CONTRACT_REVENUE, "2018-01-01", "2018-12-31", 80.0, "10-K", "2019-02-20"),
        period_fact(REVENUES, "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(CONTRACT_REVENUE, "2019-01-01", "2019-12-31", 90.0, "10-K", "2020-02-20"),
        period_fact(
            CONTRACT_REVENUE, "2020-01-01", "2020-12-31", 95.0, "10-K", "2021-02-19", last_segment
        ),
    ]


FRESH_TIMES = ["2019-03-01", "2020-02-21", "2021-02-22", "2021-03-08"]


def test_candidate_without_a_fact_on_a_report_of_another_candidate_is_marked_as_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Revenues is not marked before its first point; on the 10-K without it only its gap
    # field changes
    reports = fresh_revenue_reports(None)
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(FRESH_TIMES, ["AAA"])
    facts = computed_tags(market, ["total_revenue"])
    assert_cell(facts, "AAA", REVENUES, [NAN, 100.0, NAN, 0.0])
    assert_cell(facts, "AAA", f"{REVENUES}:gap", [NAN, 0.0, 1.0, 1.0])
    result = sf.load_indicators_for(market, ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [80.0, 100.0, 95.0, 95.0])


def test_fact_of_another_candidate_with_a_segment_does_not_mark_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = fresh_revenue_reports("x")
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(FRESH_TIMES, ["AAA"])
    facts = computed_tags(market, ["total_revenue"])
    assert_cell(facts, "AAA", f"{REVENUES}:gap", [NAN, 0.0, NAN, 1.0])
    result = sf.load_indicators_for(market, ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [80.0, 100.0, 100.0, 0.0])


def test_income_before_taxes_tag_is_a_gap_zero_on_a_report_of_its_sibling_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        period_fact(IBT, "2020-01-01", "2020-03-31", 10.0, "10-Q", "2020-05-08"),
        period_fact(IBT_EX, "2020-04-01", "2020-06-30", 12.0, "10-Q", "2020-08-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-05-11", "2020-08-10"], ["AAA"])
    facts = computed_tags(market, ["income_before_taxes"], "qf")
    assert_cell(facts, "AAA", IBT, [10.0, 0.0])
    assert_cell(facts, "AAA", f"{IBT}:gap", [0.0, 1.0])
    result = sf.load_indicators_for(market, ["income_before_taxes"], "qf")
    assert_cell(result, "AAA", "income_before_taxes", [10.0, 12.0])


def alone_reports() -> list[SecFact]:
    # the income before taxes is zero on the report of its sibling, the income tax, which
    # ebitda_use_operating_income does not request (with the operating income it is told from the
    # income carried forward); the interest expense has only segment facts, its sums of the
    # segments give way to InterestAndDebtExpense
    return [
        *year_to_date_reports(IBT)[:3],
        period_fact(INCOME_TAX, "2020-04-01", "2020-06-30", 3.0, "10-Q", "2020-08-07"),
        *year_to_date_reports("us-gaap:OperatingIncomeLoss"),
        *[{**fact, "segment": "x"} for fact in year_to_date_reports(IE)],
        *year_to_date_reports("us-gaap:InterestAndDebtExpense"),
    ]


ALONE_NAMES = [
    name
    for name, spec in sf.GLOBAL_INDICATORS.items()
    if spec["build"] not in sf._SPLIT_CUMPROD_BUILDERS
]


@pytest.mark.parametrize("name", ALONE_NAMES)
def test_indicator_alone_is_the_indicator_with_all_the_others(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    # the loader gives the requested facts only, as the server does
    reports = alone_reports()

    def requested_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        yield ("c1", [fact for fact in reports if fact["fact_name"] in fact_names])

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [])
    monkeypatch.setattr(sf, "load_facts", requested_facts)
    market = make_market(["2020-02-21", "2020-05-11", "2020-08-10", "2020-11-09"], ["AAA"])
    alone = sf.load_indicators_for(market, [name])
    together = sf.load_indicators_for(market, ALONE_NAMES)
    np.testing.assert_array_equal(
        np.array(cell(alone, "AAA", name)), np.array(cell(together, "AAA", name))
    )


@pytest.mark.parametrize(
    ("fact", "loaded"),
    [
        (IBT, (IBT_EX, INCOME_TAX)),
        (IBT_EX, (IBT, INCOME_TAX)),
        (EQUITY_FULL, (EQUITY,)),
        (MINORITY_INCOME, (PROFIT_LOSS,)),
        (DEP, tuple(sf.GLOBAL_CUSTOM_LTM_US_GAAPS)),
    ],
)
def test_requested_fact_loads_its_siblings_and_the_other_amortization_facts(
    fact: str, loaded: tuple[str, ...]
) -> None:
    assert set(loaded) <= set(sf._requested_facts([fact], "ltm"))


@pytest.mark.parametrize("period", ["ltm", "qf", "af"])
def test_debt_part_without_a_fact_on_a_report_is_zero(
    monkeypatch: pytest.MonkeyPatch, period: str
) -> None:
    reports = [
        sec_fact(DEBT_CURRENT, "2019-12-31", None, 100.0, "10-K", "2020-02-20", "r1"),
        sec_fact(DEBT_NONCURRENT, "2019-12-31", None, 50.0, "10-K", "2020-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r1"),
        sec_fact(DEBT_NONCURRENT, "2020-03-31", None, 60.0, "10-Q", "2020-05-08", "q1"),
        assets_fact("10-Q", "2020-05-08", "q1"),
    ]
    requested: list[list[str]] = []

    def fake_facts(
        ciks: list[str], fact_names: list[str], **kwargs: object
    ) -> Iterator[tuple[str, list[SecFact]]]:
        requested.append(fact_names)
        yield ("c1", [fact for fact in reports if fact["fact_name"] in fact_names])

    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [])
    monkeypatch.setattr(sf, "load_facts", fake_facts)
    market = make_market(["2020-02-21", "2020-05-11"], ["AAA"])
    result = sf.load_indicators_for(market, ["debt"], period)
    assert requested == [
        [*sf.GLOBAL_INDICATORS["debt"]["facts"], TOTAL_ASSETS, NET_INCOME, PROFIT_LOSS, SHARES_TAG]
    ]
    assert_cell(result, "AAA", "debt", [150.0, 60.0])


@pytest.mark.parametrize("report_type", ["10-K/A", "8-K"])
def test_debt_part_keeps_its_value_on_a_report_that_is_not_an_original_10k_or_10q(
    monkeypatch: pytest.MonkeyPatch, report_type: str
) -> None:
    reports = [
        sec_fact(DEBT_NONCURRENT, "2019-12-31", None, 500.0, "10-K", "2020-02-13", "r1"),
        assets_fact("10-K", "2020-02-13", "r1"),
        assets_fact(report_type, "2020-03-27", "a1"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2020-02-14", "2020-03-30"], ["AAA"]), ["debt"])
    assert_cell(result, "AAA", "debt", [500.0, 500.0])


def test_debt_part_keeps_its_value_on_a_report_with_segment_assets_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact(DEBT_NONCURRENT, "2019-12-31", None, 500.0, "10-K", "2020-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r1"),
        sec_fact(TOTAL_ASSETS, "2020-03-31", None, 80.0, "10-Q", "2020-05-08", "q1", "x"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2020-02-21", "2020-05-11"], ["AAA"]), ["debt"])
    assert_cell(result, "AAA", "debt", [500.0, 500.0])


def test_equity_with_the_minority_interest_is_not_a_gap_zero_on_an_amendment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact(EQUITY_FULL, "2019-12-31", None, 70.0, "10-K", "2020-02-13", "r1"),
        sec_fact(EQUITY, "2019-12-31", None, 60.0, "10-K", "2020-02-13", "r1"),
        sec_fact(EQUITY, "2019-12-31", None, 60.0, "10-K/A", "2020-03-27", "a1"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-14", "2020-03-30"], ["AAA"])
    facts = computed_tags(market, ["equity"])
    assert_cell(facts, "AAA", f"{EQUITY_FULL}:gap", [0.0, NAN])
    assert_cell(sf.load_indicators_for(market, ["equity"]), "AAA", "equity", [70.0, 70.0])


def test_debt_of_the_annual_report_stays_through_a_quarterly_report_without_debt_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact(DEBT_NONCURRENT, "2019-12-31", None, 50.0, "10-K", "2020-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r1"),
        sec_fact(DEBT_NONCURRENT, "2020-03-31", None, 60.0, "10-Q", "2020-05-08", "q1", "x"),
        assets_fact("10-Q", "2020-05-08", "q1"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2020-02-21", "2020-05-11"], ["AAA"]), ["debt"])
    assert_cell(result, "AAA", "debt", [50.0, 50.0])


def test_equity_with_the_minority_interest_in_segment_facts_only_is_a_gap_zero(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact(EQUITY_FULL, "2019-12-31", None, 70.0, "10-K", "2020-02-13", "r1"),
        sec_fact(EQUITY, "2019-12-31", None, 60.0, "10-K", "2020-02-13", "r1"),
        sec_fact(EQUITY_FULL, "2020-03-31", None, 9.0, "10-Q", "2020-05-08", "q1", "x"),
        sec_fact(EQUITY, "2020-03-31", None, 65.0, "10-Q", "2020-05-08", "q1"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-14", "2020-05-11"], ["AAA"])
    assert_cell(sf.load_indicators_for(market, ["equity"]), "AAA", "equity", [70.0, 65.0])


def minority_reports() -> list[SecFact]:
    return [
        period_fact(PROFIT_LOSS, "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(MINORITY_INCOME, "2019-01-01", "2019-12-31", 30.0, "10-K", "2020-02-20"),
        period_fact(PROFIT_LOSS, "2020-01-01", "2020-03-31", 25.0, "10-Q", "2020-05-08"),
        period_fact(PROFIT_LOSS, "2019-01-01", "2019-03-31", 20.0, "10-Q", "2020-05-08"),
        period_fact(PROFIT_LOSS, "2020-01-01", "2020-12-31", 200.0, "10-K", "2021-02-19"),
    ]


@pytest.mark.parametrize(
    ("period", "expected"), [("ltm", [70.0, 75.0, 200.0]), ("af", [70.0, 70.0, 200.0])]
)
def test_minority_interest_is_zero_on_a_10k_of_the_profit_without_it(
    monkeypatch: pytest.MonkeyPatch, period: str, expected: list[float]
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", minority_reports())])
    market = make_market(["2020-02-21", "2020-05-11", "2021-02-22"], ["AAA"])
    result = sf.load_indicators_for(market, ["net_income"], period)
    assert_cell(result, "AAA", "net_income", expected)


@pytest.mark.parametrize(("first_id", "second_id"), [("a1", "a2"), ("a2", "a1")])
def test_ltm_from_year_to_date_takes_the_10k_before_the_10q_of_the_same_day(
    first_id: str, second_id: str
) -> None:
    reports = [
        sec_fact(
            CONTRACT_REVENUE, ["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-05-08",
            first_id,
        ),
        sec_fact(
            CONTRACT_REVENUE, ["2020-01-01", "2020-03-31"], 90, 30.0, "10-Q", "2020-05-08",
            second_id,
        ),
        sec_fact(
            CONTRACT_REVENUE, ["2019-01-01", "2019-03-31"], 89, 20.0, "10-Q", "2020-05-08",
            second_id,
        ),
    ]
    assert_series(
        IndicatorUtils.get_ltm_from_year_to_date(reports),
        {"2020-05-08": 110.0, tail_key("2020-05-08"): 0},
    )


def test_ltm_from_year_to_date_of_a_10q_with_a_year_ending_at_its_end_is_computed() -> None:
    reports = [
        *year_to_date_reports(CONTRACT_REVENUE)[:3],
        period_fact(CONTRACT_REVENUE, "2019-04-01", "2020-03-31", 999.0, "10-Q", "2020-05-08"),
    ]
    assert_series(
        IndicatorUtils.get_ltm_from_year_to_date(reports),
        {"2020-02-20": 100.0, "2020-05-08": 110.0, tail_key("2020-05-08"): 0},
    )


NOTES_PAYABLE = "us-gaap:NotesPayable"


def test_notes_are_zero_on_a_report_without_them(monkeypatch: pytest.MonkeyPatch) -> None:
    reports = [
        sec_fact(NOTES_PAYABLE, "2019-12-31", None, 50.0, "10-K", "2020-02-20", "r1"),
        assets_fact("10-K", "2020-02-20", "r1"),
        assets_fact("10-K", "2021-02-19", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2020-02-21", "2021-02-22"], ["AAA"]), ["debt"])
    assert_cell(result, "AAA", "debt", [50.0, 0.0])


def test_income_before_taxes_ex_tag_is_a_gap_zero_on_a_report_of_its_sibling_without_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        period_fact(IBT_EX, "2020-01-01", "2020-03-31", 10.0, "10-Q", "2020-05-08"),
        period_fact(IBT, "2020-04-01", "2020-06-30", 12.0, "10-Q", "2020-08-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-05-11", "2020-08-10"], ["AAA"])
    facts = computed_tags(market, ["income_before_income_taxes"], "qf")
    assert_cell(facts, "AAA", IBT_EX, [10.0, 0.0])
    assert_cell(facts, "AAA", f"{IBT_EX}:gap", [0.0, 1.0])
    result = sf.load_indicators_for(market, ["income_before_income_taxes"], "qf")
    assert_cell(result, "AAA", "income_before_income_taxes", [10.0, 12.0])


@pytest.mark.parametrize("tag", [IBT, IBT_EX])
def test_income_before_taxes_tag_is_a_gap_zero_on_a_report_of_the_income_tax_without_it(
    monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    reports = [
        period_fact(tag, "2020-01-01", "2020-03-31", 10.0, "10-Q", "2020-05-08"),
        period_fact(INCOME_TAX, "2020-04-01", "2020-06-30", 3.0, "10-Q", "2020-08-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-05-11", "2020-08-10"], ["AAA"])
    facts = computed_tags(market, ["income_before_taxes"], "qf")
    assert_cell(facts, "AAA", tag, [10.0, 0.0])
    assert_cell(facts, "AAA", f"{tag}:gap", [0.0, 1.0])


@pytest.mark.parametrize(
    "tag", ["us-gaap:OtherDepreciationAndAmortization", "us-gaap:DepreciationNonproduction"]
)
def test_depreciation_fallbacks_take_the_ltm_of_the_amortization(
    monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    reports = [
        sec_fact(tag, ["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20"),
        sec_fact(tag, ["2019-01-01", "2019-03-31"], 89, 2.0, "10-Q", "2020-05-10"),
        sec_fact(tag, ["2020-01-01", "2020-03-31"], 90, 4.0, "10-Q", "2020-05-10"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])

    def strategy(quarters: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
        return [(1.0, dt.datetime(2020, 5, 10))]

    result = sf.get_computed_facts(
        make_market(["2020-03-01", "2020-06-01", "2020-09-01"], ["AAA"]),
        ["ind"],
        "ltm",
        identity_builder([tag]),
        build_period_strategy=strategy,
    )
    assert_cell(result, "AAA", tag, [100.0, 102.0, NAN])


@pytest.mark.parametrize(
    ("indicator", "tag"),
    [
        ("net_income", NET_INCOME_COMMON),
        ("net_income", PROFIT_LOSS),
        ("net_income", MINORITY_INCOME),
        ("interest_expense", "us-gaap:InterestExpenseOperating"),
        ("interest_expense", "us-gaap:InterestAndDebtExpense"),
        ("interest_expense", "us-gaap:InterestExpenseDebt"),
        ("interest_expense", IE),
        ("interest_expense", IENO),
        ("interest_income_expense_net", IEN),
        ("interest_income_expense_net", IENNO),
        ("interest_income_expense_net", "us-gaap:InvestmentIncomeInterest"),
        ("net_income", NET_INCOME),
        ("total_revenue", REVENUES),
        ("operating_income", "us-gaap:OperatingIncomeLoss"),
        ("income_before_taxes", IBT),
        ("income_before_taxes", IBT_EX),
        ("income_before_taxes", INCOME_TAX),
    ],
)
def test_ltm_of_the_period_facts_is_built_from_the_year_to_date(
    monkeypatch: pytest.MonkeyPatch, indicator: str, tag: str
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", year_to_date_reports(tag))])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = sf.get_computed_facts(
        make_market(times, ["AAA"]), ["ind"], "ltm", identity_builder([tag])
    )
    assert_cell(result, "AAA", tag, [100.0, 110.0, 120.0, NAN, NAN])


@pytest.mark.parametrize(
    "tag",
    [
        DEP,
        "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationDepletionAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet",
        "us-gaap:AmortizationOfIntangibleAssets",
        "us-gaap:OtherDepreciationAndAmortization",
        "us-gaap:DepreciationNonproduction",
    ],
)
def test_ltm_of_the_amortization_is_built_from_the_year_to_date(
    monkeypatch: pytest.MonkeyPatch, tag: str
) -> None:
    # the 10-Q of 2020-08-07 gives the quarter and the half year: the half year is taken
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", year_to_date_reports(tag))])
    times = ["2020-02-21", "2020-05-11", "2020-08-10", "2020-09-02", "2020-11-09"]
    result = computed_tags(make_market(times, ["AAA"]), ["depreciation_and_amortization"])
    assert_cell(result, "AAA", tag, [100.0, 110.0, 120.0, NAN, NAN])


@pytest.mark.parametrize("period", ["qf", "af"])
def test_amortization_of_the_other_periods_keeps_its_own_strategy(
    monkeypatch: pytest.MonkeyPatch, period: str
) -> None:
    reports = year_to_date_reports(DEP)
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    times = ["2020-02-21", "2020-05-11", "2020-08-10"]
    result = computed_tags(
        make_market(times, ["AAA"]), ["depreciation_and_amortization"], period
    )
    expected = IndicatorUtils.get_ltm_amortization(DEP, reports)
    assert_cell(
        result,
        "AAA",
        DEP,
        [expected[day] for day in ("2020-02-20", "2020-05-08", "2020-08-07")],
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_ltm_from_year_to_date_takes_the_most_precise_of_a_repeated_period(reverse: bool) -> None:
    half_year = [
        period_fact(DEP, "2020-01-01", "2020-06-30", 700000.0, "10-Q", "2020-08-07"),
        period_fact(DEP, "2020-01-01", "2020-06-30", 712345.0, "10-Q", "2020-08-07"),
    ]
    reports = [
        period_fact(DEP, "2019-01-01", "2019-12-31", 1000000.0, "10-K", "2020-02-20"),
        *(reversed(half_year) if reverse else half_year),
        period_fact(DEP, "2019-01-01", "2019-06-30", 500000.0, "10-Q", "2020-08-07"),
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports)
    assert series["2020-08-07"] == 1000000.0 + 712345.0 - 500000.0


def test_candidate_with_segment_facts_only_on_a_report_of_another_candidate_is_a_gap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        *fresh_revenue_reports(None),
        period_fact(REVENUES, "2020-01-01", "2020-12-31", 7.0, "10-K", "2021-02-19", "x"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    facts = computed_tags(make_market(FRESH_TIMES, ["AAA"]), ["total_revenue"])
    assert_cell(facts, "AAA", f"{REVENUES}:gap", [NAN, 0.0, 1.0, 1.0])


@pytest.mark.parametrize(
    ("indicator", "first", "other"),
    [
        ("net_income", NET_INCOME, PROFIT_LOSS),
        ("interest_expense", IE, "us-gaap:InterestAndDebtExpense"),
    ],
)
def test_candidate_of_the_net_income_and_interest_lists_is_marked_as_a_gap(
    monkeypatch: pytest.MonkeyPatch, indicator: str, first: str, other: str
) -> None:
    reports = [
        period_fact(other, "2018-01-01", "2018-12-31", 80.0, "10-K", "2019-02-20"),
        period_fact(first, "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(other, "2019-01-01", "2019-12-31", 90.0, "10-K", "2020-02-20"),
        period_fact(other, "2020-01-01", "2020-12-31", 95.0, "10-K", "2021-02-19"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    facts = computed_tags(make_market(FRESH_TIMES, ["AAA"]), [indicator])
    assert_cell(facts, "AAA", f"{first}:gap", [NAN, 0.0, 1.0, 1.0])


@pytest.mark.parametrize(
    "other",
    [
        "us-gaap:Cash",
        "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        "us-gaap:CashCashEquivalentsAndShortTermInvestments",
        "us-gaap:CashCashEquivalentsAndFederalFundsSold",
    ],
)
def test_cash_is_a_gap_on_a_report_of_another_cash_candidate_without_it(
    monkeypatch: pytest.MonkeyPatch, other: str
) -> None:
    reports = [
        sec_fact(CASH, "2019-12-31", None, 10.0, "10-K", "2020-02-20", "r1"),
        sec_fact(other, "2020-12-31", None, 7.0, "10-K", "2021-02-19", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2021-02-22"], ["AAA"])
    facts = computed_tags(market, ["cash_and_cash_equivalents"])
    assert_cell(facts, "AAA", f"{CASH}:gap", [0.0, 1.0])
    result = sf.load_indicators_for(market, ["cash_and_cash_equivalents"])
    assert_cell(result, "AAA", "cash_and_cash_equivalents", [10.0, 7.0])


def test_revenue_keeps_the_last_value_of_the_old_tag_until_the_new_tag_has_a_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # the new tag has no LTM until its 10-K
    old = "us-gaap:SalesRevenueNet"
    reports = [
        period_fact(old, "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(CONTRACT_REVENUE, "2020-01-01", "2020-03-31", 30.0, "10-Q", "2020-05-08"),
        period_fact(CONTRACT_REVENUE, "2019-01-01", "2019-03-31", 20.0, "10-Q", "2020-05-08"),
        period_fact(CONTRACT_REVENUE, "2020-01-01", "2020-12-31", 130.0, "10-K", "2021-02-19"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2020-05-11", "2021-02-22"], ["AAA"])
    facts = computed_tags(market, ["total_revenue"])
    assert_cell(facts, "AAA", f"{old}:gap", [0.0, 1.0, 1.0])
    assert_cell(facts, "AAA", CONTRACT_REVENUE, [NAN, NAN, 130.0])
    result = sf.load_indicators_for(market, ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [100.0, 100.0, 130.0])


def test_report_with_another_cash_tag_resets_the_short_term_investments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        sec_fact(CASH, "2019-12-31", None, 10.0, "10-K", "2020-02-20", "r1"),
        sec_fact(STI, "2019-12-31", None, 5.0, "10-K", "2020-02-20", "r1"),
        sec_fact("us-gaap:Cash", "2020-12-31", None, 7.0, "10-K", "2021-02-19", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2021-02-22"], ["AAA"])
    result = sf.load_indicators_for(market, ["cash_and_cash_equivalents_full"])
    assert_cell(result, "AAA", "cash_and_cash_equivalents_full", [15.0, 7.0])


def test_ltm_strategy_of_the_caller_builds_the_series_of_a_year_to_date_fact(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[int] = []

    def strategy(quarters: list[QuarterPoint], annual: SeriesDict) -> list[Point]:
        calls.append(len(quarters))
        return [[1.0, dt.datetime(2020, 2, 20)]]

    patch_fundamental_loaders(
        monkeypatch, [asset("AAA", "c1")], [("c1", year_to_date_reports(REVENUES))]
    )
    result = sf.get_computed_facts(
        make_market(["2020-02-21"], ["AAA"]),
        ["ind"],
        "ltm",
        identity_builder([REVENUES]),
        build_period_strategy=strategy,
    )
    assert calls
    assert_cell(result, "AAA", REVENUES, [1.0])


def test_later_report_does_not_change_the_points_by_the_sums_of_the_segments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    early = [
        period_fact(REVENUES, "2020-01-01", "2020-03-31", value, "10-Q", "2020-05-08", segment)
        for value, segment in ((30.0, "a"), (40.0, "b"))
    ]
    later = [period_fact(REVENUES, "2020-01-01", "2020-12-31", 300.0, "10-K", "2021-02-19")]
    market = make_market(["2020-05-11", "2021-02-22"], ["AAA"])

    def revenues(reports: list[SecFact]) -> list[float]:
        patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
        result = sf.get_computed_facts(market, ["ind"], "qf", identity_builder([REVENUES]))
        return cell(result, "AAA", REVENUES)

    assert revenues(early)[0] == 70.0
    known = revenues([*early, *later])
    assert known[0] == 70.0
    assert not is_nan(known[1])


def test_builder_of_a_concept_works_with_a_spec_that_lists_one_tag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    patch_fundamental_loaders(
        monkeypatch, [asset("AAA", "c1")], [("c1", year_to_date_reports(REVENUES))]
    )
    market = make_market(["2020-02-21", "2020-05-11"], ["AAA"])
    spec: dict[str, sf.IndicatorSpec] = {
        "revenue": {"facts": [REVENUES], "build": sf.build_revenues}
    }
    result = sf.load_indicators_for(market, ["revenue"], "ltm", spec)
    assert_cell(result, "AAA", "revenue", [100.0, 110.0])


def test_indicator_field_of_a_concept_equals_the_builder_on_the_fields_of_its_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        period_fact("us-gaap:SalesRevenueNet", "2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20"),
        period_fact(CONTRACT_REVENUE, "2020-01-01", "2020-03-31", 30.0, "10-Q", "2020-05-08"),
        period_fact(CONTRACT_REVENUE, "2019-01-01", "2019-03-31", 20.0, "10-Q", "2020-05-08"),
        period_fact(CONTRACT_REVENUE, "2020-01-01", "2020-12-31", 130.0, "10-K", "2021-02-19"),
        period_fact(CONTRACT_REVENUE, "2021-01-01", "2021-03-31", 40.0, "10-Q", "2021-05-07"),
        period_fact(CONTRACT_REVENUE, "2020-01-01", "2020-03-31", 30.0, "10-Q", "2021-05-07"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2020-05-11", "2021-02-22", "2021-05-10"], ["AAA"])
    by_concept = sf.load_indicators_for(market, ["total_revenue"])
    by_tags = sf.build_revenues(computed_tags(market, ["total_revenue"]).ffill("time"))
    expected = [100.0, 100.0, 130.0, 140.0]
    assert_cell(by_concept, "AAA", "total_revenue", expected)
    np.testing.assert_array_equal(by_tags.sel(asset="AAA").values, np.array(expected))


def test_ltm_from_year_to_date_takes_the_year_before_from_an_earlier_report() -> None:
    def quarter(year: int, value: float) -> SecFact:
        day = f"{year}-05-08"
        return sec_fact(
            REVENUES, [f"{year}-01-01", f"{year}-03-31"], 90, value, "10-Q", day, f"q{year}"
        )

    reports = [
        quarter(2019, 20.0),
        sec_fact(REVENUES, ["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20", "k"),
        quarter(2020, 30.0),
    ]
    series = IndicatorUtils.get_ltm_from_year_to_date(reports, fill_gaps=False)
    assert_series(series, {"2020-02-20": 100.0, "2020-05-08": 110.0})


def test_assets_of_one_cik_get_the_same_series(monkeypatch: pytest.MonkeyPatch) -> None:
    patch_fundamental_loaders(
        monkeypatch,
        [asset("AAA", "c1"), asset("BBB", "c1"), asset("OUT", "c1")],
        [("c1", year_to_date_reports(REVENUES))],
    )
    market = make_market(["2020-02-21", "2020-05-11"], ["AAA", "BBB"])
    result = sf.load_indicators_for(market, ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [100.0, 110.0])
    assert_cell(result, "BBB", "total_revenue", [100.0, 110.0])


def test_shares_given_by_class_alone_are_summed(monkeypatch: pytest.MonkeyPatch) -> None:
    def class_shares(member: str, value: float, report_date: str) -> SecFact:
        segment = [{"dimension": "us-gaap:StatementClassOfStockAxis", "value": member}]
        return sec_fact(
            sf._SHARES_FACT, "2020-02-10", None, value, "10-K", report_date, report_date, segment
        )

    reports = [
        class_shares("A", 60.0, "2020-02-20"),
        class_shares("B", 40.0, "2020-02-20"),
        sec_fact(sf._SHARES_FACT, "2020-05-01", None, 90.0, "10-Q", "2020-05-08", "2020-05-08"),
        class_shares("A", 50.0, "2020-05-08"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2020-05-11"], ["AAA"])
    result = sf.load_indicators_for(market, ["shares"])
    assert_cell(result, "AAA", "shares", [100.0, 90.0])


def test_debt_given_by_product_only_is_summed_and_other_currencies_are_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tag = "us-gaap:DebtAndCapitalLeaseObligations"

    def debt(value: float, member: str | None, unit: str = "iso4217:USD") -> SecFact:
        segment = member and [{"dimension": "srt:ProductOrServiceAxis", "value": member}]
        fact = sec_fact(tag, "2019-12-31", None, value, "10-K", "2020-02-20", "r1", segment)
        fact["unit"] = unit
        return fact

    reports = [
        debt(40.0, "Insurance"),
        debt(60.0, "Railroad"),
        debt(60.0, "RailroadSegment"),
        debt(7.0, None, "iso4217:EUR"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21"], ["AAA"])
    result = sf.load_indicators_for(market, ["debt"])
    assert_cell(result, "AAA", "debt", [100.0])


_NET_INCOME_TAG = "us-gaap:NetIncomeLoss"


@pytest.mark.parametrize("report_type", ["20-F", "20-F/A", "40-F", "40-F/A"])
def test_year_of_a_foreign_annual_report_is_the_ltm_from_its_filing_day(
    monkeypatch: pytest.MonkeyPatch, report_type: str
) -> None:
    def year(name: str, end_year: int, value: float, report_date: str) -> SecFact:
        return period_fact(
            name, f"{end_year}-01-01", f"{end_year}-12-31", value, report_type, report_date
        )

    reports = [
        year(_NET_INCOME_TAG, 2019, 100.0, "2020-04-24"),
        year(REVENUES, 2019, 500.0, "2020-04-24"),
        # the half year of a 6-K is not taken
        period_fact(_NET_INCOME_TAG, "2020-01-01", "2020-06-30", 30.0, "6-K", "2020-09-01"),
        period_fact(REVENUES, "2020-01-01", "2020-06-30", 200.0, "6-K", "2020-09-01"),
        year(_NET_INCOME_TAG, 2020, 120.0, "2021-04-23"),
        year(REVENUES, 2020, 600.0, "2021-04-23"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-04-23", "2020-04-24", "2020-09-02", "2021-04-23"], ["AAA"])
    result = sf.load_indicators_for(market, ["net_income", "total_revenue"])
    assert_cell(result, "AAA", "net_income", [np.nan, 100.0, 100.0, 120.0])
    assert_cell(result, "AAA", "total_revenue", [np.nan, 500.0, 500.0, 600.0])


def test_other_currency_is_dropped_only_in_the_report_in_usd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def year(end_year: int, value: float, unit: str, report_date: str) -> SecFact:
        fact = period_fact(
            _NET_INCOME_TAG, f"{end_year}-01-01", f"{end_year}-12-31", value, "10-K", report_date
        )
        fact["unit"] = unit
        return fact

    earlier = [
        year(2018, 90.0, "iso4217:CAD", "2019-02-20"),
        year(2019, 100.0, "iso4217:CAD", "2020-02-20"),
        year(2018, 90.0, "iso4217:CAD", "2020-02-20"),
    ]
    later = [
        year(2020, 80.0, "iso4217:USD", "2021-02-20"),
        year(2020, 104.0, "iso4217:CAD", "2021-02-20"),
        year(2019, 75.0, "iso4217:USD", "2021-02-20"),
    ]
    days = ["2019-02-21", "2020-02-21", "2020-06-01"]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", earlier)])
    cut = sf.load_indicators_for(make_market(days, ["AAA"]), ["net_income"])
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", earlier + later)])
    full = sf.load_indicators_for(make_market([*days, "2021-02-22"], ["AAA"]), ["net_income"])
    assert_cell(cut, "AAA", "net_income", [90.0, 100.0, 100.0])
    assert_cell(full, "AAA", "net_income", [90.0, 100.0, 100.0, 80.0])


def test_per_share_in_other_currency_is_dropped_only_in_the_report_in_usd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def per_share(end_year: int, value: float, currency: str, report_date: str) -> SecFact:
        fact = period_fact(
            sf._EPS_DILUTED, f"{end_year}-01-01", f"{end_year}-12-31", value, "20-F", report_date
        )
        fact["unit"] = [f"iso4217:{currency}", "shares"]
        return fact

    # the later report gives its net income in USD too: the report is in USD
    main_line = period_fact(_NET_INCOME_TAG, "2020-01-01", "2020-12-31", 1.0, "20-F", "2021-04-23")
    main_line["unit"] = "iso4217:USD"
    earlier = [per_share(2019, 10.0, "CNY", "2020-04-24")]
    later = [
        per_share(2020, 14.0, "CNY", "2021-04-23"),
        per_share(2020, 2.0, "USD", "2021-04-23"),
        per_share(2019, 10.0, "CNY", "2021-04-23"),
        main_line,
    ]
    days = ["2020-04-24", "2020-09-01"]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", earlier)])
    cut = sf.load_indicators_for(make_market(days, ["AAA"]), ["eps"])
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", earlier + later)])
    full = sf.load_indicators_for(make_market([*days, "2021-04-23"], ["AAA"]), ["eps"])
    assert_cell(cut, "AAA", "eps", [10.0, 10.0])
    assert_cell(full, "AAA", "eps", [10.0, 10.0, 2.0])


def test_tag_given_only_for_a_period_long_past_is_not_the_value_of_the_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tag = "us-gaap:InterestExpense"
    reports = [
        sec_fact(tag, ["2019-01-01", "2019-12-31"], 365, 50.0, "10-K", "2020-02-20", "r1"),
        sec_fact(tag, ["2018-01-01", "2018-12-31"], 365, 40.0, "10-K", "2021-02-20", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21", "2021-02-22"], ["AAA"])
    result = sf.load_indicators_for(market, ["interest_expense"], time_period="af")
    assert_cell(result, "AAA", "interest_expense", [50.0, 50.0])


def test_debt_given_by_business_segment_only_is_summed(monkeypatch: pytest.MonkeyPatch) -> None:
    def debt(value: float, member: str) -> SecFact:
        segment = [{"dimension": "us-gaap:StatementBusinessSegmentsAxis", "value": member}]
        return sec_fact(
            "us-gaap:LongTermDebt", "2019-12-31", None, value, "10-K", "2020-02-20", "r1", segment
        )

    reports = [debt(45.0, "AssetManagement"), debt(3.0, "Insurance")]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21"], ["AAA"])
    result = sf.load_indicators_for(market, ["debt"])
    assert_cell(result, "AAA", "debt", [48.0])


def test_revenue_given_by_product_only_is_the_parent_member_not_the_sum_of_all(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    year = ["2019-01-01", "2019-12-31"]

    def revenue(tag: str, value: float, member: str | None, report: str, day: str) -> SecFact:
        segment = member and [{"dimension": "srt:ProductOrServiceAxis", "value": member}]
        return sec_fact(tag, year, 365, value, "10-K", day, report, segment)

    contract = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    by_product = [
        revenue("us-gaap:Revenues", 82.0, "Oil", "r1", "2020-02-20"),
        revenue("us-gaap:Revenues", 15.0, "Purchased", "r1", "2020-02-20"),
        revenue("us-gaap:Revenues", 97.0, "OilAndGas", "r1", "2020-02-20"),
    ]
    with_total = [
        revenue(contract, 100.0, None, "r2", "2020-02-20"),
        revenue("us-gaap:Revenues", 30.0, "Oil", "r2", "2020-02-20"),
    ]
    patch_fundamental_loaders(
        monkeypatch,
        [asset("AAA", "c1"), asset("BBB", "c2")],
        [("c1", by_product), ("c2", with_total)],
    )
    market = make_market(["2020-02-21"], ["AAA", "BBB"])
    result = sf.load_indicators_for(market, ["total_revenue"], time_period="af")
    assert_cell(result, "AAA", "total_revenue", [97.0])
    assert_cell(result, "BBB", "total_revenue", [100.0])


FORMER_FIELDS = {
    "total_revenue": ["us-gaap:Revenues"],
    "net_income": ["us-gaap:NetIncomeLoss"],
    "eps": ["us-gaap:EarningsPerShareDiluted", "us-gaap:EarningsPerShare"],
    "equity": [
        "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "us-gaap:StockholdersEquity",
    ],
    "interest_expense": ["us-gaap:InterestExpense"],
    "cash_and_cash_equivalents": ["us-gaap:CashAndCashEquivalentsAtCarryingValue"],
}


@pytest.mark.parametrize("indicator", sorted(FORMER_FIELDS))
def test_computed_facts_keep_the_tag_fields_of_the_indicator(
    monkeypatch: pytest.MonkeyPatch, indicator: str
) -> None:
    revenue = "us-gaap:Revenues"
    reports = [
        sec_fact(revenue, ["2019-01-01", "2019-12-31"], 364, 400.0, "10-K", "2020-02-20"),
        sec_fact(revenue, ["2019-01-01", "2019-03-31"], 89, 90.0, "10-Q", "2020-05-10"),
        sec_fact(revenue, ["2020-01-01", "2020-03-31"], 90, 110.0, "10-Q", "2020-05-10"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])

    facts = sf.get_computed_facts(make_market(["2020-03-01", "2020-06-01"], ["AAA"]), [indicator])

    fields = facts.coords["field"].values.tolist()
    assert not [name for name in FORMER_FIELDS[indicator] if name not in fields]
    if indicator == "total_revenue":
        assert facts.sel(field=revenue, asset="AAA").values.tolist() == [400.0, 420.0]
        assert facts.sel(field="concept:revenue", asset="AAA").values.tolist() == [400.0, 420.0]


# 20-F and 40-F filers: one currency per report, the prices, the gaps and the replaced tags

SHARES_TAG = "dei:EntityCommonStockSharesOutstanding"
SHORT_BORROWINGS = "us-gaap:ShortTermBorrowings"
LONG_TERM_DEBT = "us-gaap:LongTermDebt"
CASH_TAG = "us-gaap:CashAndCashEquivalentsAtCarryingValue"
SHORT_INVESTMENTS = "us-gaap:ShortTermInvestments"


def in_currency(fact: SecFact, currency: str) -> SecFact:
    fact["unit"] = f"iso4217:{currency}"
    return fact


def balance_in(
    name: str, day: str, value: float, currency: str, report_type: str, report_date: str
) -> SecFact:
    fact = sec_fact(name, day, None, value, report_type, report_date, report_date)
    return in_currency(fact, currency)


def year_in(
    name: str, end_year: int, value: float, currency: str, report_type: str, report_date: str
) -> SecFact:
    fact = period_fact(
        name, f"{end_year}-01-01", f"{end_year}-12-31", value, report_type, report_date
    )
    return in_currency(fact, currency)


def priced_market(times: list[str], assets: list[str]) -> xr.DataArray:
    market = make_market(times, assets)
    split_cumprod = xr.ones_like(market).assign_coords(field=["split_cumprod"])
    return xr.concat([market, split_cumprod], "field")


def test_a_report_keeps_the_facts_of_its_one_currency(monkeypatch: pytest.MonkeyPatch) -> None:
    usd = "2021-04-16"  # gives its main lines in USD too: the report is in USD
    cny = "2022-04-20"  # without USD: its main lines are in CNY
    reports = [
        balance_in(TOTAL_ASSETS, "2020-12-31", 1000.0, "USD", "20-F", usd),
        balance_in(TOTAL_ASSETS, "2020-12-31", 6500.0, "CNY", "20-F", usd),
        year_in(NET_INCOME, 2020, 10.0, "USD", "20-F", usd),
        year_in(NET_INCOME, 2020, 65.0, "CNY", "20-F", usd),
        balance_in(SHORT_BORROWINGS, "2020-12-31", 100.0, "USD", "20-F", usd),
        balance_in(SHORT_BORROWINGS, "2020-12-31", 650.0, "CNY", "20-F", usd),
        # given in CNY alone: no value in the report in USD
        balance_in(LONG_TERM_DEBT, "2020-12-31", 3000.0, "CNY", "20-F", usd),
        balance_in(CASH_TAG, "2020-12-31", 300.0, "USD", "20-F", usd),
        balance_in(CASH_TAG, "2020-12-31", 1950.0, "CNY", "20-F", usd),
        balance_in(TOTAL_ASSETS, "2021-12-31", 7000.0, "CNY", "20-F", cny),
        year_in(NET_INCOME, 2021, 70.0, "CNY", "20-F", cny),
        balance_in(SHORT_BORROWINGS, "2021-12-31", 700.0, "CNY", "20-F", cny),
        balance_in(LONG_TERM_DEBT, "2021-12-31", 3100.0, "CNY", "20-F", cny),
        balance_in(CASH_TAG, "2021-12-31", 2100.0, "CNY", "20-F", cny),
        # given in HKD alone: no value in the report in CNY
        balance_in(SHORT_INVESTMENTS, "2021-12-31", 500.0, "HKD", "20-F", cny),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2021-04-19", "2022-04-21"], ["AAA"])
    result = sf.load_indicators_for(market, ["debt", "net_debt", "net_income"])
    assert_cell(result, "AAA", "debt", [100.0, 3800.0])
    assert_cell(result, "AAA", "net_debt", [-200.0, 1700.0])
    assert_cell(result, "AAA", "net_income", [10.0, 70.0])


@pytest.mark.parametrize(
    ("quarter_currency", "expected"),
    [
        ("CAD", {"2020-02-20": 100.0, "2020-05-08": 110.0}),
        # the year in CAD, the year-to-date periods in USD: no LTM
        ("USD", {"2020-02-20": 100.0}),
    ],
)
def test_ltm_of_a_quarter_report_needs_its_parts_in_one_currency(
    quarter_currency: str, expected: SeriesDict
) -> None:
    def part(
        start: str, end: str, value: float, report_type: str, day: str, currency: str
    ) -> SecFact:
        return in_currency(period_fact(NET_INCOME, start, end, value, report_type, day), currency)

    facts = [
        part("2019-01-01", "2019-12-31", 100.0, "10-K", "2020-02-20", "CAD"),
        part("2020-01-01", "2020-03-31", 30.0, "10-Q", "2020-05-08", quarter_currency),
        part("2019-01-01", "2019-03-31", 20.0, "10-Q", "2020-05-08", quarter_currency),
    ]
    assert_series(IndicatorUtils.get_ltm_from_year_to_date(facts, fill_gaps=False), expected)


def test_foreign_annual_report_without_a_year_at_its_end_gives_no_ltm() -> None:
    # a change of the fiscal year: the newest period of the 20-F is a half year
    facts = [
        period_fact(NET_INCOME, "2019-01-01", "2019-12-31", 100.0, "20-F", "2020-04-20"),
        period_fact(NET_INCOME, "2020-01-01", "2020-06-30", 60.0, "20-F", "2020-10-20"),
        period_fact(NET_INCOME, "2019-01-01", "2019-06-30", 50.0, "20-F", "2020-10-20"),
    ]
    assert_series(
        IndicatorUtils.get_ltm_from_year_to_date(facts, fill_gaps=False), {"2020-04-20": 100.0}
    )


def priced_company(
    cik: str, filings: list[tuple[str, str, str]]
) -> tuple[str, list[SecFact]]:
    """(report type, report day, currency) of the annual reports of a company with 10 shares."""
    facts: list[SecFact] = []
    for report_type, day, currency in filings:
        year_end = f"{int(day[:4]) - 1}-12-31"
        facts += [
            balance_in(TOTAL_ASSETS, year_end, 1000.0, currency, report_type, day),
            year_in(NET_INCOME, int(day[:4]) - 1, 50.0, currency, report_type, day),
            sec_fact(SHARES_TAG, day, None, 10.0, report_type, day, day),
        ]
    return (cik, facts)


def test_prices_give_no_indicator_where_the_latest_annual_report_is_foreign_or_not_in_usd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    companies = [
        priced_company("c1", [("20-F", "2020-02-20", "USD")]),
        priced_company("c2", [("10-K", "2020-02-20", "USD")]),
        priced_company("c3", [("10-K", "2020-02-20", "EUR")]),
        # a 40-F, then a 10-K: the prices give the indicators from the day of the 10-K
        priced_company("c4", [("40-F", "2020-02-20", "USD"), ("10-K", "2021-02-19", "USD")]),
        # a 10-K, then a 20-F: no indicator from the day of the 20-F, not the last one held
        priced_company("c5", [("10-K", "2020-02-20", "USD"), ("20-F", "2021-02-19", "USD")]),
    ]
    ids = ["AAA", "BBB", "CCC", "DDD", "EEE"]
    assets = [asset(asset_id, f"c{n}") for n, asset_id in enumerate(ids, start=1)]
    patch_fundamental_loaders(monkeypatch, assets, companies)
    market = priced_market(["2020-03-02", "2020-06-01", "2021-03-01"], ids)
    result = sf.load_indicators_for(market, [*PRICE_INDICATORS, "net_income"])
    # close: 100 + 5 * time + asset
    assert_cell(result, "BBB", "market_capitalization", [1010.0, 1060.0, 1110.0])
    assert_cell(result, "BBB", "p_divide_by_e", [20.2, 21.2, 22.2])
    assert_cell(result, "DDD", "market_capitalization", [NAN, NAN, 1130.0])
    assert_cell(result, "DDD", "p_divide_by_e", [NAN, NAN, 22.6])
    assert_cell(result, "EEE", "market_capitalization", [1040.0, 1090.0, NAN])
    assert_cell(result, "EEE", "p_divide_by_e", [20.8, 21.8, NAN])
    for name in PRICE_INDICATORS:
        assert_cell(result, "AAA", name, [NAN, NAN, NAN])
        assert_cell(result, "CCC", name, [NAN, NAN, NAN])
        assert np.isnan(result.sel(asset="EEE", field=name).values[2])
    for asset_id in ids:
        assert_cell(result, asset_id, "net_income", [50.0, 50.0, 50.0])


@pytest.mark.parametrize(
    ("report_type", "expected"),
    [
        # 2024-02-14 + 380 days = 2025-02-28; + 460 days = 2025-05-19
        ("20-F", [100.0, 100.0, 120.0, 120.0]),
        ("40-F", [100.0, 100.0, 120.0, 120.0]),
        ("10-K", [100.0, 0.0, 120.0, 120.0]),
    ],
)
def test_year_of_a_foreign_annual_report_is_held_460_days(
    monkeypatch: pytest.MonkeyPatch, report_type: str, expected: list[float]
) -> None:
    reports = [
        period_fact(NET_INCOME, "2023-01-01", "2023-12-31", 100.0, report_type, "2024-02-14"),
        period_fact(EPS_DILUTED, "2023-01-01", "2023-12-31", 100.0, report_type, "2024-02-14"),
        period_fact(NET_INCOME, "2024-01-01", "2024-12-31", 120.0, report_type, "2025-03-05"),
        period_fact(EPS_DILUTED, "2024-01-01", "2024-12-31", 120.0, report_type, "2025-03-05"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2025-02-27", "2025-03-03", "2025-03-05", "2025-05-20"], ["AAA"])
    result = sf.load_indicators_for(market, ["net_income", "eps"])
    assert_cell(result, "AAA", "net_income", expected)
    assert_cell(result, "AAA", "eps", expected)


@pytest.mark.parametrize(
    ("report_type", "expected"),
    [("20-F", [100.0, 100.0, 0.0]), ("10-K", [0.0, 0.0, 0.0])],
)
def test_year_of_a_foreign_annual_report_ends_460_days_after_its_day(
    monkeypatch: pytest.MonkeyPatch, report_type: str, expected: list[float]
) -> None:
    reports = [
        period_fact(NET_INCOME, "2023-01-01", "2023-12-31", 100.0, report_type, "2024-02-14"),
        sec_fact(TOTAL_ASSETS, "2023-12-31", None, 100.0, report_type, "2024-02-14", "2024-02-14"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2025-03-03", "2025-05-16", "2025-05-19"], ["AAA"])
    result = sf.load_indicators_for(market, ["net_income", "assets"])
    assert_cell(result, "AAA", "net_income", expected)
    assert_cell(result, "AAA", "assets", expected)


@pytest.mark.parametrize("report_type", ["20-F", "20-F/A", "40-F", "40-F/A"])
def test_a_tag_left_out_of_a_foreign_annual_report_gives_way_to_the_tag_of_the_report(
    monkeypatch: pytest.MonkeyPatch, report_type: str
) -> None:
    def year(name: str, end_year: int, value: float, day: str) -> SecFact:
        return period_fact(name, f"{end_year}-01-01", f"{end_year}-12-31", value, report_type, day)

    reports = [
        year(REVENUES, 2017, 414.0, "2018-04-11"),
        year(IBT, 2017, 40.0, "2018-04-11"),
        year(INCOME_TAX, 2017, 4.0, "2018-04-11"),
        # the next report changes the tags of the revenue and of the income before taxes
        year(CONTRACT_REVENUE, 2018, 827.0, "2019-03-01"),
        year(IBT_EX, 2018, 30.0, "2019-03-01"),
        year(INCOME_TAX, 2018, 3.0, "2019-03-01"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2018-04-12", "2019-03-01", "2019-04-09"], ["AAA"])
    result = sf.load_indicators_for(market, ["total_revenue", "income_before_taxes"])
    assert_cell(result, "AAA", "total_revenue", [414.0, 827.0, 827.0])
    assert_cell(result, "AAA", "income_before_taxes", [40.0, 30.0, 30.0])


def test_foreign_filers_have_no_look_ahead(monkeypatch: pytest.MonkeyPatch) -> None:
    first = [
        balance_in(TOTAL_ASSETS, "2019-12-31", 1000.0, "USD", "20-F", "2020-04-20"),
        balance_in(TOTAL_ASSETS, "2019-12-31", 7000.0, "CNY", "20-F", "2020-04-20"),
        year_in(NET_INCOME, 2019, 50.0, "USD", "20-F", "2020-04-20"),
        year_in(NET_INCOME, 2019, 350.0, "CNY", "20-F", "2020-04-20"),
        year_in(REVENUES, 2019, 500.0, "USD", "20-F", "2020-04-20"),
        balance_in(SHORT_BORROWINGS, "2019-12-31", 100.0, "USD", "20-F", "2020-04-20"),
        balance_in(LONG_TERM_DEBT, "2019-12-31", 900.0, "CNY", "20-F", "2020-04-20"),
        balance_in(CASH_TAG, "2019-12-31", 300.0, "USD", "20-F", "2020-04-20"),
        sec_fact(SHARES_TAG, "2020-04-01", None, 10.0, "20-F", "2020-04-20", "2020-04-20"),
    ]
    later = [
        # a 10-K in CNY, filed 470 days later, with a new revenue tag
        balance_in(TOTAL_ASSETS, "2020-12-31", 8000.0, "CNY", "10-K", "2021-08-03"),
        year_in(NET_INCOME, 2020, 420.0, "CNY", "10-K", "2021-08-03"),
        year_in(CONTRACT_REVENUE, 2020, 4000.0, "CNY", "10-K", "2021-08-03"),
        balance_in(LONG_TERM_DEBT, "2020-12-31", 950.0, "CNY", "10-K", "2021-08-03"),
        sec_fact(SHARES_TAG, "2021-07-01", None, 11.0, "10-K", "2021-08-03", "2021-08-03"),
        # a 10-K in USD
        balance_in(TOTAL_ASSETS, "2021-12-31", 1300.0, "USD", "10-K", "2022-03-01"),
        year_in(NET_INCOME, 2021, 70.0, "USD", "10-K", "2022-03-01"),
        sec_fact(SHARES_TAG, "2022-02-01", None, 12.0, "10-K", "2022-03-01", "2022-03-01"),
    ]
    names = [
        "net_income", "total_revenue", "eps", "debt", "net_debt", "assets",
        "market_capitalization", "p_divide_by_e", "ev",
    ]
    days = ["2020-04-21", "2021-05-03", "2021-07-26", "2021-08-02"]

    def load(facts: list[SecFact], times: list[str]) -> xr.DataArray:
        patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", copy.deepcopy(facts))])
        return sf.load_indicators_for(priced_market(times, ["AAA"]), names)

    cut = load(first, days)
    full = load(first + later, [*days, "2021-08-03", "2022-03-01"])
    for name in names:
        np.testing.assert_array_equal(
            np.array(cell(full, "AAA", name)[: len(days)]), np.array(cell(cut, "AAA", name)), name
        )
    assert_cell(full, "AAA", "net_income", [50.0, 50.0, 0.0, 0.0, 420.0, 70.0])
    assert_cell(full, "AAA", "market_capitalization", [NAN] * 5 + [1260.0])


@pytest.mark.parametrize("report_type", ["20-F", "40-F", "20-F/A", "40-F/A"])
def test_prices_give_no_indicator_for_a_foreign_filer_with_its_cover_page_alone(
    monkeypatch: pytest.MonkeyPatch, report_type: str
) -> None:
    # an IFRS filer: of the loaded tags its reports give the shares of the cover page alone
    shares = [
        sec_fact(SHARES_TAG, "2020-03-31", None, 10.0, report_type, "2020-06-05", "r1"),
        sec_fact(SHARES_TAG, "2021-03-31", None, 11.0, report_type, "2021-06-04", "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", shares)])
    market = priced_market(["2020-06-08", "2021-01-04", "2021-06-07"], ["AAA"])
    result = sf.load_indicators_for(market, [*PRICE_INDICATORS, "shares"])
    assert_cell(result, "AAA", "shares", [10.0, 10.0, 11.0])
    for name in PRICE_INDICATORS:
        assert_cell(result, "AAA", name, [NAN, NAN, NAN])


@pytest.mark.parametrize(
    ("annual_day", "times", "expected"),
    [
        # a 10-K before 380 days: the gap zero 380 days after the 20-F (2021-10-28)
        ("2021-09-24", ["2021-09-27", "2021-10-27", "2021-10-29", "2022-01-10"], [10.0, 10.0, 0.0, 0.0]),
        # a 10-K 400 days after the 20-F without the tag: zero from the day of the 10-K
        ("2021-11-17", ["2021-10-27", "2021-11-16", "2021-11-17", "2022-01-10"], [10.0, 10.0, 0.0, 0.0]),
    ],
)
def test_hold_of_a_foreign_annual_point_ends_at_the_next_annual_report(
    monkeypatch: pytest.MonkeyPatch, annual_day: str, times: list[str], expected: list[float]
) -> None:
    reports = [
        sec_fact(SHARES_TAG, "2020-06-30", None, 10.0, "20-F", "2020-10-13", "r1"),
        period_fact(NET_INCOME, "2019-07-01", "2020-06-30", 10.0, "20-F", "2020-10-13"),
        # the 10-K of the new US parent: neither the shares of the cover page nor the net income
        sec_fact(TOTAL_ASSETS, "2021-06-30", None, 100.0, "10-K", annual_day, "r2"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(times, ["AAA"]), ["shares", "net_income"])
    assert_cell(result, "AAA", "shares", expected)
    assert_cell(result, "AAA", "net_income", expected)


def test_ltm_annual_value_without_a_number_keeps_the_quarter_sum() -> None:
    quarters = [q(0, 8.0), q(90, 1.0), q(180, 4.0), q(270, 2.0)]
    assert ltm(quarters, {iso(270): None}) == [(15.0, at(270)), (0, at(650))]
    assert ltm(quarters, {iso(270): NAN}) == [(15.0, at(270)), (0, at(650))]


def test_annual_dict_takes_the_first_year_with_a_value_in_a_report() -> None:
    facts = [
        period_fact(FACT_X, "2020-01-01", "2020-12-31", cast("float", None), "10-K", "2021-02-15"),
        period_fact(FACT_Y, "2020-01-01", "2020-12-31", 40.0, "10-K", "2021-02-15"),
    ]
    builder = PeriodIndicatorBuilder("x", [FACT_X, FACT_Y], True, "ltm")
    assert builder.build_ltm_annual_dict(facts) == {"2021-02-15": 40.0}


@pytest.mark.parametrize("unit", ["iso4217:EUR", "iso4217:USD"])
def test_amortization_point_does_not_depend_on_the_later_reports(unit: str) -> None:
    tag = "us-gaap:DepreciationAndAmortization"

    def report(year: int, amortization: float, amortization_unit: str) -> list[SecFact]:
        day = f"{year + 1}-02-15"
        facts = [
            sec_fact(TOTAL_ASSETS, f"{year}-12-31", None, 1000.0, "10-K", day, day),
            period_fact(tag, f"{year}-01-01", f"{year}-12-31", amortization, "10-K", day),
            period_fact(REVENUES, f"{year}-01-01", f"{year}-12-31", 5.0, "10-K", day),
        ]
        for fact, fact_unit in zip(facts, ["iso4217:USD", amortization_unit, "iso4217:EUR"]):
            fact["unit"] = fact_unit
        return facts

    def series(facts: list[SecFact]) -> SeriesDict:
        found = sf._iter_series(
            [("c1", facts)],
            [tag],
            [],
            {"c1": ["A"]},
            "ltm",
            IndicatorUtils.build_ltm_with_remove_gaps,
            IndicatorUtils.build_series_fill_gaps,
        )
        return next(points for _, field, points in found if field == tag)

    first = report(2018, 77.0, unit)
    early = series(first)
    full = series([*first, *report(2019, 90.0, "iso4217:USD")])
    assert early == ({"2019-02-15": 77.0} if unit == "iso4217:USD" else {})
    assert {day: value for day, value in full.items() if day < "2020"} == early
    assert full["2020-02-15"] == 90.0


@pytest.mark.parametrize("periods", ["af", "ltm"])
def test_annual_dict_does_not_take_the_previous_year_for_a_year_without_a_value(
    periods: str,
) -> None:
    facts = [
        period_fact(FACT_X, "2020-01-01", "2020-12-31", cast("float", None), "10-K", "2021-02-15"),
        period_fact(FACT_X, "2019-01-01", "2019-12-31", 33.0, "10-K", "2021-02-15"),
    ]
    builder = PeriodIndicatorBuilder("x", [FACT_X], True, periods)
    facts.sort(key=builder.sort_key, reverse=True)
    build = builder.build_annual_dict if periods == "af" else builder.build_ltm_annual_dict
    assert build(facts) == {"2021-02-15": None}


@pytest.mark.parametrize("segment", [None, [{"dimension": "us-gaap:StatementBusinessSegmentsAxis", "value": "A"}]])
def test_balance_fact_without_a_period_is_skipped(
    monkeypatch: pytest.MonkeyPatch, segment: object
) -> None:
    tag = "us-gaap:Liabilities"
    reports = [
        sec_fact(TOTAL_ASSETS, "2020-03-31", None, 1000.0, "10-Q", "2020-05-08"),
        sec_fact(tag, "2020-03-31", None, 600.0, "10-Q", "2020-05-08"),
        sec_fact(tag, None, None, 5.0, "10-Q", "2020-05-08", "r1", segment),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2020-05-11"], ["AAA"]), ["liabilities"])
    assert_cell(result, "AAA", "liabilities", [600.0])


def test_amortization_report_with_segment_facts_without_values_is_as_one_without_a_value() -> None:
    def later(segment: object) -> SecFact:
        return sec_fact(
            DEP, ["2020-01-01", "2020-03-31"], 90, None, "10-Q", "2020-05-10", "r2", segment
        )

    year = dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20")
    segments = [[{"dimension": "us-gaap:StatementBusinessSegmentsAxis", "value": name}] for name in "AB"]
    by_segment = [year, *map(later, segments)]
    assert IndicatorUtils.get_ltm_amortization(DEP, by_segment[1:]) == {}
    assert_series(
        IndicatorUtils.get_ltm_amortization(DEP, by_segment),
        IndicatorUtils.get_ltm_amortization(DEP, [year, later(None)]),
    )


def test_ev_divide_by_ebitda_follows_the_price_between_the_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    day = "2021-02-19"
    reports = [
        sec_fact(TOTAL_ASSETS, "2020-12-31", None, 1000.0, "10-K", day),
        sec_fact(LONG_TERM_DEBT, "2020-12-31", None, 300.0, "10-K", day),
        sec_fact(CASH_TAG, "2020-12-31", None, 100.0, "10-K", day),
        sec_fact(SHARES_TAG, day, None, 10.0, "10-K", day),
        period_fact(OPERATING_INCOME, "2020-01-01", "2020-12-31", 90.0, "10-K", day),
        period_fact(
            "us-gaap:DepreciationAndAmortization", "2020-01-01", "2020-12-31", 30.0, "10-K", day
        ),
    ]
    for fact in reports:
        fact["report_id"] = "r1"
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = priced_market(["2021-02-22", "2021-02-23", "2021-02-24"], ["AAA"])
    result = sf.load_indicators_for(market, ["ev", "ebitda_simple", "ev_divide_by_ebitda"])
    assert_cell(result, "AAA", "ev", [1200.0, 1210.0, 1220.0])
    assert_cell(result, "AAA", "ebitda_simple", [120.0, 120.0, 120.0])
    np.testing.assert_allclose(
        cell(result, "AAA", "ev_divide_by_ebitda"), [1200 / 120, 1210 / 120, 1220 / 120]
    )


def revenue_year(year: int, value: float | None, report_type: str, report_date: str) -> SecFact:
    return period_fact(
        REVENUES, f"{year}-01-01", f"{year}-12-31", cast("float", value), report_type, report_date
    )


def revenue_quarter(year: int, value: float | None, report_date: str) -> SecFact:
    return period_fact(
        REVENUES, f"{year}-01-01", f"{year}-03-31", cast("float", value), "10-Q", report_date
    )


def test_ltm_from_year_to_date_gives_no_point_for_a_year_without_a_value() -> None:
    facts = [
        revenue_year(2020, None, "10-K", "2021-02-15"),
        revenue_year(2019, 33.0, "10-K", "2021-02-15"),
    ]
    assert IndicatorUtils.get_ltm_from_year_to_date(facts, fill_gaps=False) == {}


def test_ltm_from_year_to_date_gives_no_point_for_a_quarter_without_a_value() -> None:
    facts = [
        revenue_year(2018, 30.0, "10-K", "2019-02-20"),
        revenue_quarter(2019, 20.0, "2019-05-08"),
        revenue_quarter(2018, 15.0, "2019-05-08"),
        revenue_quarter(2020, None, "2020-05-08"),
        revenue_quarter(2019, 20.0, "2020-05-08"),
    ]
    assert IndicatorUtils.get_ltm_from_year_to_date(facts, fill_gaps=False) == {
        "2019-02-20": 30.0,
        "2019-05-08": 35.0,
    }


def test_amendment_of_an_older_year_after_a_year_without_a_value_gives_no_point() -> None:
    facts = [
        revenue_year(2020, None, "10-K", "2021-02-15"),
        revenue_year(2019, 33.0, "10-K", "2021-02-15"),
        revenue_year(2019, 34.0, "10-K/A", "2021-03-01"),
    ]
    assert IndicatorUtils.get_ltm_from_year_to_date(facts, fill_gaps=False) == {}


def test_revenue_of_another_tag_is_taken_for_a_year_without_a_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax"
    day = "2021-02-15"
    reports = [
        revenue_year(2020, None, "10-K", day),
        revenue_year(2019, 33.0, "10-K", day),
        period_fact(other, "2020-01-01", "2020-12-31", 50.0, "10-K", day),
        period_fact(other, "2019-01-01", "2019-12-31", 40.0, "10-K", day),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2021-02-16"], ["AAA"]), ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [50.0])


def test_previous_year_of_a_report_is_not_the_year_without_a_value_after_the_quarters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reports = [
        period_fact(REVENUES, "2020-01-01", "2020-03-31", 10.0, "10-Q", "2020-05-08"),
        period_fact(REVENUES, "2020-04-01", "2020-06-30", 11.0, "10-Q", "2020-08-07"),
        period_fact(REVENUES, "2020-07-01", "2020-09-30", 12.0, "10-Q", "2020-11-06"),
        revenue_year(2020, None, "10-K", "2021-02-15"),
        revenue_year(2019, 33.0, "10-K", "2021-02-15"),
    ]
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    result = sf.load_indicators_for(make_market(["2021-02-16"], ["AAA"]), ["total_revenue"])
    assert_cell(result, "AAA", "total_revenue", [np.nan])


def test_quarter_series_gives_no_value_for_a_year_without_a_value() -> None:
    facts = [
        revenue_year(2020, None, "10-K", "2021-02-15"),
        revenue_year(2019, 33.0, "10-K", "2021-02-15"),
    ]
    points = PeriodIndicatorBuilder("f", [REVENUES], True, "qf").build_quarter_points(facts)
    assert [day for _, day in points] == ["2021-02-15"]
    assert np.isnan(points[0][0])


def test_quarter_series_gives_no_value_for_a_quarter_without_a_value() -> None:
    facts = [
        revenue_quarter(2020, None, "2020-05-08"),
        revenue_quarter(2019, 20.0, "2020-05-08"),
    ]
    points = PeriodIndicatorBuilder("f", [REVENUES], True, "qf").build_quarter_points(facts)
    assert [day for _, day in points] == ["2020-05-08"]
    assert np.isnan(points[0][0])


@pytest.mark.parametrize(
    "without_period",
    [
        sec_fact(REVENUES, None, 364, 77.0, "10-K", "2020-02-20", "k1"),
        sec_fact(REVENUES, None, None, 77.0, "10-K", "2020-02-20", "k1"),
        sec_fact("us-gaap:Assets", None, None, 77.0, "10-K", "2020-02-20", "k1"),
        sec_fact("us-gaap:Assets", None, None, 77.0, "10-Q", "2020-06-01", "q2"),
    ],
)
def test_load_indicators_skips_a_fact_without_a_period(
    monkeypatch: pytest.MonkeyPatch, without_period: SecFact
) -> None:
    facts = [
        sec_fact(REVENUES, ["2019-01-01", "2019-12-31"], 364, 400.0, "10-K", "2020-02-20", "k1"),
        sec_fact("us-gaap:Assets", "2019-12-31", None, 1000.0, "10-K", "2020-02-20", "k1"),
        sec_fact("us-gaap:Assets", "2020-03-31", None, 1100.0, "10-Q", "2020-05-11", "q1"),
    ]

    def serve(extra: list[SecFact]) -> xr.DataArray:
        def fake_facts(
            ciks: object, fact_names: object, **kwargs: object
        ) -> Iterator[tuple[str, list[SecFact]]]:
            yield ("c1", [fact.copy() for fact in facts + extra])

        monkeypatch.setattr(si, "load_facts", fake_facts)
        times = pd.DatetimeIndex(["2020-02-21", "2020-05-12", "2020-06-02"]).values
        time_coord = xr.DataArray(times, dims="time", coords={"time": times})
        result = si.load_indicators(
            [asset("AAA", "c1")], time_coord, ["total_revenue", "assets"]
        )
        assert result is not None
        return result

    expected = serve([])
    assert expected.sel(field="assets").values.ravel().tolist() == [1000.0, 1100.0, 1100.0]
    xr.testing.assert_identical(serve([without_period]), expected)


_DEBT_TAGS_WITHOUT_THE_LATER_ONES = [
    "us-gaap:LongTermDebtAndCapitalLeaseObligations",
    "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
    "us-gaap:LongTermDebtCurrent",
    "us-gaap:LongTermDebtNoncurrent",
    "us-gaap:CapitalLeaseObligationsCurrent",
    "us-gaap:CapitalLeaseObligationsNoncurrent",
    "us-gaap:FinanceLeaseLiabilityCurrent",
    "us-gaap:FinanceLeaseLiabilityNoncurrent",
    "us-gaap:OperatingLeaseLiabilityCurrent",
    "us-gaap:OperatingLeaseLiabilityNoncurrent",
    "us-gaap:ShortTermBorrowings",
    "us-gaap:CommercialPaper",
]
_AMORTIZATION_TAGS_WITHOUT_THE_LATER_ONES = [
    "us-gaap:DepreciationAndAmortization",
    "us-gaap:DepreciationAmortizationAndAccretionNet",
    "us-gaap:DepreciationDepletionAndAmortization",
    "us-gaap:Depreciation",
    "us-gaap:AmortizationOfIntangibleAssets",
]


@pytest.mark.parametrize(
    ("standard", "facts", "build", "reports", "expected"),
    [
        (
            "debt",
            _DEBT_TAGS_WITHOUT_THE_LATER_ONES,
            sf.build_debt,
            [
                sec_fact("us-gaap:LongTermDebtNoncurrent", "2019-12-31", None, 70.0, "10-K", "2020-02-20"),
                sec_fact("us-gaap:ShortTermBorrowings", "2019-12-31", None, 30.0, "10-K", "2020-02-20"),
            ],
            100.0,
        ),
        (
            "net_debt",
            [*_DEBT_TAGS_WITHOUT_THE_LATER_ONES, *sf.FACT_GROUPS["cash_equivalents"]],
            sf.build_net_debt,
            [
                sec_fact("us-gaap:LongTermDebtNoncurrent", "2019-12-31", None, 70.0, "10-K", "2020-02-20"),
            ],
            70.0,
        ),
        (
            "depreciation_and_amortization",
            _AMORTIZATION_TAGS_WITHOUT_THE_LATER_ONES,
            sf.build_depreciation_and_amortization,
            [
                sec_fact(
                    "us-gaap:DepreciationAndAmortization",
                    ["2019-01-01", "2019-12-31"],
                    364,
                    50.0,
                    "10-K",
                    "2020-02-20",
                ),
            ],
            50.0,
        ),
    ],
)
def test_builder_takes_a_tag_absent_from_the_facts_as_one_without_values(
    monkeypatch: pytest.MonkeyPatch,
    standard: str,
    facts: list[str],
    build: Callable[[xr.DataArray], xr.DataArray],
    reports: list[SecFact],
    expected: float,
) -> None:
    patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", reports)])
    market = make_market(["2020-02-21"], ["AAA"])
    assert_cell(sf.load_indicators_for(market, [standard]), "AAA", standard, [expected])
    own = sf.load_indicators_for(
        market, ["own"], indicators_builders={"own": {"facts": facts, "build": build}}
    )
    assert_cell(own, "AAA", "own", [expected])


def _amortization_reports_with_a_later_year() -> list[list[SecFact]]:
    return [
        [dep(["2018-01-01", "2018-12-31"], 364, 90.0, "10-K", "2019-02-20")],
        [
            dep(["2018-01-01", "2018-03-31"], 89, 20.0, "10-Q", "2019-05-10"),
            dep(["2019-01-01", "2019-03-31"], 89, 30.0, "10-Q", "2019-05-10"),
        ],
        [
            dep(["2018-01-01", "2018-06-30"], 180, 45.0, "10-Q", "2019-08-08"),
            dep(["2019-01-01", "2019-06-30"], 180, 55.0, "10-Q", "2019-08-08"),
        ],
        [dep(["2019-01-01", "2019-12-31"], 364, 100.0, "10-K", "2020-02-20")],
        [
            dep(["2019-01-01", "2019-03-31"], 89, 30.0, "10-Q", "2020-05-10"),
            dep(["2020-01-01", "2020-03-31"], 90, 33.0, "10-Q", "2020-05-10"),
        ],
    ]


def _in_order(reports: list[list[SecFact]], order: str) -> list[SecFact]:
    facts = [fact for report in reports for fact in report]
    if order == "later year first":
        return [fact for position in (0, 3, 1, 2, 4) for fact in reports[position]]
    if order == "reversed":
        return facts[::-1]
    if order == "by period end":
        return sorted(facts, key=lambda fact: (fact["period"][1], fact["report_date"]))
    return facts


_FACT_ORDERS = ["by report day", "later year first", "reversed", "by period end"]


@pytest.mark.parametrize("order", _FACT_ORDERS)
def test_amortization_of_a_day_does_not_depend_on_the_order_of_the_facts(order: str) -> None:
    facts = _in_order(_amortization_reports_with_a_later_year(), order)
    expected: SeriesDict = {
        "2019-02-20": 90.0,
        "2019-05-10": 90.0 + 30.0 - 20.0,
        "2019-08-08": 90.0 + 55.0 - 45.0,
        "2020-02-20": 100.0,
        "2020-05-10": 100.0 + 33.0 - 30.0,
    }
    assert_series(IndicatorUtils.get_ltm_amortization(DEP, facts), expected)


@pytest.mark.parametrize("order", _FACT_ORDERS[1:])
@pytest.mark.parametrize("time_period", ["ltm", "qf", "af"])
@pytest.mark.parametrize("segmented", [False, True])
def test_computed_amortization_does_not_depend_on_the_order_of_the_facts(
    monkeypatch: pytest.MonkeyPatch, order: str, time_period: str, segmented: bool
) -> None:
    reports = _amortization_reports_with_a_later_year()
    if segmented:
        reports = [
            [
                {**fact, "value": fact["value"] * share, "segment": segment}
                for fact in report
                for share, segment in ((0.5, "a"), (0.5, "b"))
            ]
            for report in reports
        ]
    market = make_market(
        ["2019-03-01", "2019-05-15", "2019-08-15", "2020-03-01", "2020-05-15"], ["AAA"]
    )

    def computed(facts: list[SecFact]) -> xr.DataArray:
        patch_fundamental_loaders(monkeypatch, [asset("AAA", "c1")], [("c1", facts)])
        return sf.get_computed_facts(market, ["ind"], time_period, identity_builder([DEP]))

    by_report_day = computed(_in_order(reports, "by report day"))
    xr.testing.assert_identical(computed(_in_order(reports, order)), by_report_day)
