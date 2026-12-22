from qnt.data.common import *
import datetime as dt
import functools
import itertools
import math
import operator
from collections import deque
from collections.abc import Callable, Collection, Generator, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, ClassVar, TypeAlias, TypedDict

import numpy as np
import pandas as pd
import xarray as xr

from qnt.data.common import DEFAULT_TAIL, deprecated_wrap, parse_tail
from qnt.data.secgov import SecFact, load_facts


class _AssetInfoRequired(TypedDict):
    id: str
    symbol: str


class AssetInfo(_AssetInfoRequired, total=False):
    exchange: str
    cik: str | None
    last_point: object


# The strategies return [value, date] lists, as the old code did (callers may index and assign
# them); a two-item list of mixed types has no exact type. Input points may also be tuples.
Point: TypeAlias = tuple[float | None, dt.datetime] | list[Any]
QuarterPoint: TypeAlias = tuple[float | None, str] | list[Any]
SeriesDict: TypeAlias = dict[str, float | None]
PeriodKey: TypeAlias = tuple[object, ...]
PeriodStrategy: TypeAlias = Callable[[list[QuarterPoint], SeriesDict], list[Point]]
InstantStrategy: TypeAlias = Callable[[list[Point]], list[Point]]
CustomLtmStrategy: TypeAlias = Callable[[str, Iterable[SecFact]], SeriesDict]
_TransitionPeriod: TypeAlias = tuple[dt.datetime, dt.datetime, float, str]
_Year: TypeAlias = tuple[dt.datetime, float, str]


@functools.lru_cache(maxsize=1 << 16)
def _parse_day(text: str) -> dt.datetime:
    """ISO date (also with time); falls back to the old strptime form, which allows "2020-2-5"."""
    try:
        day = dt.datetime.fromisoformat(text)
    except ValueError:
        return dt.datetime.strptime(text, "%Y-%m-%d")
    if text[4] != "-":  # "20200205": fromisoformat reads it since 3.11, the old strptime did not
        return dt.datetime.strptime(text, "%Y-%m-%d")
    return day


def _period(fact: SecFact) -> str | list[str]:
    period = fact["period"]
    if period is None:
        raise TypeError("The period of the fact is missing.")
    return period


def _period_key(fact: SecFact) -> list[str]:
    period = fact["period"]
    if isinstance(period, list):
        return period
    return [_period(fact)]


_DEFAULT_START_DATE_OFFSET = dt.timedelta(days=365 * 2)
_OLD_PERIOD_DAYS = 370 * 2
_QUARTERS_PER_YEAR = 4
_QUARTER_DAYS = (75, 120)
_YEAR_DAYS = (340, 380)
_YEAR_GAP_DAYS = 360
_YEAR_END_QUARTER_TOLERANCE = dt.timedelta(days=5)
_QF_REPORT_TYPES = ("10-Q", "10-Q/A", "10-K", "10-K/A")
_YEAR_REPORT_TYPES = ("10-K", "10-K/A", "8-K")
# the semi-annual 6-K are not taken
_FOREIGN_ANNUAL_REPORT_TYPES = ("20-F", "20-F/A", "40-F", "40-F/A")
_LTM_ANNUAL_REPORT_TYPES = ("10-K", "10-K/A", *_FOREIGN_ANNUAL_REPORT_TYPES)
_QUARTER_REPORT_TYPES = ("10-Q", "10-Q/A")
# the reports of a change of the fiscal year, with the period from the end of the old fiscal year
_TRANSITION_REPORT_TYPES = ("10-KT", "10-KT/A", "10-QT", "10-QT/A")
_YEAR_TO_DATE_REPORT_TYPES = (
    *_QF_REPORT_TYPES,
    *_TRANSITION_REPORT_TYPES,
    *_FOREIGN_ANNUAL_REPORT_TYPES,
)
_YEAR_TO_DATE_ANNUAL_REPORT_TYPES = (*_LTM_ANNUAL_REPORT_TYPES, "10-KT", "10-KT/A")
_AMORTIZATION_REPORT_TYPES = (*_YEAR_REPORT_TYPES, *_QUARTER_REPORT_TYPES)
_AMORTIZATION_HALF_YEAR_DAYS = (150, 210)
_AMORTIZATION_THREE_QUARTER_DAYS = (240, 310)
_HISTORY_QUARTER_DAYS = (80, 120)
_HISTORY_HALF_YEAR_DAYS = (150, 200)
_HISTORY_THREE_QUARTER_DAYS = (250, 290)
_YEAR_TO_DATE_DAYS = (75, 340)
_YEAR_AGO = dt.timedelta(days=365)
_SAME_END_TOLERANCE = dt.timedelta(days=7)
_SAME_LENGTH_DAYS = 7
_ONE_DAY = dt.timedelta(days=1)


def _report_date_group_key(fact: SecFact) -> str:
    return fact["report_date"]


def _period_second_item(fact: SecFact) -> str:
    return _period(fact)[1]


def _ltm_series(points: list[Point]) -> SeriesDict:
    return {item[1].date().isoformat(): item[0] for item in reversed(points)}


def _quarter_series(quarters: list[QuarterPoint]) -> SeriesDict:
    return {q[1]: q[0] for q in reversed(quarters)}


def _within(length: float, bounds: tuple[int, int]) -> bool:
    return bounds[0] < length < bounds[1]


def _is_reported(fact: SecFact, report_types: Collection[str], bounds: tuple[int, int]) -> bool:
    length = fact["period_length"]
    return (
        fact["value"] is not None
        and length is not None
        and fact["report_type"] in report_types
        and _within(length, bounds)
    )


def _is_non_year_fact(fact: SecFact) -> bool:
    length = fact["period_length"]
    return fact["value"] is not None and length is not None and not _within(length, _YEAR_DAYS)


def _ends_at_year_end(quarter_fact: SecFact, year_fact: SecFact) -> bool:
    last_q_date = _parse_day(_period(quarter_fact)[1])
    last_k_date = _parse_day(_period(year_fact)[1])
    return (
        (last_k_date - _YEAR_END_QUARTER_TOLERANCE)
        <= last_q_date
        <= (last_k_date + _YEAR_END_QUARTER_TOLERANCE)
    )


def _annualize_quarters(quarters: list[QuarterPoint]) -> list[Point]:
    annualized_data: list[Point] = []
    window: deque[float | None] = deque(maxlen=_QUARTERS_PER_YEAR)
    previous_date: dt.datetime | None = None

    for quarter_value, date_str in sorted(quarters, key=lambda x: x[1]):
        report_date = _parse_day(date_str)
        if (
            previous_date is not None
            and (report_date - previous_date).days > IndicatorUtils.BORDER_QUARTER_DAYS
        ):
            window.clear()
        previous_date = report_date

        window.append(quarter_value)
        if len(window) == _QUARTERS_PER_YEAR:
            total_for_quarter = 0.0
            for window_value in window:
                if window_value is not None and not math.isnan(window_value):
                    total_for_quarter += window_value
            annualized_data.append([np.float64(total_for_quarter), report_date])

    return annualized_data


def _significant_digits(value: float | None) -> int:
    if value is None or not math.isfinite(value):
        return -1
    return len(str(abs(int(round(value)))).rstrip("0"))


def _most_precise_per_period(facts: list[SecFact]) -> list[SecFact]:
    """A report may give one period twice, exact and rounded: the most significant digits win,
    the last fact on a tie."""
    keys = [_period_key(fact) for fact in facts]
    kept: list[SecFact] = []
    kept_key: list[str] | None = None
    for position in sorted(range(len(facts)), key=keys.__getitem__):
        fact = facts[position]
        key = keys[position]
        if (
            kept
            and key == kept_key
            and fact.get("segment") is None
            and kept[-1].get("segment") is None
        ):
            if _significant_digits(fact["value"]) >= _significant_digits(kept[-1]["value"]):
                kept[-1] = fact
        else:
            kept.append(fact)
            kept_key = key
    return kept


def _ltm_annual_facts(fact_data: list[SecFact]) -> list[SecFact]:
    return [fact for fact in fact_data if fact["report_type"] in _LTM_ANNUAL_REPORT_TYPES]


def _first_value_of_the_first_period(facts: Iterable[SecFact]) -> float | None:
    period: list[str] | None = None
    for fact in facts:
        if period is None:
            period = _period_key(fact)
        elif _period_key(fact) != period:
            break
        if fact["value"] is not None:
            return fact["value"]
    return None


_REPORT_TYPE = operator.itemgetter("report_type")
_FOREIGN_ANNUAL_REPORT_TYPE_SET = frozenset(_FOREIGN_ANNUAL_REPORT_TYPES)


def _foreign_annual_days(facts: Collection[SecFact]) -> frozenset[dt.date]:
    if _FOREIGN_ANNUAL_REPORT_TYPE_SET.isdisjoint(map(_REPORT_TYPE, facts)):
        return frozenset()
    report_dates = {
        fact["report_date"]
        for fact in facts
        if fact["report_type"] in _FOREIGN_ANNUAL_REPORT_TYPES
    }
    return frozenset(_parse_day(report_date).date() for report_date in report_dates)


_CURRENCY_PREFIX = "iso4217:"
_USD = "iso4217:USD"


def _currency(unit: str | list[str] | None) -> str:
    if isinstance(unit, str):
        return unit if unit.startswith(_CURRENCY_PREFIX) else ""
    currencies = [part for part in unit or () if part.startswith(_CURRENCY_PREFIX)]
    if _USD in currencies:
        return _USD
    return currencies[0] if currencies else ""


def _one_currency(*facts: SecFact) -> str | None:
    found = ""
    for fact in facts:
        currency = _currency(fact.get("unit"))
        if currency and currency != found:
            if found:
                return None
            found = currency
    return found


def _period_end(fact: SecFact) -> dt.datetime:
    return _parse_day(_period_key(fact)[-1])


def _is_near(moment: dt.datetime, target: dt.datetime) -> bool:
    return abs(moment - target) <= _SAME_END_TOLERANCE


_SEGMENT_OF = operator.methodcaller("get", "segment")


def _without_segment(facts: Iterable[SecFact]) -> list[SecFact]:
    return [f for f in itertools.filterfalse(_SEGMENT_OF, facts) if f.get("segment") is None]


def _year_to_date_facts(facts: Iterable[SecFact], with_value: bool = True) -> list[SecFact]:
    usable = [
        fact
        for fact in facts
        if fact.get("segment") is None
        and (fact["value"] is not None) == with_value
        and fact["period_length"] is not None
        and isinstance(fact["period"], list)
        and fact["report_type"] in _YEAR_TO_DATE_REPORT_TYPES
    ]
    return sorted(usable, key=_report_key)


def _transition_period(
    report: list[SecFact], ends: list[dt.datetime], end: dt.datetime
) -> _TransitionPeriod | None:
    """(start, end, value) of the longest period shorter than a year that ends at the end of a
    transition report (a change of the fiscal year); None without one."""
    periods = [
        fact
        for fact, moment in zip(report, ends, strict=True)
        if moment == end and _within(_length(fact), _YEAR_TO_DATE_DAYS)
    ]
    if not periods:
        return None
    longest = max(periods, key=_length)
    start = _parse_day(_period_key(longest)[0])
    return (start, end, _value(longest), _currency(longest.get("unit")))


def _transition_years(
    report: list[SecFact],
    ends: list[dt.datetime],
    transitions: list[_TransitionPeriod],
    years: list[_Year],
) -> list[_Year]:
    """The years that end with a transition period without a year of their own: the transition
    period plus the period of the report that ends the day before it starts, their lengths making
    a year (the first 10-Q of the new fiscal year gives it as the prior year-to-date period)."""
    found: list[_Year] = []
    for start, end, value, currency in transitions:
        if any(_is_near(day, end) for day, _, _ in (*years, *found)):
            continue
        before = [
            fact
            for fact, moment in zip(report, ends, strict=True)
            if _is_near(moment, start - _ONE_DAY)
            and _within(_length(fact) + (end - start).days, _YEAR_DAYS)
        ]
        if not before:
            continue
        before_currency = _currency(before[-1].get("unit"))
        if currency and before_currency and currency != before_currency:
            continue
        found.append((end, value + _value(before[-1]), currency or before_currency))
    return found


def _report_key(fact: SecFact) -> PeriodKey:
    return (
        fact["report_date"][:10],
        fact["report_type"] not in _LTM_ANNUAL_REPORT_TYPES,
        fact["report_id"],
    )


def _ltm_of_quarter_report(
    report: list[SecFact],
    ends: list[dt.datetime],
    earlier: list[SecFact],
    earlier_ends: list[dt.datetime],
    end: dt.datetime,
    years: list[_Year],
) -> float | None:
    """The year that ends the day before the year-to-date period of the report, plus this period,
    less the same period a year before; None without a part or with parts in different
    currencies."""
    year_to_date = [
        fact
        for fact, moment in zip(report, ends, strict=True)
        if moment == end and _within(_length(fact), _YEAR_TO_DATE_DAYS)
    ]
    if not year_to_date:
        return None
    current = max(year_to_date, key=_length)
    year_end = _parse_day(_period_key(current)[0]) - dt.timedelta(days=1)
    a_year_ago = end - _YEAR_AGO
    length = _length(current)

    def last_a_year_before(facts: list[SecFact], moments: list[dt.datetime]) -> SecFact | None:
        for position in range(len(facts) - 1, -1, -1):
            if (
                _is_near(moments[position], a_year_ago)
                and abs(_length(facts[position]) - length) <= _SAME_LENGTH_DAYS
            ):
                return facts[position]
        return None

    # the comparative column of the report; without it, the value as an earlier report gave it
    prior = last_a_year_before(report, ends)
    if prior is None:
        prior = last_a_year_before(earlier, earlier_ends)
    year = [
        (value, currency) for year_day, value, currency in years if _is_near(year_day, year_end)
    ]
    if prior is None or not year:
        return None
    year_value, year_currency = year[-1]
    currency = _one_currency(current, prior)
    if currency is None or (currency and year_currency and currency != year_currency):
        return None
    return year_value + _value(current) - _value(prior)


def _length(fact: SecFact) -> float:
    length = fact["period_length"]
    if length is None:
        raise TypeError("The period length of the fact is missing.")
    return length


def _value(fact: SecFact) -> float:
    value = fact["value"]
    if value is None:
        raise TypeError("The value of the fact is missing.")
    return value


def _ffill_time(xarr: xr.DataArray) -> xr.DataArray:
    return xarr.ffill("time")


class IndicatorUtils:
    BORDER_MAX_GAP_DAYS: ClassVar[int] = 380
    # a 20-F or a 40-F is filed up to 4 months after the year end, not 3
    BORDER_FOREIGN_MAX_GAP_DAYS: ClassVar[int] = 460
    BORDER_QUARTER_DAYS: ClassVar[int] = 120

    @staticmethod
    def _key_for_fact(fact: SecFact) -> str:
        period = fact.get("period", "")
        period_str = " ".join(period) if isinstance(period, list) else period
        return f"{period_str} {fact['report_type']} {fact['period_length']}"

    @staticmethod
    def _accumulate_by_key(facts_in_report: list[SecFact]) -> list[SecFact]:
        accumulated_dict: dict[str, SecFact] = {}
        totals: dict[str, float] = {}
        for fact in facts_in_report:
            value = fact.get("value", 0)
            if value is None:
                continue
            key = IndicatorUtils._key_for_fact(fact)
            if key in accumulated_dict:
                totals[key] = totals[key] + value
                accumulated_dict[key] = {**accumulated_dict[key], "value": totals[key]}
            else:
                accumulated_dict[key] = fact
                totals[key] = value
        return list(accumulated_dict.values())

    @staticmethod
    def get_restored_by_segment(facts_in_report: list[SecFact]) -> list[SecFact]:
        no_segment_fact = [fact for fact in facts_in_report if fact.get("segment") is None]
        return no_segment_fact or IndicatorUtils._accumulate_by_key(facts_in_report)

    @staticmethod
    def _gap_zero_date_after(previous_day: dt.datetime, max_gap_days: int) -> dt.datetime:
        return previous_day + dt.timedelta(days=max_gap_days)

    @staticmethod
    def _gap_days_after(
        previous_day: dt.datetime, max_gap_days: int, foreign_days: Collection[dt.date]
    ) -> int:
        if foreign_days and previous_day.date() in foreign_days:
            return max(max_gap_days, IndicatorUtils.BORDER_FOREIGN_MAX_GAP_DAYS)
        return max_gap_days

    @staticmethod
    def _fill_series_gaps(
        series: list[Point], max_gap_days: int, foreign_days: Collection[dt.date] = frozenset()
    ) -> list[Point]:
        if not series:
            return []

        series.sort(key=lambda x: x[1])
        filled_series, previous_fact = [series[0]], series[0]

        for fact in series[1:]:
            gap_days = (fact[1] - previous_fact[1]).days
            limit = IndicatorUtils._gap_days_after(previous_fact[1], max_gap_days, foreign_days)
            if gap_days >= limit:
                restore_null_date = IndicatorUtils._gap_zero_date_after(previous_fact[1], limit)
                filled_series.append([0, restore_null_date])
            filled_series.append(fact)
            previous_fact = fact

        limit = IndicatorUtils._gap_days_after(filled_series[-1][1], max_gap_days, foreign_days)
        if (dt.datetime.today() - filled_series[-1][1]).days >= limit:
            restore_null_date = IndicatorUtils._gap_zero_date_after(filled_series[-1][1], limit)
            filled_series.append([0, restore_null_date])

        return filled_series

    @staticmethod
    def gap_zero_days(
        series: SeriesDict, foreign_days: Collection[dt.date] = frozenset()
    ) -> set[str]:
        """Days of the series that hold the zero _fill_series_gaps wrote, not a reported value."""
        days = sorted((_parse_day(day), day) for day in series)
        max_gap_days = IndicatorUtils.BORDER_MAX_GAP_DAYS
        zero_days: set[str] = set()
        for (previous, _), (moment, day) in itertools.pairwise(days):
            limit = IndicatorUtils._gap_days_after(previous, max_gap_days, foreign_days)
            gap_zero_date = IndicatorUtils._gap_zero_date_after(previous, limit)
            if series[day] == 0 and moment == gap_zero_date:
                zero_days.add(day)
        return zero_days

    @staticmethod
    def build_series_fill_gaps(
        fact_series_dict: list[Point], foreign_days: Collection[dt.date] = frozenset()
    ) -> list[Point]:
        return IndicatorUtils._fill_series_gaps(
            fact_series_dict, IndicatorUtils.BORDER_MAX_GAP_DAYS, foreign_days
        )

    @staticmethod
    def _merge_series(
        annuals: SeriesDict,
        quarters: list[Point],
        days_without_quarter: Collection[dt.datetime] = frozenset(),
    ) -> list[Point]:
        annual_points = {_parse_day(date_str): val for date_str, val in annuals.items()}
        replacing = {
            day: val
            for day, val in annual_points.items()
            if day in days_without_quarter or (val is not None and not math.isnan(val))
        }
        merged: list[Point] = [[replacing[q[1]], q[1]] if q[1] in replacing else q for q in quarters]
        quarter_dates = {q[1] for q in quarters}
        merged.extend(
            [val, day] for day, val in annual_points.items() if day not in quarter_dates
        )
        return merged

    @staticmethod
    def build_ltm_with_remove_gaps(
        quarter_all: list[QuarterPoint],
        annual_all: SeriesDict,
        foreign_days: Collection[dt.date] = frozenset(),
    ) -> list[Point]:
        annualized_data = _annualize_quarters(quarter_all)
        days_without_quarter = {
            _parse_day(day) for value, day in quarter_all if value is None or math.isnan(value)
        }
        merged_data = IndicatorUtils._merge_series(
            annual_all, annualized_data, days_without_quarter
        )
        return IndicatorUtils._fill_series_gaps(
            merged_data, IndicatorUtils.BORDER_MAX_GAP_DAYS, foreign_days
        )

    @staticmethod
    def get_filtered(
        all_facts: Iterable[SecFact],
        facts_names: Collection[str],
        count_days_for_remove_old_period: int = _OLD_PERIOD_DAYS,
    ) -> list[SecFact]:
        matching_facts = [fact for fact in all_facts if fact["fact_name"] in facts_names]
        valid_facts: list[SecFact] = []
        days: dict[str, dt.datetime] = {}
        for fact in matching_facts:
            period = fact.get("period")

            if not isinstance(period, (str, list)):
                continue

            report_date = fact["report_date"]
            period_end = period if isinstance(period, str) else period[1]
            report_date_time = days.get(report_date)
            if report_date_time is None:
                report_date_time = days[report_date] = _parse_day(report_date)
            period_end_time = days.get(period_end)
            if period_end_time is None:
                period_end_time = days[period_end] = _parse_day(period_end)

            if (report_date_time - period_end_time).days < count_days_for_remove_old_period:
                valid_facts.append(fact)
        return valid_facts

    @staticmethod
    def get_ltm_amortization(fact_name: str, all_facts: Iterable[SecFact]) -> SeriesDict:
        facts = sorted(
            IndicatorUtils.get_filtered(all_facts, [fact_name]), key=lambda f: f["report_date"]
        )
        groups = itertools.groupby(facts, lambda f: f["report_date"])

        result: list[tuple[float | None, str]] = []
        last_year_value: float | None = None

        for g in groups:
            facts_in_report = list(g[1])
            filtered_facts_in_report = IndicatorUtils.get_restored_by_segment(facts_in_report)

            report_date = _parse_day(g[0]).date().isoformat()
            facts_in_report_sorted = _most_precise_per_period(filtered_facts_in_report)
            if not facts_in_report_sorted:
                continue

            current = facts_in_report_sorted[-1]

            if current["report_type"] not in _AMORTIZATION_REPORT_TYPES:
                continue

            if _is_reported(current, _YEAR_REPORT_TYPES, _YEAR_DAYS):
                last_year_value = current["value"]
                result.append((last_year_value, report_date))
                continue

            if last_year_value is None:
                continue

            quarter_facts = [fact for fact in facts_in_report_sorted if _is_non_year_fact(fact)]
            if not quarter_facts:
                continue

            if len(quarter_facts) == 1:
                last_year_value = 0
                result.append((current["value"], report_date))
                continue

            previous = quarter_facts[-2]
            current_value = current["value"]
            previous_value = previous["value"]

            if (
                current_value is not None
                and previous_value is not None
                and any(
                    _is_reported(current, _QUARTER_REPORT_TYPES, bounds)
                    and _is_reported(previous, _QUARTER_REPORT_TYPES, bounds)
                    for bounds in (
                        _QUARTER_DAYS,
                        _AMORTIZATION_HALF_YEAR_DAYS,
                        _AMORTIZATION_THREE_QUARTER_DAYS,
                    )
                )
            ):
                dif = last_year_value + current_value - previous_value
                result.append((dif, report_date))
                continue

            result.append((np.nan, report_date))

        return {item[1]: item[0] for item in reversed(result)}

    @staticmethod
    def get_ltm_from_year_to_date(
        all_facts: Iterable[SecFact], fill_gaps: bool = True
    ) -> SeriesDict:
        """LTM on the report days from the facts without segment: the year of a 10-K, a 20-F or a
        40-F; in a 10-Q, the year before plus the year-to-date value less the same value a year
        before."""
        years: list[_Year] = []
        transitions: list[_TransitionPeriod] = []
        points: list[Point] = []
        foreign_days: set[dt.date] = set()
        last_end: dt.datetime | None = None
        earlier: list[SecFact] = []
        earlier_ends: list[dt.datetime] = []
        all_facts = list(all_facts)
        ends_without_value: dict[PeriodKey, dt.datetime] = {}
        for fact in _year_to_date_facts(all_facts, with_value=False):
            key = _report_key(fact)
            moment = _period_end(fact)
            ends_without_value[key] = max(ends_without_value.get(key, moment), moment)
        for key, group in itertools.groupby(_year_to_date_facts(all_facts), _report_key):
            day = key[0]
            report = _most_precise_per_period(list(group))
            ends = [_period_end(fact) for fact in report]
            earlier.extend(report)
            earlier_ends.extend(ends)
            years.extend(
                (moment, _value(fact), _currency(fact.get("unit")))
                for fact, moment in zip(report, ends, strict=True)
                if _within(_length(fact), _YEAR_DAYS)
            )
            end = max(ends)
            newest = max(end, ends_without_value.get(key, end))
            if last_end is not None and newest < last_end:
                continue
            last_end = newest
            if newest > end:
                continue
            year_facts = [
                fact
                for fact, moment in zip(report, ends, strict=True)
                if moment == end and _within(_length(fact), _YEAR_DAYS)
            ]
            report_type = report[0]["report_type"]
            if year_facts and report_type in _YEAR_TO_DATE_ANNUAL_REPORT_TYPES:
                points.append([_value(year_facts[-1]), _parse_day(day)])
                if report_type in _FOREIGN_ANNUAL_REPORT_TYPES:
                    foreign_days.add(_parse_day(day).date())
                continue
            if report_type in _FOREIGN_ANNUAL_REPORT_TYPES:
                continue
            years.extend(_transition_years(report, ends, transitions, years))
            # a 10-Q with a year ending at its end (the last twelve months) is taken as any 10-Q
            value = _ltm_of_quarter_report(report, ends, earlier, earlier_ends, end, years)
            if value is not None:
                points.append([value, _parse_day(day)])
            if report_type in _TRANSITION_REPORT_TYPES:
                transition = _transition_period(report, ends, end)
                if transition is not None:
                    transitions.append(transition)
        filled = (
            IndicatorUtils.build_series_fill_gaps(points, foreign_days) if fill_gaps else points
        )
        return {point[1].date().isoformat(): point[0] for point in filled}


class IndicatorBuilder:
    def __init__(self, alias: str, facts: list[str], use_report_date: bool) -> None:
        self.facts: list[str] = facts
        self.alias: str = alias
        self.use_report_date: bool = use_report_date
        self.sort_key: Callable[[SecFact], PeriodKey]
        self.group_key: Callable[[SecFact], str]

        if self.use_report_date:
            self.sort_key = self._report_sort_key
            self.group_key = _report_date_group_key
        else:
            self.sort_key = self._period_sort_key
            self.group_key = _period_second_item

    def _report_sort_key(self, fact: SecFact) -> PeriodKey:
        return (
            fact["report_date"],
            _period_key(fact),
            fact["report_id"],
            -self.facts.index(fact["fact_name"]),
        )

    def _period_sort_key(self, fact: SecFact) -> PeriodKey:
        return (
            _period_key(fact),
            fact["report_date"],
            fact["report_id"],
            -self.facts.index(fact["fact_name"]),
        )

    def build_series_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        raise NotImplementedError("Method must be implemented in child class.")


class InstantIndicatorBuilder(IndicatorBuilder):
    def __init__(
        self,
        alias: str,
        facts: list[str],
        use_report_date: bool,
        build_strategy: InstantStrategy | None = None,
    ) -> None:
        super().__init__(alias, facts, use_report_date)
        self.build: InstantStrategy = build_strategy or IndicatorUtils.build_series_fill_gaps

    def _report_facts(self, fact_data: list[SecFact]) -> list[tuple[dt.datetime, SecFact]]:
        fact_data.sort(key=self.sort_key, reverse=True)
        return [
            (_parse_day(report_key), IndicatorUtils.get_restored_by_segment(list(group))[0])
            for report_key, group in itertools.groupby(fact_data, self.group_key)
        ]

    def build_series_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        if not fact_data:
            return {}

        series_: list[Point] = [(fact["value"], day) for day, fact in self._report_facts(fact_data)]
        if self.build is IndicatorUtils.build_series_fill_gaps:
            restore = IndicatorUtils.build_series_fill_gaps(
                series_, _foreign_annual_days(fact_data)
            )
        else:
            restore = self.build(series_)
        return {g[1].strftime("%Y-%m-%d"): g[0] for g in restore}

    def build_period_dict(self, fact_data: list[SecFact]) -> dict[str, dt.datetime]:
        """Report day -> end of the period of the fact whose value build_series_dict takes.

        Reports without a value are left out, as their NaN does not replace the forward-filled value.
        """
        reported = [
            (day, _parse_day(_period_key(fact)[-1]))
            for day, fact in self._report_facts(fact_data)
            if fact["value"] is not None
        ]
        return {day.strftime("%Y-%m-%d"): period for day, period in sorted(reported)}


class PeriodIndicatorBuilder(IndicatorBuilder):
    PERIOD_LENGTHS: ClassVar[dict[str, tuple[int, int]]] = {
        "qf": (80, 100),
        "saf": (170, 190),
        "af": (355, 375),
    }

    def __init__(
        self,
        alias: str,
        facts: list[str],
        use_report_date: bool,
        periods: str,
        build_ltm_strategy: PeriodStrategy | None = None,
    ) -> None:
        super().__init__(alias, facts, use_report_date)
        self.periods: str = periods
        self.build_ltm: PeriodStrategy = (
            build_ltm_strategy or IndicatorUtils.build_ltm_with_remove_gaps
        )

    def build_series_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        fact_data.sort(key=self.sort_key, reverse=True)

        if self.periods == "ltm":
            return self._process_ltm_data(fact_data)
        if self.periods == "qf":
            return self._get_quarters_dict(fact_data)
        if self.periods == "af":
            return self._get_annual_dict(fact_data)
        raise ValueError(f"Unsupported periods value: {self.periods}")

    def _process_ltm_data(self, fact_data: list[SecFact]) -> SeriesDict:
        quarter_data = self._build_series_qf(fact_data)
        annual_data = self.build_ltm_annual_dict(fact_data)
        return _ltm_series(self.build_ltm_points(quarter_data, annual_data, fact_data))

    def build_ltm_points(
        self, quarters: list[QuarterPoint], annual: SeriesDict, fact_data: list[SecFact]
    ) -> list[Point]:
        if self.build_ltm is IndicatorUtils.build_ltm_with_remove_gaps:
            foreign_days = _foreign_annual_days(_ltm_annual_facts(fact_data))
            return IndicatorUtils.build_ltm_with_remove_gaps(quarters, annual, foreign_days)
        return self.build_ltm(quarters, annual)

    def build_quarter_points(self, fact_data: list[SecFact]) -> list[QuarterPoint]:
        return self._build_series_qf(fact_data)

    def build_annual_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        return self._get_annual_dict(fact_data)

    def build_ltm_annual_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        return self._get_annual_dict(_ltm_annual_facts(fact_data))

    def _get_annual_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        annual = [
            f
            for f in fact_data
            if f["period_length"] is not None
            and _within(f["period_length"], _YEAR_DAYS)
            and f.get("segment") is None
        ]
        groups = itertools.groupby(annual, self.group_key)
        return {key: _first_value_of_the_first_period(group) for key, group in groups}

    def _get_quarters_dict(self, fact_data: list[SecFact]) -> SeriesDict:
        q_values = self._build_series_qf(fact_data)
        return _quarter_series(q_values)

    def _build_series_qf(self, fact_data: list[SecFact]) -> list[QuarterPoint]:
        reports_all = sorted(fact_data, key=self.sort_key)
        points: list[QuarterPoint] = []
        history_entries: list[tuple[str | list[str], float]] = []
        history = _QuarterHistory(history_entries)

        for report_date, group in itertools.groupby(reports_all, self.group_key):
            quarters: list[tuple[SecFact, float]] = []
            years: list[tuple[SecFact, float]] = []

            quarter_without_value: dt.datetime | None = None
            year_without_value: dt.datetime | None = None

            for fact in IndicatorUtils.get_restored_by_segment(list(group)):
                value = fact["value"]
                length = fact["period_length"]
                if value is None:
                    if length is None or fact["report_type"] not in _QF_REPORT_TYPES:
                        continue
                    end = _period_end(fact)
                    if _within(length, _QUARTER_DAYS):
                        quarter_without_value = max(quarter_without_value or end, end)
                    elif _within(length, _YEAR_DAYS):
                        year_without_value = max(year_without_value or end, end)
                    continue
                history_entries.append((_period(fact), value))
                if length is None or fact["report_type"] not in _QF_REPORT_TYPES:
                    continue
                if _within(length, _QUARTER_DAYS):
                    quarters.append((fact, value))
                elif _within(length, _YEAR_DAYS):
                    years.append((fact, value))

            if quarter_without_value is not None:
                quarters = [q for q in quarters if _period_end(q[0]) >= quarter_without_value]
            if year_without_value is not None:
                years = [y for y in years if _period_end(y[0]) >= year_without_value]

            point_value: float
            if years:
                year_fact, year_value = years[-1]
                first_k_date = _parse_day(_period(year_fact)[0])
                if not points:
                    point_value = year_value / _QUARTERS_PER_YEAR
                else:
                    previous_report_date = _parse_day(points[-1][1])
                    days_diff = (_parse_day(report_date) - previous_report_date).days
                    if (
                        quarters
                        and days_diff <= _YEAR_GAP_DAYS
                        and _ends_at_year_end(quarters[-1][0], year_fact)
                    ):
                        point_value = quarters[-1][1]
                    else:
                        point_value = year_value - history.previous_3_quarters(
                            first_k_date, year_value
                        )
            elif quarters:
                point_value = quarters[-1][1]
            else:
                point_value = np.nan
            points.append([point_value, report_date])

        return points


_SHARED_PERIODS = ("ltm", "qf", "af")


class _SharedPeriodSeries:
    def __init__(self, builder: PeriodIndicatorBuilder, fact_data: list[SecFact]) -> None:
        fact_data.sort(key=builder.sort_key, reverse=True)
        self._builder: PeriodIndicatorBuilder = builder
        self._facts: list[SecFact] = fact_data
        self._quarters: list[QuarterPoint] | None = None
        self._series: dict[str, SeriesDict] = {}

    def get(self, periods: str) -> SeriesDict:
        if periods not in self._series:
            self._series[periods] = self._compute(periods)
        return dict(self._series[periods])

    def _quarter_data(self) -> list[QuarterPoint]:
        if self._quarters is None:
            self._quarters = self._builder.build_quarter_points(self._facts)
        return self._quarters

    def _compute(self, periods: str) -> SeriesDict:
        if periods == "ltm":
            quarters = self._quarter_data()
            annual = self._builder.build_ltm_annual_dict(self._facts)
            return _ltm_series(self._builder.build_ltm_points(quarters, annual, self._facts))
        if periods == "qf":
            return _quarter_series(self._quarter_data())
        return self._builder.build_annual_dict(self._facts)


_MICROSECONDS_PER_DAY = 86_400_000_000
_NEAR_WINDOW = (10 * _MICROSECONDS_PER_DAY, 10 * _MICROSECONDS_PER_DAY)
_SECOND_WINDOW = (110 * _MICROSECONDS_PER_DAY, 70 * _MICROSECONDS_PER_DAY)
_THIRD_WINDOW = (210 * _MICROSECONDS_PER_DAY, 150 * _MICROSECONDS_PER_DAY)


def _microseconds(moment: dt.datetime) -> int:
    seconds = moment.toordinal() * 86_400 + moment.hour * 3_600 + moment.minute * 60 + moment.second
    return seconds * 1_000_000 + moment.microsecond


def _average_remainder(val: float, *args: float) -> float:
    return (val - sum(args)) / len(args)


def _in_window(offset: int, window: tuple[int, int]) -> bool:
    return -window[0] < offset < window[1]


@dataclass(slots=True)
class _QuarterSlots:
    q1: float | None = None
    q2: float | None = None
    q3: float | None = None
    q12: float | None = None
    q23: float | None = None
    q123: float | None = None
    remaining: int = 6

    def collect(self, length: int, offset: int, value: float) -> None:
        if _within(length, _HISTORY_QUARTER_DAYS):
            self._collect_quarter(offset, value)
        elif _within(length, _HISTORY_HALF_YEAR_DAYS):
            self._collect_half_year(offset, value)
        elif _within(length, _HISTORY_THREE_QUARTER_DAYS):
            self._collect_three_quarters(offset, value)

    def _collect_quarter(self, offset: int, value: float) -> None:
        if self.q1 is None and _in_window(offset, _NEAR_WINDOW):
            self.q1 = value
            self.remaining -= 1
        if self.q2 is None and _in_window(offset, _SECOND_WINDOW):
            self.q2 = value
            self.remaining -= 1
        if self.q3 is None:
            self.q3 = value
            self.remaining -= 1

    def _collect_half_year(self, offset: int, value: float) -> None:
        if self.q12 is None and _in_window(offset, _NEAR_WINDOW):
            self.q12 = value
            self.remaining -= 1
        if self.q23 is None and _in_window(offset, _SECOND_WINDOW):
            self.q23 = value
            self.remaining -= 1

    def _collect_three_quarters(self, offset: int, value: float) -> None:
        if self.q123 is None and _in_window(offset, _NEAR_WINDOW):
            self.q123 = value
            self.remaining -= 1

    def _known_quarters(self) -> tuple[float, ...]:
        if self.q1:
            return (self.q1, self.q2 or 0, self.q3 or 0)
        if self.q12:
            return (self.q12, self.q3 or 0)
        if self.q2:
            return (self.q2, self.q3 or 0)
        if self.q23:
            return (self.q23,)
        if self.q3:
            return (self.q3,)
        return ()

    def estimate(self, val: float) -> float:
        if self.q123:
            return self.q123
        known = self._known_quarters()
        if not known:
            return val / _QUARTERS_PER_YEAR
        return _average_remainder(val, *known)


class _QuarterHistory:
    def __init__(self, entries: list[tuple[str | list[str], float]]) -> None:
        self._entries: list[tuple[str | list[str], float]] = entries
        self._starts: list[int] = []
        self._lengths: list[int] = []

    def _parse_next(self) -> None:
        period = self._entries[len(self._starts)][0]
        start = _microseconds(_parse_day(period[0]))
        end = _microseconds(_parse_day(period[1]))
        self._starts.append(start)
        self._lengths.append((end - start) // _MICROSECONDS_PER_DAY)

    def previous_3_quarters(self, start_time: dt.datetime, val: float) -> float:
        moment = _microseconds(start_time)
        starts = self._starts
        lengths = self._lengths
        slots = _QuarterSlots()

        for index, entry in enumerate(self._entries):
            if index == len(starts):
                self._parse_next()
            offset = moment - starts[index]
            if not -_THIRD_WINDOW[0] < offset < _THIRD_WINDOW[1]:
                continue
            slots.collect(lengths[index], offset, entry[1])
            if slots.remaining == 0:
                break

        return slots.estimate(val)


def previous_3_quarters(
    full_list: list[tuple[str | list[str], float]], start_time: dt.datetime, val: float
) -> float:
    return _QuarterHistory(full_list).previous_3_quarters(start_time, val)


standard_indicator_builders: list[IndicatorBuilder] = [
    InstantIndicatorBuilder("assets", ["us-gaap:Assets"], True),
    InstantIndicatorBuilder("assets_curr", ["us-gaap:AssetsCurrent"], True),
    InstantIndicatorBuilder("equity", ["us-gaap:StockholdersEquity"], True),
    InstantIndicatorBuilder("liabilities", ["us-gaap:Liabilities"], True),
    InstantIndicatorBuilder("liabilities_curr", ["us-gaap:LiabilitiesCurrent"], True),
    InstantIndicatorBuilder("market_cap", ["us-gaap:CapitalizationLongtermDebtAndEquity"], True),
    InstantIndicatorBuilder("debt_lt", ["us-gaap:LongTermDebt"], True),
    InstantIndicatorBuilder("debt_st", ["us-gaap:ShortTermBorrowings"], True),
    InstantIndicatorBuilder("goodwill", ["us-gaap:Goodwill"], True),
    InstantIndicatorBuilder("inventory", ["us-gaap:InventoryNet"], True),
    InstantIndicatorBuilder(
        "ivestment_short_term",
        ["us-gaap:AvailableForSaleSecuritiesCurrent", "us-gaap:MarketableSecuritiesCurrent"],
        True,
    ),
    InstantIndicatorBuilder("invested_capital", ["us-gaap:MarketableSecurities"], True),
    InstantIndicatorBuilder(
        "shares", ["us-gaap:CommonStockSharesOutstanding", "us-gaap:CommonStockSharesIssued"], True
    ),
    InstantIndicatorBuilder("ppent", ["us-gaap:PropertyPlantAndEquipmentNet"], True),
    InstantIndicatorBuilder(
        "cash_equivalent", ["us-gaap:CashAndCashEquivalentsAtCarryingValue"], True
    ),
    PeriodIndicatorBuilder(
        "sales_revenue",
        [
            "us-gaap:SalesRevenueGoodsNet",
            "us-gaap:SalesRevenueNet",
            "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
        ],
        True,
        "ltm",
    ),
    PeriodIndicatorBuilder("total_revenue", ["us-gaap:Revenues"], True, "ltm"),
    PeriodIndicatorBuilder(
        "capex", ["us-gaap:CapitalExpenditureDiscontinuedOperations"], True, "ltm"
    ),
    PeriodIndicatorBuilder(
        "cashflow_op",
        [
            "us-gaap:OtherOperatingActivitiesCashFlowStatement",
            "us-gaap:NetCashProvidedByUsedInOperatingActivities",
            "us-gaap:NetCashProvidedByUsedInOperatingActivitiesContinuingOperations",
        ],
        True,
        "ltm",
    ),
    PeriodIndicatorBuilder(
        "cogs",
        ["us-gaap:CostOfGoodsAndServicesSold", "us-gaap:CostOfGoodsSold", "us-gaap:CostOfRevenue"],
        True,
        "ltm",
    ),
    PeriodIndicatorBuilder("divs", ["us-gaap:Dividends"], True, "ltm"),
    PeriodIndicatorBuilder(
        "eps", ["us-gaap:EarningsPerShareDiluted", "us-gaap:EarningsPerShare"], True, "ltm"
    ),
    PeriodIndicatorBuilder("income", ["us-gaap:NetIncomeLoss"], True, "ltm"),
    PeriodIndicatorBuilder("interest_expense", ["us-gaap:InterestExpense"], True, "ltm"),
    PeriodIndicatorBuilder("operating_expense", ["us-gaap:OperatingExpenses"], True, "ltm"),
    PeriodIndicatorBuilder("operating_income", ["us-gaap:OperatingIncomeLoss"], True, "ltm"),
    PeriodIndicatorBuilder("rd_expense", ["us-gaap:ResearchAndDevelopmentExpense"], True, "ltm"),
    PeriodIndicatorBuilder(
        "retained_earnings", ["us-gaap:PostconfirmationRetainedEarningsDeficit"], True, "ltm"
    ),
    PeriodIndicatorBuilder("sales_ps", ["us-gaap:EarningsPerShareBasic"], True, "ltm"),
    PeriodIndicatorBuilder(
        "sga_expense", ["us-gaap:SellingGeneralAndAdministrativeExpense"], True, "ltm"
    ),
]


def append_period_variants(
    builder_list: list[PeriodIndicatorBuilder], s: PeriodIndicatorBuilder
) -> list[PeriodIndicatorBuilder]:
    return [
        *builder_list,
        PeriodIndicatorBuilder(s.alias + "_ltm", s.facts, s.use_report_date, "ltm"),
        PeriodIndicatorBuilder(s.alias + "_af", s.facts, s.use_report_date, "af"),
        PeriodIndicatorBuilder(s.alias + "_qf", s.facts, s.use_report_date, "qf"),
    ]


additional_builders: list[PeriodIndicatorBuilder] = [
    variant
    for base in standard_indicator_builders
    if isinstance(base, PeriodIndicatorBuilder)
    for variant in append_period_variants([], base)
]

standard_indicator_builders.extend(additional_builders)


def load_indicators(
    assets: Sequence[AssetInfo],
    time_coord: xr.DataArray,
    standard_indicators: Collection[str] | None = None,
    builders: Iterable["IndicatorBuilder"] | None = None,
    start_date_offset: dt.timedelta | float = _DEFAULT_START_DATE_OFFSET,
    fill_strategy: Callable[[xr.DataArray], xr.DataArray] = _ffill_time,
) -> xr.DataArray | None:
    cik2id = {cik: a["id"] for a in assets if (cik := a.get("cik")) is not None}
    min_date = pd.Timestamp(time_coord.min().values.item()).to_pydatetime().date() - parse_tail(
        start_date_offset
    )
    max_date = pd.Timestamp(time_coord.max().values.item()).to_pydatetime().date()
    indicator_dicts = load_indicator_dicts(
        list(cik2id.keys()), standard_indicators, builders, min_date, max_date
    )

    fields: list[str] = []
    asset_ids: list[str] = []
    asset_positions: list[int] = []
    field_positions: list[int] = []
    dates: list[str] = []
    values: list[float | None] = []

    for cik, inds in indicator_dicts:
        if not asset_ids:
            fields = list(inds.keys())
        for field_position, series in enumerate(inds.values()):
            points = series if len(series) > 0 else {min_date.isoformat(): np.nan}
            asset_positions.extend(itertools.repeat(len(asset_ids), len(points)))
            field_positions.extend(itertools.repeat(field_position, len(points)))
            dates.extend(points.keys())
            values.extend(points.values())
        asset_ids.append(cik2id[cik])

    if len(asset_ids) == 0:
        return None

    if not all(str(day)[4:5] == "-" for day in dates):  # numpy reads "20200205" as a year
        date_values = pd.Index(dates).astype(time_coord.dtype).to_numpy()
    else:
        try:
            date_values = np.array(dates, dtype=time_coord.dtype)
        except ValueError:  # numpy rejects "2020-2-5"; pandas parsed it in the old code
            date_values = pd.Index(dates).astype(time_coord.dtype).to_numpy()
    time_values = np.array(time_coord.coords["time"].values, dtype="datetime64[ns]")
    if not pd.Index(time_values).is_unique:  # the old code aligned with xr.align, which refuses it
        raise ValueError(
            "cannot reindex or align along dimension 'time' because the (pandas) index has "
            "duplicate values"
        )
    # in the unit of time_coord ("datetime64[s]" stays "[s]"), as the old code aligned with it
    times = np.union1d(date_values, time_values).astype(time_coord.dtype, copy=False)
    cube = np.full((len(asset_ids), len(fields), len(times)), np.nan, dtype=np.float64)
    cube[
        np.array(asset_positions, dtype=np.intp),
        np.array(field_positions, dtype=np.intp),
        np.searchsorted(times, date_values),
    ] = np.array(values, dtype=np.float64)
    idc_arr = xr.DataArray(
        cube,
        dims=("asset", "field", "time"),
        coords={  # in the order the old code left them in .coords
            "field": pd.Index(fields, name="field"),
            "time": times,
            "asset": pd.Index(asset_ids, name="asset"),
        },
    )

    idc_arr = fill_strategy(idc_arr)
    idc_arr = idc_arr.sel(time=time_coord)

    idc_arr.name = "secgov_indicators"
    return idc_arr.transpose("time", "field", "asset")


secgov_load_indicators = deprecated_wrap(load_indicators)


def load_indicator_dicts(
    ciks: list[str],
    standard_indicators: Collection[str] | None = None,
    builders: Iterable["IndicatorBuilder"] | None = None,
    min_date: str | dt.date | None = None,
    max_date: str | dt.date | None = None,
    tail: dt.timedelta | float = DEFAULT_TAIL,
) -> Generator[tuple[str, dict[str, SeriesDict]]]:
    all_builders = list(builders or [])

    if standard_indicators is None:
        all_builders.extend(standard_indicator_builders)
    else:
        all_builders.extend(
            filter(lambda si: si.alias in standard_indicators, standard_indicator_builders)
        )

    fact_names = list(dict.fromkeys(fact for builder in all_builders for fact in builder.facts))

    for group in load_facts(
        ciks,
        fact_names,
        min_date=min_date,
        max_date=max_date,
        skip_segment=True,
        tail=tail,
        columns=[
            "cik",
            "report_id",
            "report_type",
            "report_date",
            "fact_name",
            "period",
            "period_length",
        ],
        group_by_cik=True,
    ):
        cik, facts_for_cik = group
        yield (cik, _build_cik_indicators(all_builders, facts_for_cik))


secgov_load_indicator_dicts = deprecated_wrap(load_indicator_dicts)


def _build_cik_indicators(
    builders: Iterable["IndicatorBuilder"], facts_for_cik: list[SecFact]
) -> dict[str, SeriesDict]:
    facts_by_name: dict[str, list[SecFact]] = {}
    for fact in facts_for_cik:
        if fact["period"] is not None:
            facts_by_name.setdefault(fact["fact_name"], []).append(fact)

    def facts_of(builder: "IndicatorBuilder") -> list[SecFact]:
        return [
            fact for name in dict.fromkeys(builder.facts) for fact in facts_by_name.get(name, ())
        ]

    shared: dict[tuple[tuple[str, ...], bool], _SharedPeriodSeries] = {}
    indicators: dict[str, SeriesDict] = {}
    for builder in builders:
        if type(builder) is InstantIndicatorBuilder:
            indicators[builder.alias] = builder.build_series_dict(facts_of(builder))
        elif (
            type(builder) is PeriodIndicatorBuilder
            and builder.periods in _SHARED_PERIODS
            and builder.build_ltm is IndicatorUtils.build_ltm_with_remove_gaps
        ):
            key = (tuple(builder.facts), builder.use_report_date)
            if key not in shared:
                shared[key] = _SharedPeriodSeries(builder, facts_of(builder))
            indicators[builder.alias] = shared[key].get(builder.periods)
        else:
            indicators[builder.alias] = builder.build_series_dict(
                [fact for fact in facts_for_cik if fact["fact_name"] in builder.facts]
            )
    return indicators
