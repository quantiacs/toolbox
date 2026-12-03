from qnt.data.common import *
import datetime
import warnings
from collections.abc import Callable, Collection, Generator, Hashable, Iterable, Sequence
from typing import List, TypedDict, Union  # noqa: F401  List, Union: names of the old module

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr

from qnt.data.secgov import SecFact, load_facts
from qnt.data.secgov_indicators import (
    AssetInfo,
    CustomLtmStrategy,
    IndicatorUtils,
    InstantIndicatorBuilder,
    InstantStrategy,
    PeriodIndicatorBuilder,
    PeriodStrategy,
    Point as Point,
    QuarterPoint as QuarterPoint,
    SeriesDict,
)
from qnt.data.stocks import get_stocks_type_by_data_name, load_list


class IndicatorSpec(TypedDict):
    facts: list[str]
    build: Callable[[xr.DataArray], xr.DataArray]


_TIME_PERIODS = ("ltm", "qf", "af")
_FACTS_LOOKBACK = datetime.timedelta(days=730)
_FACT_COLUMNS = (
    "cik",
    "report_id",
    "report_type",
    "report_date",
    "fact_name",
    "period",
    "period_length",
    "segment",
)
_SHARES_FACT = "dei:EntityCommonStockSharesOutstanding"
SHARES_PERIOD_FIELD = "dei:EntityCommonStockSharesOutstanding:period"

GLOBAL_ANNUAL_US_GAAPS: list[str] = [
    "us-gaap:GainsLossesOnExtinguishmentOfDebt",
    "us-gaap:Assets",
    "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "us-gaap:StockholdersEquity",
    "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
    "us-gaap:LongTermDebtAndCapitalLeaseObligations",
    "us-gaap:ShortTermBorrowings",
    "us-gaap:FinanceLeaseLiabilityCurrent",
    "us-gaap:FinanceLeaseLiabilityNoncurrent",
    "us-gaap:LongTermDebtCurrent",
    "us-gaap:LongTermDebtNoncurrent",
    "us-gaap:CapitalLeaseObligationsCurrent",
    "us-gaap:CapitalLeaseObligationsNoncurrent",
    "us-gaap:OperatingLeaseLiabilityCurrent",
    "us-gaap:OperatingLeaseLiabilityNoncurrent",
    "us-gaap:CommercialPaper",
    "us-gaap:CashAndCashEquivalentsAtCarryingValue",
    "us-gaap:ShortTermInvestments",
    "us-gaap:AvailableForSaleSecuritiesCurrent",
    "us-gaap:MarketableSecuritiesCurrent",
    "us-gaap:Liabilities",
    "us-gaap:LiabilitiesAndStockholdersEquity",
    "dei:EntityCommonStockSharesOutstanding",
]

GLOBAL_CUSTOM_LTM_US_GAAPS: dict[str, CustomLtmStrategy] = {
    "us-gaap:DepreciationAmortizationAndAccretionNet": IndicatorUtils.get_ltm_amortization,
    "us-gaap:DepreciationAndAmortization": IndicatorUtils.get_ltm_amortization,
    "us-gaap:DepreciationDepletionAndAmortization": IndicatorUtils.get_ltm_amortization,
    "us-gaap:Depreciation": IndicatorUtils.get_ltm_amortization,
    "us-gaap:AmortizationOfIntangibleAssets": IndicatorUtils.get_ltm_amortization,
}

FACT_GROUPS: dict[str, list[str]] = {
    "debt": [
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
    ],
    "cash_equivalents": [
        "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        "us-gaap:ShortTermInvestments",
        "us-gaap:AvailableForSaleSecuritiesCurrent",
        "us-gaap:MarketableSecuritiesCurrent",
    ],
    "ebitda": [
        "us-gaap:OperatingIncomeLoss",
        "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet",
        "us-gaap:DepreciationDepletionAndAmortization",
        "us-gaap:Depreciation",
        "us-gaap:AmortizationOfIntangibleAssets",
    ],
    "shares": ["dei:EntityCommonStockSharesOutstanding"],
    "equity": [
        "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
        "us-gaap:StockholdersEquity",
    ],
    "income": [
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
        "us-gaap:NetIncomeLoss",
        "us-gaap:IncomeTaxExpenseBenefit",
    ],
    "interest": [
        "us-gaap:InvestmentIncomeInterest",
        "us-gaap:InterestExpense",
        "us-gaap:InterestIncomeExpenseNet",
    ],
    "depreciation_and_amortization": [
        "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet",
        "us-gaap:DepreciationDepletionAndAmortization",
        "us-gaap:Depreciation",
        "us-gaap:AmortizationOfIntangibleAssets",
    ],
}


def _required_cik(asset: AssetInfo) -> str | None:
    if "cik" not in asset:
        raise KeyError("cik")
    return asset["cik"]


def _resolve_indicators(
    indicator_names: list[str] | None,
    indicators_builders: dict[str, IndicatorSpec] | None,
) -> tuple[list[str], dict[str, IndicatorSpec]]:
    return (
        indicator_names or get_all_indicator_names(),
        indicators_builders or GLOBAL_INDICATORS,
    )


def _require_ascending_time(times: npt.NDArray[np.datetime64]) -> None:
    if not bool(np.all(times[1:] >= times[:-1])):
        raise ValueError(
            "the market data must have the dates in ascending order: load the data with forward_order=True"
        )


def load_indicators_for(
    stocks_market_data: xr.DataArray,
    indicator_names: list[str] | None = None,
    time_period: str = "ltm",
    indicators_builders: dict[str, IndicatorSpec] | None = None,
) -> xr.DataArray:
    names_to_load, builders = _resolve_indicators(indicator_names, indicators_builders)
    has_split_cumprod = "split_cumprod" in stocks_market_data.coords["field"].values
    if not has_split_cumprod:
        split_cumprod_names = list(
            dict.fromkeys(
                name
                for name in names_to_load
                if name in builders and builders[name]["build"] in _SPLIT_CUMPROD_BUILDERS
            )
        )
        if split_cumprod_names:
            raise ValueError(
                "stocks_market_data must have the field 'split_cumprod' for the indicators: "
                + ", ".join(split_cumprod_names)
            )
    _require_ascending_time(stocks_market_data.coords["time"].values)

    fundamental_data = get_computed_facts(stocks_market_data, names_to_load, time_period, builders)
    _ffill_fields_in_place(
        fundamental_data,
        "time",
        [
            name
            for name in fundamental_data.coords["field"].values
            if name not in GLOBAL_CUSTOM_LTM_US_GAAPS
        ],
    )
    market_fields = [stocks_market_data.sel(field="close")]
    if has_split_cumprod:
        market_fields.append(stocks_market_data.sel(field="split_cumprod"))
    merged_data = xr.concat([fundamental_data, *market_fields], "field")
    del fundamental_data
    valid_names = [indicator for indicator in names_to_load if indicator in builders]

    indicators = initialize_fundamental_data(merged_data, valid_names)
    for name in valid_names:
        indicators.loc[{"field": name}] = builders[name]["build"](merged_data)
    _ffill_fields_in_place(indicators, "time", valid_names)
    indicators.encoding = {}  # the old code's ffill("time") of the result did not keep it
    indicators.name = "secgov_indicators"

    return indicators.transpose("time", "field", "asset")


def get_computed_facts(
    stocks_market_data: xr.DataArray,
    indicator_names: list[str] | None = None,
    time_period: str = "ltm",
    indicators_builders: dict[str, IndicatorSpec] | None = None,
    build_period_strategy: PeriodStrategy = IndicatorUtils.build_ltm_with_remove_gaps,
    build_instant_strategy: InstantStrategy = IndicatorUtils.build_series_fill_gaps,
) -> xr.DataArray:
    if time_period not in _TIME_PERIODS:
        raise ValueError("time_period must be one of 'ltm', 'qf', 'af'")

    names_to_load, builders = _resolve_indicators(indicator_names, indicators_builders)

    min_date = (pd.Timestamp(stocks_market_data.time.min().values.item()) - _FACTS_LOOKBACK).date()
    max_date = pd.Timestamp(stocks_market_data.time.max().values.item()).date()
    market_assets = set(stocks_market_data.coords["asset"].values.tolist())

    data_name = stocks_market_data.name
    stocks_type = get_stocks_type_by_data_name(data_name if isinstance(data_name, str) else "")
    assets_with_ciks = load_list(min_date, max_date, stocks_type=stocks_type)
    ciks = [_required_cik(asset) for asset in assets_with_ciks if asset["id"] in market_assets]
    facts_names = list(
        dict.fromkeys(
            fact for name in names_to_load if name in builders for fact in builders[name]["facts"]
        )
    )

    computed_names = (
        [*facts_names, SHARES_PERIOD_FIELD] if _SHARES_FACT in facts_names else facts_names
    )
    fundamental_data = initialize_fundamental_data(stocks_market_data, computed_names)
    cik_asset = {_required_cik(asset): asset["id"] for asset in assets_with_ciks}

    times = np.array(fundamental_data.coords["time"].values, dtype="datetime64[ns]")
    time_sorted = bool(np.all(times[1:] >= times[:-1]))
    run_ends = np.searchsorted(times, times, side="right") if time_sorted else None
    asset_targets = _label_all_positions(fundamental_data, "asset")
    _warn_duplicate_axes(
        time_has_dups=time_sorted and bool(np.any(times[1:] == times[:-1])),
        asset_has_dups=len(asset_targets) != fundamental_data.sizes["asset"],
    )

    series = _iter_series(
        _load_all_facts(ciks, facts_names, min_date, max_date),
        facts_names,
        cik_asset,
        time_period,
        build_period_strategy,
        build_instant_strategy,
    )
    _write_series(fundamental_data, series, times, run_ends, asset_targets)
    return fundamental_data


def _load_all_facts(
    ciks: Sequence[str | None],
    us_gaap_facts: list[str],
    min_date: datetime.date,
    max_date: datetime.date,
) -> Generator[tuple[str, list[SecFact]]]:
    yield from load_facts(
        ciks,
        us_gaap_facts,
        min_date=min_date,
        max_date=max_date,
        skip_segment=False,
        columns=list(_FACT_COLUMNS),
        group_by_cik=True,
    )


def _warn_duplicate_axes(*, time_has_dups: bool, asset_has_dups: bool) -> None:
    if time_has_dups:
        warnings.warn(
            "Axis 'time' contains duplicate labels; values will be written to all duplicates.",
            UserWarning,
            stacklevel=3,
        )
    if asset_has_dups:
        warnings.warn(
            "Axis 'asset' contains duplicate labels; values will be written to all duplicates.",
            UserWarning,
            stacklevel=3,
        )


def _compute_series(
    fact_name: str,
    reports: list[SecFact],
    named_reports: list[SecFact],
    time_period: str,
    build_period_strategy: PeriodStrategy,
    build_instant_strategy: InstantStrategy,
) -> SeriesDict:
    if fact_name not in GLOBAL_ANNUAL_US_GAAPS and fact_name in GLOBAL_CUSTOM_LTM_US_GAAPS:
        return GLOBAL_CUSTOM_LTM_US_GAAPS[fact_name](fact_name, reports)
    if fact_name in GLOBAL_ANNUAL_US_GAAPS:
        instant = InstantIndicatorBuilder(fact_name, [fact_name], True, build_instant_strategy)
        return instant.build_series_dict(_instant_facts(fact_name, named_reports))
    facts = IndicatorUtils.get_filtered(named_reports, [fact_name])
    period = PeriodIndicatorBuilder(
        fact_name, [fact_name], True, time_period, build_period_strategy
    )
    return period.build_series_dict(facts)


def _instant_facts(fact_name: str, named_reports: list[SecFact]) -> list[SecFact]:
    facts = IndicatorUtils.get_filtered(named_reports, [fact_name])
    return [f for f in facts if "segment" not in f or f["segment"] is None]


def _shares_period_days(named_reports: list[SecFact]) -> SeriesDict:
    builder = InstantIndicatorBuilder(_SHARES_FACT, [_SHARES_FACT], True)
    periods = builder.build_period_dict(_instant_facts(_SHARES_FACT, named_reports))
    return {
        day: float(np.datetime64(period.date(), "D").astype(np.int64))
        for day, period in periods.items()
    }


def _iter_series(
    all_facts: Iterable[tuple[str, list[SecFact]]],
    facts_names: list[str],
    cik_asset: dict[str | None, str],
    time_period: str,
    build_period_strategy: PeriodStrategy,
    build_instant_strategy: InstantStrategy,
) -> Generator[tuple[str, str, SeriesDict]]:
    for cik_reports in all_facts:
        asset_name = cik_asset.get(cik_reports[0])
        if asset_name is None:
            continue

        reports_by_name: dict[str, list[SecFact]] = {}
        for report in cik_reports[1]:
            reports_by_name.setdefault(report["fact_name"], []).append(report)

        for fact_name in facts_names:
            yield (
                asset_name,
                fact_name,
                _compute_series(
                    fact_name,
                    cik_reports[1],
                    reports_by_name.get(fact_name, []),
                    time_period,
                    build_period_strategy,
                    build_instant_strategy,
                ),
            )
            if fact_name == _SHARES_FACT:
                yield (
                    asset_name,
                    SHARES_PERIOD_FIELD,
                    _shares_period_days(reports_by_name.get(fact_name, [])),
                )


def _write_series(
    fundamental_data: xr.DataArray,
    series: Iterable[tuple[str, str, SeriesDict]],
    times: npt.NDArray[np.datetime64],
    run_ends: npt.NDArray[np.intp] | None,
    asset_targets: dict[Hashable, npt.NDArray[np.intp]],
) -> None:
    field_positions = {
        str(label): position
        for position, label in enumerate(fundamental_data.coords["field"].values)
    }
    asset_positions = {label: positions.tolist() for label, positions in asset_targets.items()}
    asset_idx: list[int] = []
    time_idx: list[int] = []
    field_idx: list[int] = []
    written: list[float | None] = []
    for asset_name, fact_name, points in series:
        for date, value in points.items():
            if run_ends is None:
                raise KeyError(date)
            try:
                moment = np.datetime64(date)
            except ValueError:  # dates numpy does not parse, e.g. "2020-2-5", as pandas did before
                moment = pd.Timestamp(date).to_datetime64()
            start = int(np.searchsorted(times, moment, side="left"))
            if start == len(times):
                continue
            for asset_position in asset_positions[asset_name]:
                for time_position in range(start, int(run_ends[start])):
                    asset_idx.append(asset_position)
                    time_idx.append(time_position)
                    field_idx.append(field_positions[fact_name])
                    written.append(value)

    positions = {
        "asset": np.array(asset_idx, dtype=np.intp),
        "time": np.array(time_idx, dtype=np.intp),
        "field": np.array(field_idx, dtype=np.intp),
    }
    fundamental_data.values[tuple(positions[str(dim)] for dim in fundamental_data.dims)] = np.array(
        written, dtype=np.float64
    )


def _label_all_positions(arr: xr.DataArray, name: str) -> dict[Hashable, npt.NDArray[np.intp]]:
    grouped: dict[Hashable, list[int]] = {}
    # labels are kept as they are: on an object axis 7 and "7" are different assets
    for position, label in enumerate(arr.coords[name].values.tolist()):
        grouped.setdefault(label, []).append(position)
    return {label: np.array(items, dtype=np.intp) for label, items in grouped.items()}


def _nan_stack(template: xr.DataArray, dim: str, labels: Collection[str]) -> xr.DataArray:
    # the new dimension goes first in .coords, as after xr.concat
    coords: dict[Hashable, xr.DataArray] = {dim: xr.DataArray(pd.Index(labels, name=dim), dims=dim)}
    coords.update({name: coord for name, coord in template.coords.items() if name != dim})
    stacked = xr.DataArray(
        np.full((len(labels), *template.shape), np.nan, dtype=template.dtype),
        dims=(dim, *template.dims),
        coords=coords,
        attrs=template.attrs,
        name=template.name,
    )
    stacked.encoding = dict(template.encoding)  # as xr.concat of copies of the template
    return stacked


def _ffill_fields_in_place(arr: xr.DataArray, dim: str, fields: Sequence[str]) -> None:
    field_axis = arr.dims.index("field")
    positions = _label_all_positions(arr, "field")  # a repeated field is filled at every position
    values = arr.values
    slab_dims = tuple(name for name in arr.dims if name != "field")
    for field in fields:
        for position in positions[field].tolist():
            index = tuple(
                position if axis == field_axis else slice(None) for axis in range(values.ndim)
            )
            filled = xr.DataArray(values[index], dims=slab_dims).ffill(dim)
            values[index] = filled.values


def initialize_fundamental_data(data: xr.DataArray, facts_names: Collection[str]) -> xr.DataArray:
    if len(facts_names) == 0:  # not `not facts_names`: names may come as a numpy array or pd.Index
        raise ValueError("facts_names must not be empty")
    return _nan_stack(data.sel(field="close"), "field", facts_names)


def _first_valid(*candidates: xr.DataArray) -> xr.DataArray:
    result = candidates[-1]
    for candidate in reversed(candidates[:-1]):
        result = candidate.where(~np.isnan(candidate), result)
    return result


def _finite_ratio(numerator: xr.DataArray, denominator: xr.DataArray) -> xr.DataArray:
    ratio = numerator / denominator
    return ratio.where(np.isfinite(ratio), np.nan)


def _filled_sum(first: xr.DataArray, *rest: xr.DataArray) -> xr.DataArray:
    total = first.fillna(0)
    for array in rest:
        total = total + array.fillna(0)
    return total


def build_equity(fundamental_facts: xr.DataArray) -> xr.DataArray:
    equity_full = fundamental_facts.sel(
        field="us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    )
    equity_simple = fundamental_facts.sel(field="us-gaap:StockholdersEquity")
    return _first_valid(equity_full, equity_simple)


def build_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    primary_metrics = [
        "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
        "us-gaap:LongTermDebtAndCapitalLeaseObligations",
    ]

    secondary_metrics = [
        "us-gaap:ShortTermBorrowings",
        "us-gaap:FinanceLeaseLiabilityCurrent",
        "us-gaap:FinanceLeaseLiabilityNoncurrent",
        "us-gaap:LongTermDebtCurrent",
        "us-gaap:LongTermDebtNoncurrent",
        "us-gaap:CapitalLeaseObligationsCurrent",
        "us-gaap:CapitalLeaseObligationsNoncurrent",
        "us-gaap:OperatingLeaseLiabilityCurrent",
        "us-gaap:OperatingLeaseLiabilityNoncurrent",
        "us-gaap:CommercialPaper",
    ]

    def filled(metric: str) -> xr.DataArray:
        return fundamental_facts.sel(field=metric).fillna(0)

    mix_current = filled(primary_metrics[0])
    mix_non_current = filled(primary_metrics[1])

    other_debts = sum(filled(metric) for metric in secondary_metrics)

    is_valid_debt = mix_current + mix_non_current != 0
    combined_primary = (
        mix_current
        + mix_non_current
        + filled("us-gaap:ShortTermBorrowings")
        + filled("us-gaap:CommercialPaper")
    )

    return combined_primary.where(is_valid_debt, other_debts)


def build_net_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    debt = build_debt(fundamental_facts)
    cash = build_cash_and_cash_equivalents_full(fundamental_facts)

    return debt.fillna(0) - cash.fillna(0)


def build_losses_on_extinguishment_of_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:GainsLossesOnExtinguishmentOfDebt")


def build_shares(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="dei:EntityCommonStockSharesOutstanding")


def build_assets(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:Assets")


def build_revenues(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:Revenues")


def build_income_before_income_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(
        field="us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
    )


def build_operating_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:OperatingIncomeLoss")


def build_income_interest(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InvestmentIncomeInterest")


def build_interest_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InterestExpense")


def build_interest_expense_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InterestExpenseDebt")


def build_interest_expense_capital_lease(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InterestExpenseLesseeAssetsUnderCapitalLease")


def build_interest_income_expense_net(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InterestIncomeExpenseNet")


def build_other_nonoperating_income_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:OtherNonoperatingIncomeExpense")


def build_nonoperating_income_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:NonoperatingIncomeExpense")


def build_cash_and_cash_equivalents(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:CashAndCashEquivalentsAtCarryingValue")


def build_short_term_investments(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:ShortTermInvestments")


def build_cash_and_cash_equivalents_full(fundamental_facts: xr.DataArray) -> xr.DataArray:
    cash = build_cash_and_cash_equivalents(fundamental_facts)
    short_term_investments = build_short_term_investments(fundamental_facts)
    available_for_sale_securities_current = fundamental_facts.sel(
        field="us-gaap:AvailableForSaleSecuritiesCurrent"
    )
    marketable_securities_current = fundamental_facts.sel(
        field="us-gaap:MarketableSecuritiesCurrent"
    )

    return _filled_sum(
        cash,
        short_term_investments,
        available_for_sale_securities_current,
        marketable_securities_current,
    )


def build_net_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:NetIncomeLoss")


def build_eps(fundamental_facts: xr.DataArray) -> xr.DataArray:
    eps_diluted = fundamental_facts.sel(field="us-gaap:EarningsPerShareDiluted")
    eps_simple = fundamental_facts.sel(field="us-gaap:EarningsPerShare")

    return _first_valid(eps_diluted, eps_simple)


def build_liabilities(fundamental_facts: xr.DataArray) -> xr.DataArray:
    liabilities = fundamental_facts.sel(field="us-gaap:Liabilities")
    total = fundamental_facts.sel(field="us-gaap:LiabilitiesAndStockholdersEquity")
    equity = build_equity(fundamental_facts)

    return _first_valid(liabilities, total - equity)


def build_income_before_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    income_tax = fundamental_facts.sel(field="us-gaap:IncomeTaxExpenseBenefit")
    income_before_taxes = fundamental_facts.sel(
        field="us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    )
    net_income = build_net_income(fundamental_facts)

    return _first_valid(income_before_taxes, net_income + income_tax)


def build_interest_net(fundamental_facts: xr.DataArray) -> xr.DataArray:
    operating_income = build_operating_income(fundamental_facts)
    income_before_taxes = build_income_before_taxes(fundamental_facts)

    return operating_income - income_before_taxes


def build_depreciation_and_amortization(fundamental_facts: xr.DataArray) -> xr.DataArray:
    depreciation_amortization_and_accretion_net = fundamental_facts.sel(
        field="us-gaap:DepreciationAmortizationAndAccretionNet"
    )
    depreciation_and_amortization = fundamental_facts.sel(
        field="us-gaap:DepreciationAndAmortization"
    )
    depreciation_depletion_and_amortization = fundamental_facts.sel(
        field="us-gaap:DepreciationDepletionAndAmortization"
    )
    depreciation = fundamental_facts.sel(field="us-gaap:Depreciation")
    depreciation_for_restore_global = depreciation.ffill("time")
    amortization_of_intangible_assets = fundamental_facts.sel(
        field="us-gaap:AmortizationOfIntangibleAssets"
    )

    restored_value = (depreciation_for_restore_global + amortization_of_intangible_assets).where(
        depreciation_for_restore_global > 0, np.nan
    )

    return _first_valid(
        depreciation_amortization_and_accretion_net,
        depreciation_and_amortization,
        depreciation_depletion_and_amortization,
        depreciation,
        restored_value,
    )


def build_ebitda_use_income_before_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    income_before_taxes = build_income_before_taxes(fundamental_facts)
    depreciation_and_amortization = (
        build_depreciation_and_amortization(fundamental_facts).ffill("time").fillna(0)
    )
    interest_income_expense_net = build_interest_income_expense_net(fundamental_facts).fillna(0)
    interest_expense = build_interest_expense(fundamental_facts).fillna(0)

    interest = interest_income_expense_net.where(
        interest_income_expense_net != 0, interest_expense.variable
    )

    return income_before_taxes + depreciation_and_amortization - interest


def build_ebitda_use_operating_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    interest_expense = build_interest_expense(fundamental_facts)
    merged_interest_expense = (
        interest_expense.where(interest_expense != 0)
        .fillna(build_income_interest(fundamental_facts))
        .fillna(0)
    )

    return (
        _filled_sum(
            build_operating_income(fundamental_facts),
            build_depreciation_and_amortization(fundamental_facts).ffill("time"),
            build_nonoperating_income_expense(fundamental_facts),
            build_losses_on_extinguishment_of_debt(fundamental_facts),
        )
        + merged_interest_expense
    )


def build_ebitda_simple(fundamental_facts: xr.DataArray) -> xr.DataArray:
    operating_income = build_operating_income(fundamental_facts)
    depreciation_and_amortization = build_depreciation_and_amortization(fundamental_facts)

    return operating_income + depreciation_and_amortization


def build_liabilities_divide_by_ebitda(fundamental_facts: xr.DataArray) -> xr.DataArray:
    ebitda_simple = build_ebitda_simple(fundamental_facts)
    liabilities = build_liabilities(fundamental_facts)

    return _finite_ratio(liabilities, ebitda_simple)


def build_net_debt_divide_by_ebitda(fundamental_facts: xr.DataArray) -> xr.DataArray:
    ebitda_simple = build_ebitda_simple(fundamental_facts)
    net_debt = build_net_debt(fundamental_facts)

    return _finite_ratio(net_debt, ebitda_simple)


def build_roe(fundamental_facts: xr.DataArray) -> xr.DataArray:
    net_income = build_net_income(fundamental_facts)
    equity = build_equity(fundamental_facts)

    return _finite_ratio(net_income, equity)


def build_ev(fundamental_facts: xr.DataArray) -> xr.DataArray:
    net_debt = build_net_debt(fundamental_facts)
    market_capitalization = build_market_capitalization(fundamental_facts)

    return market_capitalization + net_debt


def _at_days(series: xr.DataArray, days: xr.DataArray) -> xr.DataArray:
    """At each time, the asset's last known value at a time not later than the day and this time;
    without one, the asset's first known value if its time is not later than this time.
    NaN otherwise and for an unknown day: no value depends on data after its time."""
    times = series.coords["time"].values
    _require_ascending_time(times)
    time_axis = series.dims.index("time")
    values = np.moveaxis(series.values, time_axis, 0)
    day_values = np.moveaxis(days.transpose(*series.dims).values, time_axis, 0)
    time_days = times.astype("datetime64[D]").astype(np.int64)
    count = len(time_days)
    own = np.arange(count).reshape((count,) + (1,) * (values.ndim - 1))
    missing = np.isnan(values)
    last_known = np.maximum.accumulate(np.where(missing, -1, own), axis=0)
    first_known = np.where(missing, count, own).min(axis=0, initial=count)
    limit = np.minimum(np.searchsorted(time_days, day_values, side="right") - 1, own)
    up_to_limit = np.take_along_axis(last_known, np.maximum(limit, 0), axis=0)
    positions = np.where((limit >= 0) & (up_to_limit >= 0), up_to_limit, first_known)
    usable = ~np.isnan(day_values) & (positions <= own)
    picked = np.take_along_axis(values, np.minimum(positions, count - 1), axis=0)
    return series.copy(data=np.moveaxis(np.where(usable, picked, np.nan), 0, time_axis))


def build_market_capitalization(fundamental_facts: xr.DataArray) -> xr.DataArray:
    if "split_cumprod" not in fundamental_facts.coords["field"].values:
        raise ValueError(
            "fundamental_facts must have the field 'split_cumprod' for the market capitalization"
        )
    shares = build_shares(fundamental_facts)
    close_price = fundamental_facts.sel(field="close")
    split_cumprod = fundamental_facts.sel(field="split_cumprod", drop=True)
    shares_split_cumprod = _at_days(split_cumprod, fundamental_facts.sel(field=SHARES_PERIOD_FIELD))

    return shares * close_price / shares_split_cumprod


def build_ev_divide_by_ebitda(fundamental_facts: xr.DataArray) -> xr.DataArray:
    ebitda_simple = build_ebitda_simple(fundamental_facts)
    ev = build_ev(fundamental_facts)

    return _finite_ratio(ev, ebitda_simple)


def build_p_divide_by_e(fundamental_facts: xr.DataArray) -> xr.DataArray:
    net_income = build_net_income(fundamental_facts)
    market_cap = build_market_capitalization(fundamental_facts)

    return _finite_ratio(market_cap, net_income)


def build_p_divide_by_bv(fundamental_facts: xr.DataArray) -> xr.DataArray:
    equity = build_equity(fundamental_facts)
    market_cap = build_market_capitalization(fundamental_facts)

    return _finite_ratio(market_cap, equity)


def build_p_divide_by_s(fundamental_facts: xr.DataArray) -> xr.DataArray:
    revenues = build_revenues(fundamental_facts)
    market_cap = build_market_capitalization(fundamental_facts)

    return _finite_ratio(market_cap, revenues)


def build_ev_divide_by_s(fundamental_facts: xr.DataArray) -> xr.DataArray:
    ev = build_ev(fundamental_facts)
    revenues = build_revenues(fundamental_facts)

    return _finite_ratio(ev, revenues)


_SPLIT_CUMPROD_BUILDERS: tuple[Callable[[xr.DataArray], xr.DataArray], ...] = (
    build_market_capitalization,
    build_ev,
    build_ev_divide_by_ebitda,
    build_p_divide_by_e,
    build_p_divide_by_bv,
    build_p_divide_by_s,
    build_ev_divide_by_s,
)


def get_all_indicator_names() -> list[str]:
    return list(GLOBAL_INDICATORS.keys())


def get_complex_indicator_names() -> list[str]:
    return [
        "market_capitalization",
        "ebitda_use_income_before_taxes",
        "ebitda_use_operating_income",
        "ebitda_simple",
        "ev",
        "ev_divide_by_ebitda",
        "liabilities_divide_by_ebitda",
        "net_debt_divide_by_ebitda",
        "p_divide_by_e",
        "p_divide_by_bv",
        "p_divide_by_s",
        "ev_divide_by_s",
        "roe",
    ]


def get_standard_indicator_names() -> list[str]:
    all_names = get_all_indicator_names()
    complex_names = get_complex_indicator_names()
    return [name for name in all_names if name not in complex_names]


def get_annual_indicator_names() -> list[str]:
    annual_indicator_names: list[str] = []

    for indicator_name, indicator_data in GLOBAL_INDICATORS.items():
        facts = indicator_data["facts"]
        if all(fact in GLOBAL_ANNUAL_US_GAAPS for fact in facts):
            annual_indicator_names.append(indicator_name)

    return annual_indicator_names


GLOBAL_INDICATORS: dict[str, IndicatorSpec] = {
    "total_revenue": {"facts": ["us-gaap:Revenues"], "build": build_revenues},
    "liabilities": {
        "facts": FACT_GROUPS["equity"]
        + ["us-gaap:Liabilities", "us-gaap:LiabilitiesAndStockholdersEquity"],
        "build": build_liabilities,
    },
    "assets": {"facts": ["us-gaap:Assets"], "build": build_assets},
    "equity": {"facts": FACT_GROUPS["equity"], "build": build_equity},
    "net_income": {"facts": ["us-gaap:NetIncomeLoss"], "build": build_net_income},
    "short_term_investments": {
        "facts": [
            "us-gaap:ShortTermInvestments",
        ],
        "build": build_short_term_investments,
    },
    "cash_and_cash_equivalents": {
        "facts": [
            "us-gaap:CashAndCashEquivalentsAtCarryingValue",
        ],
        "build": build_cash_and_cash_equivalents,
    },
    "cash_and_cash_equivalents_full": {
        "facts": FACT_GROUPS["cash_equivalents"],
        "build": build_cash_and_cash_equivalents_full,
    },
    "operating_income": {"facts": ["us-gaap:OperatingIncomeLoss"], "build": build_operating_income},
    "income_before_taxes": {"facts": FACT_GROUPS["income"], "build": build_income_before_taxes},
    "income_before_income_taxes": {
        "facts": [
            "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
        ],
        "build": build_income_before_income_taxes,
    },
    "depreciation_and_amortization": {
        "facts": FACT_GROUPS["depreciation_and_amortization"],
        "build": build_depreciation_and_amortization,
    },
    "interest_net": {
        "facts": FACT_GROUPS["income"] + ["us-gaap:OperatingIncomeLoss"],
        "build": build_interest_net,
    },
    "income_interest": {
        "facts": [
            "us-gaap:InvestmentIncomeInterest",
        ],
        "build": build_income_interest,
    },
    "interest_expense": {
        "facts": [
            "us-gaap:InterestExpense",
        ],
        "build": build_interest_expense,
    },
    "interest_expense_debt": {
        "facts": [
            "us-gaap:InterestExpenseDebt",
        ],
        "build": build_interest_expense_debt,
    },
    "interest_expense_capital_lease": {
        "facts": [
            "us-gaap:InterestExpenseLesseeAssetsUnderCapitalLease",
        ],
        "build": build_interest_expense_capital_lease,
    },
    "interest_income_expense_net": {
        "facts": [
            "us-gaap:InterestIncomeExpenseNet",
        ],
        "build": build_interest_income_expense_net,
    },
    "losses_on_extinguishment_of_debt": {
        "facts": [
            "us-gaap:GainsLossesOnExtinguishmentOfDebt",
        ],
        "build": build_losses_on_extinguishment_of_debt,
    },
    "nonoperating_income_expense": {
        "facts": [
            "us-gaap:NonoperatingIncomeExpense",
        ],
        "build": build_nonoperating_income_expense,
    },
    "other_nonoperating_income_expense": {
        "facts": [
            "us-gaap:OtherNonoperatingIncomeExpense",
        ],
        "build": build_other_nonoperating_income_expense,
    },
    "debt": {
        "facts": FACT_GROUPS["debt"],
        "build": build_debt,
    },
    "net_debt": {
        "facts": FACT_GROUPS["debt"] + FACT_GROUPS["cash_equivalents"],
        "build": build_net_debt,
    },
    "eps": {
        "facts": ["us-gaap:EarningsPerShareDiluted", "us-gaap:EarningsPerShare"],
        "build": build_eps,
    },
    "shares": {
        "facts": FACT_GROUPS["shares"],
        "build": build_shares,
    },
    "market_capitalization": {
        "facts": FACT_GROUPS["shares"],
        "build": build_market_capitalization,
    },
    "ebitda_use_income_before_taxes": {
        "facts": FACT_GROUPS["income"] + FACT_GROUPS["interest"] + FACT_GROUPS["ebitda"],
        "build": build_ebitda_use_income_before_taxes,
    },
    "ebitda_use_operating_income": {
        "facts": FACT_GROUPS["ebitda"]
        + [
            "us-gaap:NonoperatingIncomeExpense",
            "us-gaap:GainsLossesOnExtinguishmentOfDebt",
            "us-gaap:InvestmentIncomeInterest",
        ]
        + FACT_GROUPS["interest"],
        "build": build_ebitda_use_operating_income,
    },
    "ebitda_simple": {
        "facts": FACT_GROUPS["depreciation_and_amortization"]
        + [
            "us-gaap:OperatingIncomeLoss",
        ],
        "build": build_ebitda_simple,
    },
    "ev": {
        "facts": FACT_GROUPS["shares"] + FACT_GROUPS["debt"] + FACT_GROUPS["cash_equivalents"],
        "build": build_ev,
    },
    "ev_divide_by_ebitda": {
        "facts": FACT_GROUPS["ebitda"]
        + FACT_GROUPS["shares"]
        + FACT_GROUPS["debt"]
        + FACT_GROUPS["cash_equivalents"],
        "build": build_ev_divide_by_ebitda,
    },
    "liabilities_divide_by_ebitda": {
        "facts": FACT_GROUPS["ebitda"]
        + [
            "us-gaap:Liabilities",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "us-gaap:StockholdersEquity",
            "us-gaap:LiabilitiesAndStockholdersEquity",
        ]
        + FACT_GROUPS["cash_equivalents"],
        "build": build_liabilities_divide_by_ebitda,
    },
    "net_debt_divide_by_ebitda": {
        "facts": FACT_GROUPS["ebitda"] + FACT_GROUPS["debt"] + FACT_GROUPS["cash_equivalents"],
        "build": build_net_debt_divide_by_ebitda,
    },
    "p_divide_by_e": {
        "facts": [
            "us-gaap:NetIncomeLoss",
            "dei:EntityCommonStockSharesOutstanding",
        ],
        "build": build_p_divide_by_e,
    },
    "p_divide_by_bv": {
        "facts": [
            "dei:EntityCommonStockSharesOutstanding",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "us-gaap:StockholdersEquity",
        ],
        "build": build_p_divide_by_bv,
    },
    "p_divide_by_s": {
        "facts": [
            "dei:EntityCommonStockSharesOutstanding",
            "us-gaap:Revenues",
        ],
        "build": build_p_divide_by_s,
    },
    "ev_divide_by_s": {
        "facts": FACT_GROUPS["debt"]
        + FACT_GROUPS["cash_equivalents"]
        + [
            "dei:EntityCommonStockSharesOutstanding",
            "us-gaap:Revenues",
        ],
        "build": build_ev_divide_by_s,
    },
    "roe": {
        "facts": [
            "us-gaap:NetIncomeLoss",
            "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
            "us-gaap:StockholdersEquity",
        ],
        "build": build_roe,
    },
}
