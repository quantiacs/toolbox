from qnt.data.common import *
import bisect
import collections
import datetime
import functools
import itertools
import operator
import warnings
from collections.abc import Callable, Collection, Generator, Hashable, Iterable, Sequence
from typing import List, NamedTuple, Protocol, TypedDict, Union, cast  # noqa: F401  List, Union: names of the old module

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
    _FOREIGN_ANNUAL_REPORT_TYPES,
    _QF_REPORT_TYPES,
    _SEGMENT_OF,
    _USD,
    _currency,
    _foreign_annual_days,
    _without_segment,
)
from qnt.data.stocks import get_stocks_type_by_data_name, load_list


class _IndicatorSpecRequired(TypedDict):
    facts: list[str]
    build: Callable[[xr.DataArray], xr.DataArray]


class IndicatorSpec(_IndicatorSpecRequired, total=False):
    """facts: the tags the builder reads; concepts: the names of _CONCEPTS it reads."""

    concepts: list[str]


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
    "unit",
)
_SHARES_FACT = "dei:EntityCommonStockSharesOutstanding"
_CLASS_OF_STOCK_AXIS = "us-gaap:StatementClassOfStockAxis"
_PRODUCT_AXIS = "srt:ProductOrServiceAxis"
_BUSINESS_SEGMENTS_AXIS = "us-gaap:StatementBusinessSegmentsAxis"
# a report whose newest period of a tag ended longer ago gives the tag as a comparative only
_COMPARATIVE_ONLY_DAYS = 550
SHARES_PERIOD_FIELD = "dei:EntityCommonStockSharesOutstanding:period"
# no exchange rates and no shares per ADS: no prices after a 20-F, a 40-F or a non-USD report
FOREIGN_ANNUAL_REPORT_FIELD = "annual_report:foreign_or_not_in_usd"
_CASH_FACT = "us-gaap:CashAndCashEquivalentsAtCarryingValue"
_CASH_PART_FACTS = (
    "us-gaap:ShortTermInvestments",
    "us-gaap:AvailableForSaleSecuritiesCurrent",
    "us-gaap:MarketableSecuritiesCurrent",
    "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent",
)
_INCOME_BEFORE_TAXES_MI = "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
_INCOME_BEFORE_TAXES_EX = "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest"
_NET_INCOME = "us-gaap:NetIncomeLoss"
_INCOME_TAX = "us-gaap:IncomeTaxExpenseBenefit"
_EQUITY_FULL = "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
_EQUITY = "us-gaap:StockholdersEquity"
_LIABILITIES = "us-gaap:Liabilities"
_LIABILITIES_AND_EQUITY = "us-gaap:LiabilitiesAndStockholdersEquity"
_EPS_DILUTED = "us-gaap:EarningsPerShareDiluted"
_INTEREST_EXPENSE = "us-gaap:InterestExpense"
_NET_INTEREST = "us-gaap:InterestIncomeExpenseNet"
_PROFIT_LOSS = "us-gaap:ProfitLoss"
_MINORITY_INCOME = "us-gaap:NetIncomeLossAttributableToNoncontrollingInterest"
_NET_INCOME_COMMON = "us-gaap:NetIncomeLossAvailableToCommonStockholdersBasic"
_INTEREST_EXPENSE_DEBT = "us-gaap:InterestExpenseDebt"
_INTEREST_EXPENSE_OPERATING = "us-gaap:InterestExpenseOperating"
_INTEREST_AND_DEBT_EXPENSE = "us-gaap:InterestAndDebtExpense"
_CASH = "us-gaap:Cash"
_CASH_RESTRICTED = "us-gaap:CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
_CASH_SHORT_TERM = "us-gaap:CashCashEquivalentsAndShortTermInvestments"
_CASH_FEDERAL_FUNDS = "us-gaap:CashCashEquivalentsAndFederalFundsSold"
_EPS = "us-gaap:EarningsPerShare"
_EPS_CONTINUING = "us-gaap:IncomeLossFromContinuingOperationsPerDilutedShare"
_NONINTEREST_INCOME = "us-gaap:NoninterestIncome"
_INTEREST_INCOME = "us-gaap:InvestmentIncomeInterest"
_OPERATING_INCOME = "us-gaap:OperatingIncomeLoss"
_NONOPERATING = "us-gaap:NonoperatingIncomeExpense"
_EXTINGUISHMENT = "us-gaap:GainsLossesOnExtinguishmentOfDebt"
_OTHER_DEPRECIATION = "us-gaap:OtherDepreciationAndAmortization"
_DEPRECIATION_NONPRODUCTION = "us-gaap:DepreciationNonproduction"
# the candidates of the indicators, in the order of choice
_REVENUE_FACTS = (
    "us-gaap:Revenues",
    "us-gaap:RegulatedAndUnregulatedOperatingRevenue",
    "us-gaap:RevenueFromContractWithCustomerExcludingAssessedTax",
    "us-gaap:RevenueFromContractWithCustomerIncludingAssessedTax",
    "us-gaap:SalesRevenueNet",
    "us-gaap:SalesRevenueGoodsNet",
    "us-gaap:SalesRevenueServicesNet",
    "us-gaap:RevenuesNetOfInterestExpense",
    "us-gaap:HomeBuildingRevenue",
    "us-gaap:HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions",
    "us-gaap:RefiningAndMarketingRevenue",
    "us-gaap:OilAndGasSalesRevenue",
    "us-gaap:SalesRevenueEnergyServices",
)
_NET_INCOME_FACTS = (_NET_INCOME, _NET_INCOME_COMMON, _PROFIT_LOSS)
_INTEREST_EXPENSE_FACTS = (
    _INTEREST_EXPENSE,
    _INTEREST_EXPENSE_DEBT,
    _INTEREST_EXPENSE_OPERATING,
    _INTEREST_AND_DEBT_EXPENSE,
)
_CASH_FACTS = (_CASH_FACT, _CASH, _CASH_RESTRICTED, _CASH_SHORT_TERM, _CASH_FEDERAL_FUNDS)
_CANDIDATE_LISTS = {
    tag: tags
    for tags in (_REVENUE_FACTS, _NET_INCOME_FACTS, _INTEREST_EXPENSE_FACTS, _CASH_FACTS)
    for tag in tags
}
# built from the facts without segment, LTM from the year-to-date values
_YEAR_TO_DATE_CANDIDATES = frozenset(
    (
        *_REVENUE_FACTS[1:],
        _NET_INCOME_COMMON,
        _PROFIT_LOSS,
        _MINORITY_INCOME,
        *_INTEREST_EXPENSE_FACTS[2:],
    )
)
_YEAR_TO_DATE_FACTS = frozenset(
    (
        _REVENUE_FACTS[0],
        _NET_INCOME,
        "us-gaap:OperatingIncomeLoss",
        _INCOME_BEFORE_TAXES_MI,
        _INCOME_BEFORE_TAXES_EX,
        _INCOME_TAX,
        _INTEREST_EXPENSE,
        "us-gaap:InterestExpenseNonoperating",
        _INTEREST_EXPENSE_DEBT,
        _NET_INTEREST,
        "us-gaap:InterestIncomeExpenseNonoperatingNet",
        "us-gaap:InvestmentIncomeInterest",
    )
)
_LONG_TERM_DEBT_AND_LEASES = (
    "us-gaap:LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"
)
_DEBT_AND_LEASES = "us-gaap:DebtAndCapitalLeaseObligations"
_DEBT_BALANCE_FACTS = (
    "us-gaap:LongTermDebtAndCapitalLeaseObligations",
    "us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent",
    "us-gaap:LongTermDebtCurrent",
    "us-gaap:LongTermDebtNoncurrent",
    "us-gaap:CapitalLeaseObligationsCurrent",
    "us-gaap:CapitalLeaseObligationsNoncurrent",
    "us-gaap:FinanceLeaseLiabilityCurrent",
    "us-gaap:FinanceLeaseLiabilityNoncurrent",
    "us-gaap:ShortTermBorrowings",
    "us-gaap:CommercialPaper",
    "us-gaap:DebtCurrent",
    "us-gaap:LongTermDebt",
    "us-gaap:DebtLongtermAndShorttermCombinedAmount",
    "us-gaap:ShortTermBankLoansAndNotesPayable",
    "us-gaap:LinesOfCreditCurrent",
    "us-gaap:OtherShortTermBorrowings",
    _LONG_TERM_DEBT_AND_LEASES,
    _DEBT_AND_LEASES,
)
_UNSECURED_DEBT = "us-gaap:UnsecuredDebt"
# a balance line of its own beside the borrowings and the long-term debt
_FHLB_ADVANCES = "us-gaap:AdvancesFromFederalHomeLoanBanks"
# of a pair the second tag counts only where the first is zero
_DEBT_NOTES_PAIRS = (
    "us-gaap:SeniorNotes",
    "us-gaap:SeniorLongTermNotes",
    "us-gaap:ConvertibleDebt",
    "us-gaap:ConvertibleDebtCurrent",
)
# the debt where the balance parts sum to zero
_DEBT_NOTES_FACTS = (
    "us-gaap:NotesPayable",
    "us-gaap:ConvertibleLongTermNotesPayable",
    "us-gaap:ConvertibleDebtNoncurrent",
    "us-gaap:ConvertibleNotesPayableCurrent",
    "us-gaap:UnsecuredLongTermDebt",
    "us-gaap:LoansPayable",
    "us-gaap:FederalHomeLoanBankAdvances",
    "us-gaap:OtherBorrowings",
    "us-gaap:SubordinatedDebt",
    "us-gaap:JuniorSubordinatedNotes",
    "us-gaap:WarehouseAgreementBorrowings",
    _FHLB_ADVANCES,
    "us-gaap:LongTermLineOfCredit",
    _UNSECURED_DEBT,
    *_DEBT_NOTES_PAIRS,
)
_DEBT_FACTS = frozenset((*_DEBT_BALANCE_FACTS, *_DEBT_NOTES_FACTS))
_ANNUAL_REPORT = ("10-K", *_FOREIGN_ANNUAL_REPORT_TYPES)
_ORIGINAL_REPORT_TYPES = (*_ANNUAL_REPORT, "10-Q")
_QUARTERLY_REPORT = ("10-Q",)
_REPLACING_REPORT_TYPES = (*_QF_REPORT_TYPES, *_FOREIGN_ANNUAL_REPORT_TYPES)
_ANNUAL_ORIGINAL_TYPES = ("10-K", "10-KT", "20-F", "40-F")
_PRICE_ANNUAL_REPORT_TYPES = (
    *_ANNUAL_ORIGINAL_TYPES,  # the annual report of a year may be a 20-F/A alone
    "10-K/A",
    "10-KT/A",
    *_FOREIGN_ANNUAL_REPORT_TYPES,
)
_SUCCESSOR_FACTS = {
    _INTEREST_EXPENSE: "us-gaap:InterestExpenseNonoperating",
    _NET_INTEREST: "us-gaap:InterestIncomeExpenseNonoperatingNet",
}
# the LTM series of these facts ends at the first 10-K that has neither the fact nor its successor
_ENDING_FACTS = frozenset(
    (_INCOME_BEFORE_TAXES_MI, _INCOME_BEFORE_TAXES_EX, _NET_INTEREST, _INTEREST_EXPENSE)
)
_ANNUAL_REPORT_FACT = "us-gaap:Assets"
_INCOME_TAGS = (
    _INCOME_BEFORE_TAXES_MI,
    _INCOME_BEFORE_TAXES_EX,
    _PROFIT_LOSS,
    _NET_INCOME,
    _INCOME_TAX,
)
# "<tag>:gap" is 1 where the tag holds the zero that ends its series
_GAP_FIELDS = {
    tag: f"{tag}:gap"
    for tag in (
        _INCOME_BEFORE_TAXES_MI,
        _INCOME_BEFORE_TAXES_EX,
        _NET_INCOME,
        _INCOME_TAX,
        _EQUITY_FULL,
        _EQUITY,
        _EPS_DILUTED,
        _LIABILITIES,
        _LIABILITIES_AND_EQUITY,
        _NET_INTEREST,
        *_REVENUE_FACTS,
        *_NET_INCOME_FACTS,
        *_INTEREST_EXPENSE_FACTS,
        *_CASH_FACTS,
    )
}
_GAP_TAGS = {field: tag for tag, field in _GAP_FIELDS.items()}
# a fact is zero on the days of the reports where a sibling has a fact without segment and it
# has none; for the minority interest the annual reports alone
_SIBLING_REPORT_TYPES = {_MINORITY_INCOME: _ANNUAL_REPORT}
_INCOME_BEFORE_TAXES_FACTS = frozenset((_INCOME_BEFORE_TAXES_MI, _INCOME_BEFORE_TAXES_EX))
_SIBLING_FACTS: dict[str, tuple[str, ...]] = {
    _EQUITY_FULL: (_EQUITY,),
    _INCOME_BEFORE_TAXES_MI: (_INCOME_BEFORE_TAXES_EX, _INCOME_TAX),
    _INCOME_BEFORE_TAXES_EX: (_INCOME_BEFORE_TAXES_MI, _INCOME_TAX),
    _MINORITY_INCOME: (_PROFIT_LOSS,),
    **dict.fromkeys(_DEBT_BALANCE_FACTS, (_ANNUAL_REPORT_FACT,)),
    **dict.fromkeys(_DEBT_NOTES_FACTS, (_ANNUAL_REPORT_FACT,)),
}

# not in the debt and not loaded by the indicators; balance facts for the indicators of the caller
_OPERATING_LEASES = (
    "us-gaap:OperatingLeaseLiabilityCurrent",
    "us-gaap:OperatingLeaseLiabilityNoncurrent",
)
GLOBAL_ANNUAL_US_GAAPS: list[str] = [
    "us-gaap:GainsLossesOnExtinguishmentOfDebt",
    "us-gaap:Assets",
    "us-gaap:StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    "us-gaap:StockholdersEquity",
    *_DEBT_BALANCE_FACTS,
    *_OPERATING_LEASES,
    "us-gaap:CashAndCashEquivalentsAtCarryingValue",
    "us-gaap:ShortTermInvestments",
    "us-gaap:AvailableForSaleSecuritiesCurrent",
    "us-gaap:MarketableSecuritiesCurrent",
    "us-gaap:AvailableForSaleSecuritiesDebtSecuritiesCurrent",
    "us-gaap:Liabilities",
    "us-gaap:LiabilitiesAndStockholdersEquity",
    "dei:EntityCommonStockSharesOutstanding",
    *_DEBT_NOTES_FACTS,
    *_CASH_FACTS[1:],
]
# the facts of the balance sheet: a report has them only for the day of its balance sheet
_BALANCE_FACTS = frozenset(GLOBAL_ANNUAL_US_GAAPS) - {
    _SHARES_FACT,
    "us-gaap:GainsLossesOnExtinguishmentOfDebt",
}

_GET_LTM_AMORTIZATION = IndicatorUtils.get_ltm_amortization
GLOBAL_CUSTOM_LTM_US_GAAPS: dict[str, CustomLtmStrategy] = {
    "us-gaap:DepreciationAmortizationAndAccretionNet": IndicatorUtils.get_ltm_amortization,
    "us-gaap:DepreciationAndAmortization": IndicatorUtils.get_ltm_amortization,
    "us-gaap:DepreciationDepletionAndAmortization": IndicatorUtils.get_ltm_amortization,
    "us-gaap:Depreciation": IndicatorUtils.get_ltm_amortization,
    "us-gaap:AmortizationOfIntangibleAssets": IndicatorUtils.get_ltm_amortization,
    _OTHER_DEPRECIATION: IndicatorUtils.get_ltm_amortization,
    _DEPRECIATION_NONPRODUCTION: IndicatorUtils.get_ltm_amortization,
}

FACT_GROUPS: dict[str, list[str]] = {
    "debt": [*_DEBT_BALANCE_FACTS, *_DEBT_NOTES_FACTS],
    "cash_equivalents": [_CASH_FACT, *_CASH_PART_FACTS, *_CASH_FACTS[1:]],
    "ebitda": [
        "us-gaap:OperatingIncomeLoss",
        "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet",
        "us-gaap:DepreciationDepletionAndAmortization",
        "us-gaap:Depreciation",
        "us-gaap:AmortizationOfIntangibleAssets",
        _OTHER_DEPRECIATION,
        _DEPRECIATION_NONPRODUCTION,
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
        "us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        _PROFIT_LOSS,
        _NET_INCOME_COMMON,
    ],
    "interest": [
        "us-gaap:InvestmentIncomeInterest",
        "us-gaap:InterestExpense",
        "us-gaap:InterestExpenseNonoperating",
        "us-gaap:InterestIncomeExpenseNet",
        "us-gaap:InterestIncomeExpenseNonoperatingNet",
    ],
    "depreciation_and_amortization": [
        "us-gaap:DepreciationAndAmortization",
        "us-gaap:DepreciationAmortizationAndAccretionNet",
        "us-gaap:DepreciationDepletionAndAmortization",
        "us-gaap:Depreciation",
        "us-gaap:AmortizationOfIntangibleAssets",
        _OTHER_DEPRECIATION,
        _DEPRECIATION_NONPRODUCTION,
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
    _drop_foreign_prices(indicators, merged_data, builders, valid_names)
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
    ciks = list(
        dict.fromkeys(
            _required_cik(asset) for asset in assets_with_ciks if asset["id"] in market_assets
        )
    )
    specs = [builders[name] for name in names_to_load if name in builders]
    concepts = list(dict.fromkeys(name for spec in specs for name in spec.get("concepts", ())))
    facts_names = list(
        dict.fromkeys(
            (
                *(fact for spec in specs for fact in spec["facts"]),
                *(fact for name in concepts for fact in _FORMER_FACTS[name]),
            )
        )
    )

    computed_names = [
        *facts_names,
        *(
            [SHARES_PERIOD_FIELD, FOREIGN_ANNUAL_REPORT_FIELD]
            if _SHARES_FACT in facts_names
            else []
        ),
        *(_CONCEPT_FIELDS[name] for name in concepts),
    ]
    tag_names = _series_tags(facts_names, concepts)
    fundamental_data = initialize_fundamental_data(stocks_market_data, computed_names)
    cik_assets: dict[str | None, list[str]] = {}
    for asset in assets_with_ciks:
        if asset["id"] in market_assets:
            cik_assets.setdefault(_required_cik(asset), []).append(asset["id"])

    times = np.array(fundamental_data.coords["time"].values, dtype="datetime64[ns]")
    time_sorted = bool(np.all(times[1:] >= times[:-1]))
    run_ends = np.searchsorted(times, times, side="right") if time_sorted else None
    asset_targets = _label_all_positions(fundamental_data, "asset")
    _warn_duplicate_axes(
        time_has_dups=time_sorted and bool(np.any(times[1:] == times[:-1])),
        asset_has_dups=len(asset_targets) != fundamental_data.sizes["asset"],
    )

    loaded = list(dict.fromkeys((*_requested_facts(tag_names, time_period), *_REPORT_DAY_FACTS)))
    series = _iter_series(
        _load_all_facts(ciks, loaded, min_date, max_date),
        facts_names,
        concepts,
        cik_assets,
        time_period,
        build_period_strategy,
        build_instant_strategy,
    )
    _write_series(fundamental_data, series, times, run_ends, asset_targets)
    return fundamental_data


def _series_tags(facts_names: list[str], concepts: list[str]) -> list[str]:
    tags = [_GAP_TAGS.get(name, name) for name in facts_names]
    tags += [tag for name in concepts for tag in _CONCEPTS[name].tags]
    return list(dict.fromkeys(tags))


def _indicator_tags(spec: IndicatorSpec) -> list[str]:
    return _series_tags(spec["facts"], spec.get("concepts", []))


def _requested_facts(facts_names: list[str], time_period: str) -> list[str]:
    """With each fact, the facts its series is built with, so that the series does not depend
    on the other requested facts."""
    loaded = dict.fromkeys(facts_names)
    for fact in facts_names:
        loaded.update(dict.fromkeys(_SIBLING_FACTS.get(fact, ())))
        loaded.update(dict.fromkeys(_CANDIDATE_LISTS.get(fact, ())))
        if fact in GLOBAL_CUSTOM_LTM_US_GAAPS:
            loaded.update(dict.fromkeys(GLOBAL_CUSTOM_LTM_US_GAAPS))
        if fact in _SUCCESSOR_FACTS:
            loaded[_SUCCESSOR_FACTS[fact]] = None
        if fact in _CASH_PART_FACTS:  # the reports of the cash reset the parts
            loaded.update(dict.fromkeys(_CASH_FACTS))
    if any(fact in _BALANCE_FACTS for fact in facts_names) or (
        time_period == "ltm" and any(fact in _ENDING_FACTS for fact in facts_names)
    ):
        loaded[_ANNUAL_REPORT_FACT] = None
    return list(loaded)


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


def _year_to_date_series(
    named_by_fact: dict[str, list[SecFact]],
    time_period: str,
    build_period_strategy: PeriodStrategy,
) -> dict[str, SeriesDict]:
    series: dict[str, SeriesDict] = {}
    default_strategy = build_period_strategy is IndicatorUtils.build_ltm_with_remove_gaps
    for fact_name, named_reports in named_by_fact.items():
        if time_period == "ltm" and fact_name in GLOBAL_CUSTOM_LTM_US_GAAPS:
            # no gap zero: the amortization is not zero while another amortization is reported
            series[fact_name] = IndicatorUtils.get_ltm_from_year_to_date(
                named_reports, fill_gaps=False
            )
        elif fact_name in _YEAR_TO_DATE_CANDIDATES or fact_name in _YEAR_TO_DATE_FACTS:
            if time_period == "ltm" and not default_strategy:
                continue  # a strategy of the caller builds the LTM series (_compute_series)
            if time_period == "ltm":
                series[fact_name] = IndicatorUtils.get_ltm_from_year_to_date(named_reports)
            else:
                facts = IndicatorUtils.get_filtered(_without_segment(named_reports), [fact_name])
                period = PeriodIndicatorBuilder(
                    fact_name, [fact_name], True, time_period, build_period_strategy
                )
                series[fact_name] = period.build_series_dict(facts)
    return series


def _point_in_time_series(
    fact_name: str,
    year_to_date: dict[str, SeriesDict],
    named_reports: list[SecFact],
    by_segments: Callable[[], SeriesDict],
) -> SeriesDict:
    """The sums of the segments (by_segments) give the points before the first point by the facts
    without segment of the fact or of another candidate of its list, and none from that day on:
    no point depends on the reports after its day."""
    own = year_to_date.get(fact_name)
    if own is None:
        return by_segments()
    if fact_name in _YEAR_TO_DATE_CANDIDATES:
        return own
    starts = [
        min(year_to_date[other])
        for other in _fallback_list(fact_name)
        if year_to_date.get(other)
    ]
    if not starts:
        return by_segments()
    start = min(starts)
    if not any(fact["report_date"][:10] < start for fact in named_reports):
        return own
    before = {day: value for day, value in by_segments().items() if day[:10] < start}
    return dict(sorted({**before, **own}.items()))


def _fallback_list(fact_name: str) -> Sequence[str]:
    if fact_name == _INTEREST_EXPENSE_DEBT:  # an indicator by itself: depends on no other tag
        return (fact_name,)
    if fact_name in GLOBAL_CUSTOM_LTM_US_GAAPS:
        return tuple(GLOBAL_CUSTOM_LTM_US_GAAPS)
    return _CANDIDATE_LISTS.get(fact_name, (fact_name,))


def _instant_facts(fact_name: str, named_reports: list[SecFact]) -> list[SecFact]:
    return _without_segment(IndicatorUtils.get_filtered(named_reports, [fact_name]))


_CURRENCY_FACTS = (_ANNUAL_REPORT_FACT, _NET_INCOME, _PROFIT_LOSS)
# the cover-page shares give the annual report days of the IFRS filers: they have no us-gaap tag
_REPORT_DAY_FACTS = (*_CURRENCY_FACTS, _SHARES_FACT)


def _has_currency_besides_usd(facts: list[SecFact]) -> bool:
    measures: set[str] = set()
    ratios: list[list[str]] = []
    for fact in facts:
        unit = fact.get("unit")
        if isinstance(unit, str):
            measures.add(unit)
        elif unit:
            ratios.append(unit)
    units: list[str | list[str]] = [*measures, *ratios]
    return any(_currency(unit) not in ("", _USD) for unit in units)


def _dominant(counts: collections.Counter[str]) -> str:
    return min(counts, key=lambda currency: (-counts[currency], currency))


def _report_currencies(facts: Iterable[SecFact]) -> dict[object, str]:
    """USD where a main line (_CURRENCY_FACTS) is in USD, else the most common currency."""
    main: dict[object, collections.Counter[str]] = {}
    other: dict[object, collections.Counter[str]] = {}
    for fact in facts:
        currency = _currency(fact.get("unit"))
        if not currency:
            continue
        is_main = fact["fact_name"] in _CURRENCY_FACTS and fact.get("segment") is None
        by_report = main if is_main else other
        report_id = fact["report_id"]
        counts = by_report.get(report_id)
        if counts is None:
            counts = by_report[report_id] = collections.Counter()
        counts[currency] += 1
    currencies = {report_id: _dominant(counts) for report_id, counts in other.items()}
    for report_id, counts in main.items():
        currencies[report_id] = _USD if _USD in counts else _dominant(counts)
    return currencies


def _in_report_currency(reports: list[SecFact], currencies: dict[object, str]) -> list[SecFact]:
    kept = [
        fact
        for fact in reports
        if not (currency := _currency(fact.get("unit")))
        or currency == currencies.get(fact["report_id"], currency)
    ]
    return reports if len(kept) == len(reports) else kept


def _annual_reports_of(facts: Iterable[SecFact]) -> dict[object, tuple[str, str]]:
    return {
        fact["report_id"]: (fact["report_date"][:10], fact["report_type"])
        for fact in facts
        if fact["report_type"] in _PRICE_ANNUAL_REPORT_TYPES and fact["fact_name"] in _REPORT_DAY_FACTS
    }


def _foreign_annual_report_days(
    annual: dict[object, tuple[str, str]], currencies: dict[object, str]
) -> SeriesDict:
    days: SeriesDict = {}
    for report_id, (day, report_type) in annual.items():
        foreign = report_type in _FOREIGN_ANNUAL_REPORT_TYPES or currencies.get(report_id, _USD) != _USD
        days[day] = max(days.get(day) or 0.0, float(foreign))
    return dict(sorted(days.items()))


_SHORT_HOLD = datetime.timedelta(days=IndicatorUtils.BORDER_MAX_GAP_DAYS)
_LONG_HOLD = datetime.timedelta(days=IndicatorUtils.BORDER_FOREIGN_MAX_GAP_DAYS)


def _foreign_hold_end_days(
    series: SeriesDict, foreign_days: frozenset[datetime.date], annual_days: list[str]
) -> set[str]:
    if not foreign_days:
        return set()
    days = sorted(series)
    today = datetime.date.today()
    ends: set[str] = set()
    for position, day in enumerate(days):
        start = _calendar_day(day)
        if start is None or start not in foreign_days:
            continue
        later = bisect.bisect_right(annual_days, day[:10])
        if later == len(annual_days):
            continue
        end = max(start + _SHORT_HOLD, datetime.date.fromisoformat(annual_days[later]))
        following = _calendar_day(days[position + 1]) if position + 1 < len(days) else None
        if end < start + _LONG_HOLD and end <= today and (following is None or end < following):
            ends.add(end.isoformat())
    return ends


_REPORT_ID = operator.itemgetter("report_id")
_REPORT_DATE = operator.itemgetter("report_date")


@functools.lru_cache(maxsize=1 << 16)
def _calendar_day(text: str) -> datetime.date | None:
    day = text[:10]
    if len(day) == 10 and day[4] == "-" and day[7] == "-":
        try:
            return datetime.date.fromisoformat(day)
        except ValueError:
            return _calendar_day_by_parts(day)
    return _calendar_day_by_parts(day)


def _calendar_day_by_parts(day: str) -> datetime.date | None:
    parts = day.split("-")
    if len(parts) != 3:  # the series builder rejects such a date with its own message
        return None
    year, month, number = (int(part) for part in parts)
    return datetime.date(year, month, number)


def _without_old_comparatives(reports: list[SecFact]) -> list[SecFact]:
    """Without the facts of the reports that give the tag only for a period long past."""
    ends: dict[str, set[str]] = {}
    for fact in itertools.filterfalse(_SEGMENT_OF, reports):
        if fact.get("segment") is None:
            period = fact["period"]
            if period:
                key = str(fact["report_id"])
                end = period[-1] if isinstance(period, list) else period
                known = ends.get(key)
                if known is None:
                    ends[key] = {end}
                else:
                    known.add(end)
    newest: dict[str, datetime.date] = {}
    for key, texts in ends.items():
        days = [day for day in map(_calendar_day, texts) if day]
        if days:
            newest[key] = max(days)

    filed_reports = set(
        zip(map(str, map(_REPORT_ID, reports)), map(_REPORT_DATE, reports), strict=True)
    )
    comparative_only: set[tuple[str, str]] = set()
    for report in filed_reports:
        last = newest.get(report[0])
        filed = _calendar_day(report[1])
        if last is not None and filed is not None and (filed - last).days > _COMPARATIVE_ONLY_DAYS:
            comparative_only.add(report)
    if not comparative_only:
        return reports
    return [
        fact
        for fact in reports
        if (str(fact["report_id"]), fact["report_date"]) not in comparative_only
    ]


def _with_segment_totals(
    reports: list[SecFact],
    axis: str,
    distinct: bool = False,
    skip_reports: Collection[Hashable] = (),
) -> list[SecFact]:
    """A report that gives the tag by the members of the axis only gets a fact without segment:
    their sum, or the largest member where it is the sum of the others (their parent).
    With distinct, equal values are one member under two names."""
    members = [
        fact
        for fact in reports
        if isinstance(segment := fact.get("segment"), list)
        and len(segment) == 1
        and segment[0].get("dimension") == axis
        and fact["value"] is not None
        and fact["report_id"] not in skip_reports
    ]
    if not members:
        return reports
    total_known = {
        (str(fact["report_id"]), str(fact["period"])) for fact in _without_segment(reports)
    }
    classes: dict[tuple[str, str], list[SecFact]] = {}
    for fact in members:
        key = (str(fact["report_id"]), str(fact["period"]))
        if key not in total_known:
            classes.setdefault(key, []).append(fact)

    def total(facts: list[SecFact]) -> float:
        values = [cast("float", fact["value"]) for fact in facts]
        if not distinct:
            return sum(values)
        parts = sorted(set(values))
        others = sum(parts[:-1])
        parent = len(parts) > 2 and abs(parts[-1] - others) <= 0.001 * abs(parts[-1])
        return parts[-1] if parent else others + parts[-1]

    totals = [
        cast("SecFact", {**facts[0], "segment": None, "value": total(facts)})
        for facts in classes.values()
    ]
    return [*reports, *totals]


def _shares_period_days(named_reports: list[SecFact]) -> SeriesDict:
    builder = InstantIndicatorBuilder(_SHARES_FACT, [_SHARES_FACT], True)
    periods = builder.build_period_dict(_instant_facts(_SHARES_FACT, named_reports))
    return {
        day: float(np.datetime64(period.date(), "D").astype(np.int64))
        for day, period in periods.items()
    }


def _report_days(fact_name: str, named_reports: list[SecFact]) -> set[str]:
    builder = InstantIndicatorBuilder(fact_name, [fact_name], True)
    return set(builder.build_period_dict(_instant_facts(fact_name, named_reports)))


def _cash_part_resets(
    facts_names: list[str], reports_by_name: dict[str, list[SecFact]]
) -> dict[str, SeriesDict]:
    """Zero for the parts of the cash on the days of the reports with a cash tag and without the
    part: the part of the report before is not carried to the new cash."""
    parts = [part for part in _CASH_PART_FACTS if part in facts_names]
    if not parts:
        return {}
    cash_days: set[str] = set()
    for tag in _CASH_FACTS:
        cash_days |= _report_days(tag, reports_by_name.get(tag, []))
    return {
        part: {day: 0.0 for day in cash_days - _report_days(part, reports_by_name.get(part, []))}
        for part in parts
    }


def _with_successor_facts(
    fact_name: str, facts_names: list[str], reports_by_name: dict[str, list[SecFact]]
) -> list[SecFact]:
    facts = reports_by_name.get(fact_name, [])
    successor = _SUCCESSOR_FACTS.get(fact_name)
    if successor is None or successor not in facts_names:
        return facts
    reported = {fact["report_id"] for fact in _without_segment(facts)}
    # a report with the fact in segments alone takes the successor facts without segment alone
    in_segments = {fact["report_id"] for fact in facts} - reported
    return facts + [
        {**fact, "fact_name": fact_name}
        for fact in reports_by_name.get(successor, [])
        if fact["report_id"] not in reported
        and (fact["report_id"] not in in_segments or fact.get("segment") is None)
    ]


def _balance_day_facts(reports_by_name: dict[str, list[SecFact]]) -> dict[str, list[SecFact]]:
    """Without the comparative columns of the balance sheet: the day of the balance sheet of a
    report is the latest end of its total assets without segment."""
    balance_days: dict[str, str] = {}
    for fact in _without_segment(reports_by_name.get(_ANNUAL_REPORT_FACT, [])):
        period = fact["period"]
        if isinstance(period, str):
            balance_days[fact["report_id"]] = max(balance_days.get(fact["report_id"], ""), period)
    if not balance_days:
        return dict(reports_by_name)
    return {
        fact_name: (
            [
                fact
                for fact in facts
                if (day := balance_days.get(fact["report_id"])) is None
                or (period := fact["period"]) is not None
                and (period if isinstance(period, str) else period[-1]) == day
            ]
            if fact_name in _BALANCE_FACTS
            else facts
        )
        for fact_name, facts in reports_by_name.items()
    }


def _annual_reports(named_reports: list[SecFact]) -> list[tuple[str, str]]:
    return sorted(
        {
            (fact["report_date"][:10], fact["report_id"])
            for fact in named_reports
            if fact["report_type"] in _ANNUAL_REPORT
        }
    )


def _series_end_days(
    series: SeriesDict, named_reports: list[SecFact], annual_reports: list[tuple[str, str]]
) -> set[str]:
    """Days of the annual reports that end the series: the first annual report after a report
    with the fact that does not have the fact, where the series holds a value other than zero up
    to that day."""
    own_ids = {fact["report_id"] for fact in named_reports}
    own_days = {fact["report_date"][:10] for fact in named_reports}
    events = sorted(
        [(day, False, "") for day in own_days]
        + [(day, True, report_id) for day, report_id in annual_reports]
    )
    days = sorted(series)
    end_days: set[str] = set()
    reported = False
    for day, is_annual, report_id in events:
        if not is_annual:
            reported = True
        elif reported and report_id not in own_ids:
            reported = False
            position = bisect.bisect_left(days, day)
            last = series[days[position - 1]] if position > 0 else None
            if day not in series and last is not None and not np.isnan(last) and last != 0:
                end_days.add(day)
    return end_days


def _gap_series(series: SeriesDict, gap_days: set[str]) -> SeriesDict:
    """1 on the gap zeros of the series, 0 on its values; NaN where the value is missing,
    so that the field is forward filled as the series is."""
    return {
        day: 1.0 if day in gap_days else (np.nan if value is None or np.isnan(value) else 0.0)
        for day, value in series.items()
    }


def _filed_days(facts: Iterable[SecFact], report_types: Collection[str]) -> set[str]:
    return {fact["report_date"][:10] for fact in facts if fact["report_type"] in report_types}


class _ReportDays:

    def __init__(self, reports_by_name: dict[str, list[SecFact]]) -> None:
        self._reports: dict[str, list[SecFact]] = reports_by_name
        self._plain: dict[str, list[SecFact]] = {}
        self._days: dict[tuple[str, tuple[str, ...] | None], set[str]] = {}
        self._joined: dict[tuple[Hashable, tuple[str, ...]], set[str]] = {}

    def filed(self, tag: str, report_types: tuple[str, ...] | None = None) -> set[str]:
        key = (tag, report_types)
        days = self._days.get(key)
        if days is None:
            facts = self._plain.get(tag)
            if facts is None:
                facts = self._plain[tag] = _without_segment(self._reports.get(tag, []))
            days = self._days[key] = (
                {fact["report_date"][:10] for fact in facts}
                if report_types is None
                else _filed_days(facts, report_types)
            )
        return days

    def filed_any(
        self, tags: tuple[str, ...] | frozenset[str], report_types: tuple[str, ...]
    ) -> set[str]:
        key = (tags, report_types)
        days = self._joined.get(key)
        if days is None:
            days = self._joined[key] = set().union(
                *(self.filed(tag, report_types) for tag in tags)
            )
        return days


def _segment_balance_days(
    fact_name: str,
    reports_by_name: dict[str, list[SecFact]],
    all_by_name: dict[str, list[SecFact]],
) -> set[str]:
    """Days of the reports with the balance fact in segments alone at the day of their balance
    sheet and without segment for an earlier day only (its comparative column): it is reported."""
    if fact_name not in _BALANCE_FACTS:
        return set()
    in_segments = {
        fact["report_id"]: fact["report_date"][:10]
        for fact in reports_by_name.get(fact_name, [])
        if fact.get("segment") is not None
    }
    earlier = {fact["report_id"] for fact in _without_segment(all_by_name.get(fact_name, []))}
    return {day for report_id, day in in_segments.items() if report_id in earlier}


def _sibling_zero_days(
    fact_name: str,
    series: SeriesDict,
    reports_by_name: dict[str, list[SecFact]],
    all_by_name: dict[str, list[SecFact]],
    report_days: _ReportDays,
) -> set[str]:
    """Days of the reports where a sibling of the fact has a fact without segment and the fact
    has none; for the income before taxes only after the first value of its series."""
    siblings = _SIBLING_FACTS.get(fact_name, ())
    if not siblings:
        return set()
    if fact_name in _INCOME_BEFORE_TAXES_FACTS:
        reported = [
            day for day, value in series.items() if value is not None and not np.isnan(value)
        ]
        if not reported:
            return set()
        first = min(reported)
    else:
        first = ""
    own_days = report_days.filed(fact_name) | _segment_balance_days(
        fact_name, reports_by_name, all_by_name
    )
    sibling_days = report_days.filed_any(
        siblings, _SIBLING_REPORT_TYPES.get(fact_name, _ORIGINAL_REPORT_TYPES)
    )
    zero_days = {day for day in sibling_days - own_days if day not in series and day > first}
    if fact_name not in _DEBT_FACTS:
        return zero_days
    # a debt tag given in the annual report alone stays through the 10-Q that give no debt tag
    first_quarterly = min(report_days.filed(fact_name, _QUARTERLY_REPORT), default=None)
    debt_days = report_days.filed_any(_DEBT_FACTS, _QUARTERLY_REPORT)
    annual_days = report_days.filed_any(siblings, _ANNUAL_REPORT)
    return {
        day
        for day in zero_days
        if day in annual_days
        or day in debt_days
        or (first_quarterly is not None and day > first_quarterly)
    }


def _candidate_stale_days(
    fact_name: str,
    series: SeriesDict,
    named_reports: list[SecFact],
    reports_by_name: dict[str, list[SecFact]],
    report_days: _ReportDays,
) -> set[str]:
    """Days after the first point of the series of the reports where another candidate of the
    list of the fact has a fact without segment and the fact has none, nor a point of the series."""
    others = tuple(other for other in _CANDIDATE_LISTS.get(fact_name, ()) if other != fact_name)
    if not series or not any(reports_by_name.get(other) for other in others):
        return set()
    first = min(series)
    own_days = _filed_days(_without_segment(named_reports), _REPLACING_REPORT_TYPES)
    return {
        day
        for day in report_days.filed_any(others, _REPLACING_REPORT_TYPES) - own_days
        if day > first and day not in series
    }


def _iter_series(
    all_facts: Iterable[tuple[str, list[SecFact]]],
    facts_names: list[str],
    concepts: list[str],
    cik_assets: dict[str | None, list[str]],
    time_period: str,
    build_period_strategy: PeriodStrategy,
    build_instant_strategy: InstantStrategy,
) -> Generator[tuple[str, str, SeriesDict]]:
    tag_names = _series_tags(facts_names, concepts)
    loaded_names = _requested_facts(tag_names, time_period)
    for cik_reports in all_facts:
        asset_names = cik_assets.get(cik_reports[0])
        if not asset_names:
            continue

        raw_by_name: dict[str, list[SecFact]] = {}
        for report in cik_reports[1]:
            name = report["fact_name"]
            named = raw_by_name.get(name)
            if named is None:
                raw_by_name[name] = [report]
            else:
                named.append(report)
        currencies = (
            _report_currencies(cik_reports[1])
            if _has_currency_besides_usd(cik_reports[1])
            else {}
        )
        annual = _annual_reports_of(
            fact for name in _REPORT_DAY_FACTS for fact in raw_by_name.get(name, [])
        )
        annual_days = sorted(
            {day for day, report_type in annual.values() if report_type in _ANNUAL_ORIGINAL_TYPES}
        )
        all_by_name = {
            name: _without_old_comparatives(
                _in_report_currency(reports, currencies) if currencies else reports
            )
            for name, reports in raw_by_name.items()
        }
        if _SHARES_FACT in all_by_name:
            all_by_name[_SHARES_FACT] = _with_segment_totals(
                all_by_name[_SHARES_FACT], _CLASS_OF_STOCK_AXIS
            )
        for name in _DEBT_FACTS & all_by_name.keys():
            for axis in (_PRODUCT_AXIS, _BUSINESS_SEGMENTS_AXIS):
                all_by_name[name] = _with_segment_totals(all_by_name[name], axis, distinct=True)
        with_revenue = {
            fact["report_id"]
            for name in _REVENUE_FACTS
            for fact in _without_segment(all_by_name.get(name, []))
        }
        for name in _REVENUE_FACTS:
            if name in all_by_name:
                all_by_name[name] = _with_segment_totals(
                    all_by_name[name], _PRODUCT_AXIS, distinct=True, skip_reports=with_revenue
                )
        reports_by_name = _balance_day_facts(all_by_name)
        report_days = _ReportDays(reports_by_name)

        resets = _cash_part_resets(tag_names, reports_by_name)
        annual_reports = _annual_reports(reports_by_name.get(_ANNUAL_REPORT_FACT, []))
        named_by_fact = {
            fact_name: _with_successor_facts(fact_name, loaded_names, reports_by_name)
            for fact_name in loaded_names
        }
        year_to_date = _year_to_date_series(named_by_fact, time_period, build_period_strategy)
        tag_series: dict[str, SeriesDict] = {}
        tag_gaps: dict[str, SeriesDict] = {}
        for fact_name in tag_names:
            named_reports = named_by_fact[fact_name]
            segment_reports = cik_reports[1]
            earlier_reports = named_reports
            if GLOBAL_CUSTOM_LTM_US_GAAPS.get(fact_name) is _GET_LTM_AMORTIZATION:
                segment_reports = raw_by_name.get(fact_name, [])
                if currencies:
                    segment_reports = _in_report_currency(segment_reports, currencies)
                earlier_reports = segment_reports

            def by_segments(
                fact_name: str = fact_name,
                reports: list[SecFact] = segment_reports,
                named_reports: list[SecFact] = named_reports,
            ) -> SeriesDict:
                return _compute_series(
                    fact_name,
                    reports,
                    named_reports,
                    time_period,
                    build_period_strategy,
                    build_instant_strategy,
                )

            series = _point_in_time_series(fact_name, year_to_date, earlier_reports, by_segments)
            if resets.get(fact_name):
                series = dict(sorted({**series, **resets[fact_name]}.items()))
            foreign_days = _foreign_annual_days(named_reports)
            gap_days = (
                IndicatorUtils.gap_zero_days(series, foreign_days)
                if fact_name in _GAP_FIELDS
                else set()
            )
            hold_ends = _foreign_hold_end_days(series, foreign_days, annual_days)
            if hold_ends:
                series = dict(sorted({**series, **dict.fromkeys(hold_ends, 0.0)}.items()))
                gap_days |= hold_ends
            end_days = (
                _series_end_days(series, named_reports, annual_reports)
                if time_period == "ltm" and fact_name in _ENDING_FACTS
                else set()
            )
            if end_days:
                series = dict(sorted({**series, **dict.fromkeys(end_days, 0.0)}.items()))
                gap_days |= end_days
            zero_days = _sibling_zero_days(
                fact_name, series, reports_by_name, all_by_name, report_days
            )
            if zero_days:
                series = dict(sorted({**series, **dict.fromkeys(zero_days, 0.0)}.items()))
                if fact_name in _GAP_FIELDS:
                    gap_days |= zero_days
            tag_series[fact_name] = series
            if fact_name in _GAP_FIELDS:
                stale_days = _candidate_stale_days(
                    fact_name, series, named_reports, reports_by_name, report_days
                )
                gaps = {**_gap_series(series, gap_days), **dict.fromkeys(stale_days, 1.0)}
                tag_gaps[fact_name] = dict(sorted(gaps.items()))

        fields: list[tuple[str, SeriesDict]] = []
        for fact_name in facts_names:
            if fact_name in _GAP_TAGS:
                fields.append((fact_name, tag_gaps[_GAP_TAGS[fact_name]]))
                continue
            fields.append((fact_name, tag_series[fact_name]))
            if fact_name == _SHARES_FACT:
                fields.append(
                    (SHARES_PERIOD_FIELD, _shares_period_days(reports_by_name.get(fact_name, [])))
                )
                fields.append(
                    (
                        FOREIGN_ANNUAL_REPORT_FIELD,
                        _foreign_annual_report_days(annual, currencies),
                    )
                )
        if concepts:
            frame = _DayFrame(tag_series, tag_gaps)
            for name in concepts:
                values = _CONCEPTS[name].build(frame)
                fields.append((_CONCEPT_FIELDS[name], frame.series(values)))
        # share classes of one company are several assets of one CIK
        for asset_name in asset_names:
            for field_name, series in fields:
                yield (asset_name, field_name, series)


def _moment(date: str) -> np.datetime64:
    try:
        return np.datetime64(date)
    except ValueError:  # dates numpy does not parse, e.g. "2020-2-5", as pandas did before
        return pd.Timestamp(date).to_datetime64()


def _is_calendar_day(text: object) -> bool:
    return (
        isinstance(text, str)
        and len(text) == 10
        and text[4] == "-"
        and text[7] == "-"
        and text.isascii()
        and (text[:4] + text[5:7] + text[8:]).isdigit()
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
    row_assets: list[int] = []
    row_fields: list[int] = []
    row_sizes: list[int] = []
    starts: list[int] = []
    written: list[float | None] = []
    count = len(times)
    moments: dict[str, np.datetime64] = {}
    start_of: dict[str, int] = {}
    calendar_days: set[str] = set()
    for asset_name, fact_name, points in series:
        if run_ends is None:
            if points:
                raise KeyError(next(iter(points)))
            continue
        if not moments.keys() >= points.keys():
            for date in points:
                if date not in moments:
                    moments[date] = _moment(date)
                    start_of[date] = int(np.searchsorted(times, moments[date], side="left"))
                    if _is_calendar_day(date):
                        calendar_days.add(date)
        # in the order of the days: of the points of one cell of the axis the latest stays
        if calendar_days.issuperset(points):
            dates = sorted(points)
        else:
            dates = sorted(points, key=moments.__getitem__)
        row = list(map(start_of.__getitem__, dates))
        while row and row[-1] == count:
            row.pop()
        if not row:
            continue
        values = list(map(points.__getitem__, dates[: len(row)]))
        for asset_position in asset_positions[asset_name]:
            row_assets.append(asset_position)
            row_fields.append(field_positions[fact_name])
            row_sizes.append(len(row))
            starts += row
            written += values

    sizes = np.array(row_sizes, dtype=np.intp)
    asset_idx = np.repeat(np.array(row_assets, dtype=np.intp), sizes)
    field_idx = np.repeat(np.array(row_fields, dtype=np.intp), sizes)
    time_idx = np.array(starts, dtype=np.intp)
    cells = np.array(written, dtype=np.float64)
    if run_ends is not None and len(time_idx) and bool(np.any(run_ends != np.arange(count) + 1)):
        runs = run_ends[time_idx] - time_idx
        first = np.repeat(np.cumsum(runs) - runs, runs)
        time_idx = np.repeat(time_idx, runs) + (np.arange(len(first)) - first)
        asset_idx = np.repeat(asset_idx, runs)
        field_idx = np.repeat(field_idx, runs)
        cells = np.repeat(cells, runs)
    positions = {"asset": asset_idx, "time": time_idx, "field": field_idx}
    fundamental_data.values[tuple(positions[str(dim)] for dim in fundamental_data.dims)] = cells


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


def _drop_foreign_prices(
    indicators: xr.DataArray,
    merged_data: xr.DataArray,
    builders: dict[str, IndicatorSpec],
    names: Sequence[str],
) -> None:
    """After the ffill: it must not carry the prices of the days before a foreign report."""
    if FOREIGN_ANNUAL_REPORT_FIELD not in merged_data.coords["field"].values:
        return
    slab_dims = [dim for dim in indicators.dims if dim != "field"]
    foreign_field = merged_data.sel(field=FOREIGN_ANNUAL_REPORT_FIELD, drop=True)
    foreign = foreign_field.transpose(*slab_dims).values == 1
    if not foreign.any():
        return
    values = np.moveaxis(indicators.values, indicators.dims.index("field"), 0)
    positions = _label_all_positions(indicators, "field")
    for name in dict.fromkeys(names):
        if builders[name]["build"] in _SPLIT_CUMPROD_BUILDERS:
            for position in positions[name].tolist():
                values[position][foreign] = np.nan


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


_Values = npt.NDArray[np.float64]
_Flags = npt.NDArray[np.bool_]


class _Frame(Protocol):
    def value(self, tag: str) -> _Values: ...

    def gap(self, tag: str) -> _Flags: ...


class _DayFrame:
    def __init__(self, series: dict[str, SeriesDict], gaps: dict[str, SeriesDict]) -> None:
        moments: dict[str, np.datetime64] = {}
        for points in (*series.values(), *gaps.values()):
            for day in points:
                if day not in moments:
                    moments[day] = _moment(day)
        self._days: list[str] = sorted(moments, key=moments.__getitem__)
        self._positions: dict[str, int] = {day: position for position, day in enumerate(self._days)}
        self._series: dict[str, SeriesDict] = series
        self._gaps: dict[str, SeriesDict] = gaps

    def _filled(self, points: SeriesDict) -> _Values:
        values = np.full(len(self._days), np.nan)
        for day, value in points.items():
            if value is not None:
                values[self._positions[day]] = value
        known = np.where(np.isnan(values), 0, np.arange(len(values)))
        return values[np.maximum.accumulate(known)]

    def value(self, tag: str) -> _Values:
        return self._filled(self._series.get(tag, {}))

    def gap(self, tag: str) -> _Flags:
        return self._filled(self._gaps.get(tag, {})) == 1

    def series(self, values: _Values) -> SeriesDict:
        return {
            day: float(value)
            for day, value in zip(self._days, values.tolist(), strict=True)
            if not np.isnan(value)
        }


class _CubeFrame:
    """The fields of a cube of facts; a tag or a gap field the cube does not have is empty."""

    def __init__(self, cube: xr.DataArray) -> None:
        self._cube: xr.DataArray = cube
        self._fields: set[object] = set(cube.coords["field"].values.tolist())
        self._template: xr.DataArray = cube.isel(field=0, drop=True)

    def value(self, tag: str) -> _Values:
        if tag not in self._fields:
            return np.full(self._template.shape, np.nan)
        return np.asarray(self._cube.sel(field=tag).values, dtype=np.float64)

    def gap(self, tag: str) -> _Flags:
        if _GAP_FIELDS[tag] not in self._fields:
            return np.zeros(self._template.shape, dtype=np.bool_)
        return np.asarray(self._cube.sel(field=_GAP_FIELDS[tag]).values == 1)

    def wrap(self, values: _Values) -> xr.DataArray:
        return self._template.copy(data=values)


class _Reported(NamedTuple):
    value: _Values
    gap: _Flags


def _reported(frame: _Frame, tag: str) -> _Reported:
    return _Reported(frame.value(tag), frame.gap(tag))


def _zero_filled(values: _Values) -> _Values:
    return np.where(np.isnan(values), 0.0, values)


def _first_known(*candidates: _Values) -> _Values:
    result = candidates[-1]
    for candidate in reversed(candidates[:-1]):
        result = np.where(np.isnan(candidate), result, candidate)
    return result


def _first_reported(*candidates: _Reported, hold_stale: bool = False) -> _Reported:
    """The first candidate with a value that is not a gap zero; without one, the first candidate,
    or a gap zero where it has no value and any candidate is a gap zero. With hold_stale, the
    last value of a candidate marked as a gap is kept until another candidate has a value."""
    first = candidates[0]
    any_gap = first.gap
    for candidate in candidates[1:]:
        any_gap = any_gap | candidate.gap
    ended = np.isnan(first.value) & any_gap
    value, gap = np.where(ended, 0.0, first.value), first.gap | ended
    if hold_stale:
        for candidate in reversed(candidates):
            stale = candidate.gap & ~np.isnan(candidate.value) & (candidate.value != 0)
            value = np.where(stale, candidate.value, value)
    for candidate in reversed(candidates):
        usable = ~candidate.gap & ~np.isnan(candidate.value)
        value = np.where(usable, candidate.value, value)
        gap = gap & ~usable
    return _Reported(value, gap)


def _first_of(frame: _Frame, tags: Iterable[str]) -> _Values:
    return _first_reported(*(_reported(frame, tag) for tag in tags), hold_stale=True).value


def _revenue(frame: _Frame) -> _Values:
    """Without the Revenues tag, the revenue of a bank: the net interest income and the noninterest
    income (its revenue from contracts is a part of the noninterest income)."""
    revenue = _first_reported(*(_reported(frame, tag) for tag in _REVENUE_FACTS), hold_stale=True)
    bank = frame.value(_NET_INTEREST) + frame.value(_NONINTEREST_INCOME)
    total = _reported(frame, _REVENUE_FACTS[0])
    missing = np.isnan(total.value) | total.gap
    return np.where(missing & ~np.isnan(bank) & (bank != 0), bank, revenue.value)


def _interest_expense(frame: _Frame) -> _Values:
    """Where the reports give no expense tag (its last value is not held then): the expense in
    the net interest line, the interest income less the net."""
    expense = _first_reported(
        *(_reported(frame, tag) for tag in _INTEREST_EXPENSE_FACTS), hold_stale=True
    )
    net = _zero_filled(frame.value(_NET_INTEREST))
    in_net = _zero_filled(frame.value(_INTEREST_INCOME)) - net
    from_net = (net != 0) & (in_net > 0) & ((_zero_filled(expense.value) == 0) | expense.gap)
    return np.where(from_net, in_net, expense.value)


def _equity(frame: _Frame) -> _Reported:
    """The equity with the minority interest, except where it is negative and the equity of the
    parent positive; else the equity of the parent."""
    full = _reported(frame, _EQUITY_FULL)
    equity = _reported(frame, _EQUITY)
    wrong_sign = (full.value < 0) & (equity.value > 0)
    full = _Reported(np.where(wrong_sign, np.nan, full.value), full.gap & ~wrong_sign)
    return _first_reported(full, equity)


def _plus_tax(frame: _Frame, income: _Reported) -> _Reported:
    income_tax = _reported(frame, _INCOME_TAX)
    return _Reported(income.value + income_tax.value, income.gap | income_tax.gap)


def _income_before_taxes(frame: _Frame, *order: str) -> _Values:
    return _first_reported(
        *(_reported(frame, tag) for tag in order),
        _plus_tax(frame, _reported(frame, _PROFIT_LOSS)),
        _plus_tax(frame, _reported(frame, _NET_INCOME)),
    ).value


def _liabilities(frame: _Frame) -> _Values:
    total = _reported(frame, _LIABILITIES_AND_EQUITY)
    equity = _equity(frame)
    computed = _Reported(total.value - equity.value, total.gap | equity.gap)
    return _first_reported(_reported(frame, _LIABILITIES), computed).value


def _net_income(frame: _Frame) -> _Values:
    profit = _reported(frame, _PROFIT_LOSS)
    minority = _zero_filled(frame.value(_MINORITY_INCOME))
    return _first_reported(
        _reported(frame, _NET_INCOME),
        _reported(frame, _NET_INCOME_COMMON),
        _Reported(profit.value - minority, profit.gap),
    ).value


def _eps(frame: _Frame) -> _Values:
    diluted = _reported(frame, _EPS_DILUTED)
    return _first_known(
        np.where(diluted.gap, np.nan, diluted.value),
        frame.value(_EPS),
        frame.value(_EPS_CONTINUING),
        diluted.value,
    )


def _net_interest(frame: _Frame) -> _Values:
    """The net interest; where its series has ended, interest income less a nonzero expense."""
    net = _reported(frame, _NET_INTEREST)
    expense = frame.value(_INTEREST_EXPENSE)
    computed = np.where(
        _zero_filled(expense) != 0, _zero_filled(frame.value(_INTEREST_INCOME)) - expense, np.nan
    )
    return np.where(net.gap, _first_known(computed, net.value), net.value)


def _gross_interest(frame: _Frame) -> _Values:
    expense = _zero_filled(frame.value(_INTEREST_EXPENSE))
    net = _zero_filled(frame.value(_NET_INTEREST))
    income = _zero_filled(frame.value(_INTEREST_INCOME))
    return np.where(expense != 0, expense, np.where(net != 0, income - net, 0.0))


def _non_operating(frame: _Frame) -> _Values:
    reported = _first_reported(
        _reported(frame, _INCOME_BEFORE_TAXES_MI), _reported(frame, _INCOME_BEFORE_TAXES_EX)
    )
    return _first_known(
        np.where(reported.gap, np.nan, reported.value) - frame.value(_OPERATING_INCOME),
        frame.value(_NONOPERATING),
        _zero_filled(frame.value(_NET_INTEREST)) + _zero_filled(frame.value(_EXTINGUISHMENT)),
    )


def _cash_full(frame: _Frame) -> _Values:
    """The parts are not added to the cash that includes the short-term investments."""
    usable = [
        ~reported.gap & ~np.isnan(reported.value)
        for reported in (_reported(frame, tag) for tag in _CASH_FACTS)
    ]
    position = _CASH_FACTS.index(_CASH_SHORT_TERM)
    included = usable[position]
    for earlier in usable[:position]:
        included = included & ~earlier
    total = _zero_filled(_first_of(frame, _CASH_FACTS))
    for part in _CASH_PART_FACTS:
        total = total + np.where(included, 0.0, _zero_filled(frame.value(part)))
    return total


class _Concept(NamedTuple):
    build: Callable[[_Frame], _Values]
    tags: tuple[str, ...]


# computed for each company on the days of its reports, written as the field _CONCEPT_FIELDS[name]
_CONCEPTS: dict[str, _Concept] = {
    "revenue": _Concept(_revenue, (*_REVENUE_FACTS, _NET_INTEREST, _NONINTEREST_INCOME)),
    "interest_expense": _Concept(
        _interest_expense,
        (
            *_INTEREST_EXPENSE_FACTS,
            _NET_INTEREST,
            _INTEREST_INCOME,
        ),
    ),
    "cash": _Concept(lambda frame: _first_of(frame, _CASH_FACTS), _CASH_FACTS),
    "cash_full": _Concept(_cash_full, (*_CASH_FACTS, *_CASH_PART_FACTS)),
    "equity": _Concept(lambda frame: _equity(frame).value, (_EQUITY_FULL, _EQUITY)),
    "liabilities": _Concept(
        _liabilities, (_LIABILITIES, _LIABILITIES_AND_EQUITY, _EQUITY_FULL, _EQUITY)
    ),
    "net_income": _Concept(_net_income, (*_NET_INCOME_FACTS, _MINORITY_INCOME)),
    "income_before_taxes": _Concept(
        lambda frame: _income_before_taxes(
            frame, _INCOME_BEFORE_TAXES_MI, _INCOME_BEFORE_TAXES_EX
        ),
        _INCOME_TAGS,
    ),
    "income_before_income_taxes": _Concept(
        lambda frame: _income_before_taxes(
            frame, _INCOME_BEFORE_TAXES_EX, _INCOME_BEFORE_TAXES_MI
        ),
        _INCOME_TAGS,
    ),
    "eps": _Concept(_eps, (_EPS_DILUTED, _EPS, _EPS_CONTINUING)),
    "net_interest": _Concept(_net_interest, (_NET_INTEREST, _INTEREST_EXPENSE, _INTEREST_INCOME)),
    "gross_interest": _Concept(
        _gross_interest, (_INTEREST_EXPENSE, _NET_INTEREST, _INTEREST_INCOME)
    ),
    "non_operating": _Concept(
        _non_operating,
        (
            _INCOME_BEFORE_TAXES_MI,
            _INCOME_BEFORE_TAXES_EX,
            _OPERATING_INCOME,
            _NONOPERATING,
            _NET_INTEREST,
            _EXTINGUISHMENT,
        ),
    ),
}
_CONCEPT_FIELDS = {name: f"concept:{name}" for name in _CONCEPTS}
# the tags the indicators listed before the concepts: get_computed_facts still returns their fields
_FORMER_FACTS: dict[str, tuple[str, ...]] = {
    "revenue": ("us-gaap:Revenues",),
    "interest_expense": (_INTEREST_EXPENSE,),
    "cash": (_CASH_FACT,),
    "cash_full": (_CASH_FACT, *_CASH_PART_FACTS[:3]),
    "equity": (_EQUITY_FULL, _EQUITY),
    "liabilities": (_EQUITY_FULL, _EQUITY, _LIABILITIES, _LIABILITIES_AND_EQUITY),
    "net_income": ("us-gaap:NetIncomeLoss",),
    "income_before_taxes": (_INCOME_BEFORE_TAXES_MI, "us-gaap:NetIncomeLoss", _INCOME_TAX),
    "income_before_income_taxes": (_INCOME_BEFORE_TAXES_EX,),
    "eps": (_EPS_DILUTED, _EPS),
    "net_interest": (_NET_INTEREST,),
    "gross_interest": (_INTEREST_INCOME, _INTEREST_EXPENSE, _NET_INTEREST),
    "non_operating": (_NONOPERATING, _EXTINGUISHMENT, _INTEREST_INCOME),
}


def _concept(fundamental_facts: xr.DataArray, name: str) -> xr.DataArray:
    field = _CONCEPT_FIELDS[name]
    if field in fundamental_facts.coords["field"].values:
        return fundamental_facts.sel(field=field)
    frame = _CubeFrame(fundamental_facts)
    return frame.wrap(_CONCEPTS[name].build(frame))


def build_equity(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "equity")


def _nonzero_values_or(value: _Values, other: _Values) -> _Values:
    return np.where(value != 0, value, other)


def _not_negative(values: _Values) -> _Values:
    return np.clip(values, 0, None)


def _fact_or_nan(fundamental_facts: xr.DataArray, fact_name: str) -> xr.DataArray:
    if fact_name in fundamental_facts.coords["field"].values:
        return fundamental_facts.sel(field=fact_name)
    first = fundamental_facts.isel(field=0)
    return xr.full_like(first, np.nan, dtype=np.float64).assign_coords(field=fact_name)


def build_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    """Borrowings and finance leases, without the operating leases."""
    template = fundamental_facts.sel(field="us-gaap:ShortTermBorrowings").drop_vars("field")

    def reported(metric: str) -> _Values:
        return np.asarray(_fact_or_nan(fundamental_facts, metric).values)

    def filled(metric: str) -> _Values:
        values = reported(metric)
        return np.where(np.isnan(values), 0.0, values)

    with np.errstate(all="ignore"):
        short_borrowings = filled("us-gaap:ShortTermBorrowings")
        lines = filled("us-gaap:LinesOfCreditCurrent")
        other_short = _nonzero_values_or(
            filled("us-gaap:ShortTermBankLoansAndNotesPayable"),
            filled("us-gaap:OtherShortTermBorrowings"),
        )
        # the lines of credit not above the short-term borrowings are a part of them
        lines_apart = np.where((short_borrowings >= lines) & (lines > 0), 0.0, lines)
        short = _nonzero_values_or(short_borrowings, other_short) + lines_apart
        paper = filled("us-gaap:CommercialPaper")
        paper = np.where((short >= paper) & (paper > 0), 0.0, paper)
        mixed_current = filled("us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent")
        mixed_noncurrent = filled("us-gaap:LongTermDebtAndCapitalLeaseObligations")
        long_term_current = filled("us-gaap:LongTermDebtCurrent")
        long_term_noncurrent = filled("us-gaap:LongTermDebtNoncurrent")
        # the current long-term debt equal to the short-term borrowings is the same line
        same_line = (
            (short_borrowings > 0) & (long_term_current == short_borrowings) & (mixed_current == 0)
        )
        lease_current = _nonzero_values_or(
            filled("us-gaap:FinanceLeaseLiabilityCurrent"),
            filled("us-gaap:CapitalLeaseObligationsCurrent"),
        )
        lease_noncurrent = _nonzero_values_or(
            filled("us-gaap:FinanceLeaseLiabilityNoncurrent"),
            filled("us-gaap:CapitalLeaseObligationsNoncurrent"),
        )
        current = _nonzero_values_or(
            mixed_current, np.where(same_line, 0.0, long_term_current) + lease_current
        )
        noncurrent = _nonzero_values_or(mixed_noncurrent, long_term_noncurrent + lease_noncurrent)

        no_current = (mixed_current == 0) & (long_term_current == 0) & (short == 0) & (paper == 0)
        debt_current = filled("us-gaap:DebtCurrent")
        current = np.where(~no_current | (debt_current == 0), current, debt_current)
        no_noncurrent = (mixed_noncurrent == 0) & (long_term_noncurrent == 0)
        long_term = filled("us-gaap:LongTermDebt")
        # LongTermDebt includes its current part, which is in the current debt: the rest is noncurrent
        current_part = _nonzero_values_or(long_term_current, mixed_current)
        long_term_noncurrent_part = _not_negative(long_term - current_part)
        combined = reported("us-gaap:DebtLongtermAndShorttermCombinedAmount")
        # the combined debt equal to LongTermDebt with the current part: LongTermDebt is noncurrent
        apart = (long_term != 0) & (abs(combined - long_term - current_part) <= 0.005 * long_term)
        long_term_noncurrent_part = np.where(apart, long_term, long_term_noncurrent_part)
        noncurrent = np.where(
            ~no_noncurrent | (long_term == 0),
            noncurrent,
            long_term_noncurrent_part + lease_noncurrent,
        )
        whole_current = (
            (debt_current != 0)
            & (debt_current >= mixed_current)
            & (debt_current >= long_term_current)
            & (debt_current >= short)
            & (debt_current >= paper)
        )
        current = np.where(whole_current, debt_current, current)
        no_long_term = (current == 0) & (noncurrent == 0)
        noncurrent = np.where(no_long_term, filled(_LONG_TERM_DEBT_AND_LEASES), noncurrent)
        short = np.where(whole_current, 0.0, short)
        paper = np.where(whole_current, 0.0, paper)

        debt = current + noncurrent + short + paper
        lines_only = (lines != 0) & (debt == lines)
        no_combined = np.isnan(combined)
        debt = np.where((debt != 0) | no_combined, debt, combined)
        # the lines alone give way to the combined debt where it is filed (not its sibling zero)
        lines_combined = lines_only & ~no_combined & (combined != 0)
        debt = np.where(lines_combined, combined, debt)
        debt = _nonzero_values_or(debt, filled(_DEBT_AND_LEASES))
        paired = [_not_negative(filled(metric)) for metric in _DEBT_NOTES_PAIRS]
        notes_payable = filled("us-gaap:NotesPayable")
        unsecured = filled(_UNSECURED_DEBT)
        # the unsecured debt not above the notes payable is a part of them
        notes = np.where(unsecured > notes_payable, unsecured, 0.0)
        for metric in _DEBT_NOTES_FACTS:
            if metric not in (*_DEBT_NOTES_PAIRS, _UNSECURED_DEBT, _FHLB_ADVANCES):
                notes = notes + _not_negative(filled(metric))
        for first, second in zip(paired[::2], paired[1::2]):
            notes = notes + _nonzero_values_or(first, second)
        debt = np.where(~lines_only | lines_combined, _nonzero_values_or(debt, notes), notes + lines)
        # the notes payable above the debt of the other tags are the balance line, the rest its detail
        debt = np.where(notes_payable <= 1.01 * debt, debt, notes_payable)
        advances = _not_negative(filled(_FHLB_ADVANCES))
        # the debt equal to the advances with the notes and the other borrowings holds the advances
        parts = advances + sum(
            _not_negative(filled(metric))
            for metric in ("us-gaap:SeniorNotes", "us-gaap:SubordinatedDebt", "us-gaap:OtherBorrowings")
        )
        held_advances = np.where(abs(debt - parts) > 0.01 * debt, advances, 0.0)
    return template.copy(data=debt) + template.copy(data=held_advances)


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
    return _concept(fundamental_facts, "revenue")


def build_income_before_income_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "income_before_income_taxes")


def build_operating_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:OperatingIncomeLoss")


def build_income_interest(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InvestmentIncomeInterest")


def build_interest_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "interest_expense")


def build_interest_expense_debt(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field=_INTEREST_EXPENSE_DEBT)


def build_interest_expense_capital_lease(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:InterestExpenseLesseeAssetsUnderCapitalLease")


def build_interest_income_expense_net(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "net_interest")


def build_other_nonoperating_income_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:OtherNonoperatingIncomeExpense")


def build_nonoperating_income_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:NonoperatingIncomeExpense")


def build_cash_and_cash_equivalents(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "cash")


def build_short_term_investments(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return fundamental_facts.sel(field="us-gaap:ShortTermInvestments")


def build_cash_and_cash_equivalents_full(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "cash_full").fillna(0)


def build_net_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "net_income")


def build_eps(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "eps")


def build_liabilities(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "liabilities")


def build_income_before_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "income_before_taxes")


def build_interest_net(fundamental_facts: xr.DataArray) -> xr.DataArray:
    operating_income = build_operating_income(fundamental_facts)
    income_before_taxes = build_income_before_taxes(fundamental_facts)

    return operating_income - income_before_taxes


def _largest(*candidates: xr.DataArray) -> xr.DataArray:
    result = candidates[0]
    for candidate in candidates[1:]:
        result = candidate.where(np.isnan(result) | (candidate > result), result)
    return result


def build_depreciation_and_amortization(fundamental_facts: xr.DataArray) -> xr.DataArray:
    """DepreciationAmortizationAndAccretionNet, except where it is negative and another total
    positive; else the largest of the totals; else the largest of the depreciation sums with the
    amortization of the intangible assets; else the last depreciation with that amortization."""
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
    wrong_sign = (depreciation_amortization_and_accretion_net < 0) & (
        (depreciation_and_amortization > 0) | (depreciation_depletion_and_amortization > 0)
    )

    return _first_valid(
        depreciation_amortization_and_accretion_net.where(~wrong_sign),
        _largest(
            depreciation_and_amortization,
            depreciation_depletion_and_amortization,
            _fact_or_nan(fundamental_facts, _OTHER_DEPRECIATION),
        ),
        _largest(
            depreciation + amortization_of_intangible_assets.fillna(0),
            _fact_or_nan(fundamental_facts, _DEPRECIATION_NONPRODUCTION)
            + amortization_of_intangible_assets.fillna(0),
        ),
        restored_value,
    )


def _gross_interest_expense(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _concept(fundamental_facts, "gross_interest").fillna(0)


def build_ebitda_use_income_before_taxes(fundamental_facts: xr.DataArray) -> xr.DataArray:
    income_before_taxes = build_income_before_taxes(fundamental_facts)
    depreciation_and_amortization = (
        build_depreciation_and_amortization(fundamental_facts).ffill("time").fillna(0)
    )

    return (
        income_before_taxes
        + depreciation_and_amortization
        + _gross_interest_expense(fundamental_facts)
    )


def build_ebitda_use_operating_income(fundamental_facts: xr.DataArray) -> xr.DataArray:
    return _filled_sum(
        build_operating_income(fundamental_facts),
        build_depreciation_and_amortization(fundamental_facts).ffill("time"),
        _concept(fundamental_facts, "non_operating"),
    ) + _gross_interest_expense(fundamental_facts)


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
    capitalization = shares * close_price / shares_split_cumprod
    if FOREIGN_ANNUAL_REPORT_FIELD not in fundamental_facts.coords["field"].values:
        return capitalization
    foreign = fundamental_facts.sel(field=FOREIGN_ANNUAL_REPORT_FIELD, drop=True) == 1
    if not foreign.values.any():
        return capitalization
    return capitalization.where(~foreign)


def build_ev_divide_by_ebitda(fundamental_facts: xr.DataArray) -> xr.DataArray:
    ebitda_simple = build_ebitda_simple(fundamental_facts).ffill("time")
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
        facts = _indicator_tags(indicator_data)
        if all(fact in GLOBAL_ANNUAL_US_GAAPS for fact in facts):
            annual_indicator_names.append(indicator_name)

    return annual_indicator_names


_AMORTIZATION = FACT_GROUPS["depreciation_and_amortization"]
_DEBT = FACT_GROUPS["debt"]
_SHARES = FACT_GROUPS["shares"]

GLOBAL_INDICATORS: dict[str, IndicatorSpec] = {
    "total_revenue": {"facts": [], "concepts": ["revenue"], "build": build_revenues},
    "liabilities": {"facts": [], "concepts": ["liabilities"], "build": build_liabilities},
    "assets": {"facts": ["us-gaap:Assets"], "build": build_assets},
    "equity": {"facts": [], "concepts": ["equity"], "build": build_equity},
    "net_income": {"facts": [], "concepts": ["net_income"], "build": build_net_income},
    "short_term_investments": {
        "facts": ["us-gaap:ShortTermInvestments"],
        "build": build_short_term_investments,
    },
    "cash_and_cash_equivalents": {
        "facts": [],
        "concepts": ["cash"],
        "build": build_cash_and_cash_equivalents,
    },
    "cash_and_cash_equivalents_full": {
        "facts": [],
        "concepts": ["cash_full"],
        "build": build_cash_and_cash_equivalents_full,
    },
    "operating_income": {"facts": [_OPERATING_INCOME], "build": build_operating_income},
    "income_before_taxes": {
        "facts": [],
        "concepts": ["income_before_taxes"],
        "build": build_income_before_taxes,
    },
    "income_before_income_taxes": {
        "facts": [],
        "concepts": ["income_before_income_taxes"],
        "build": build_income_before_income_taxes,
    },
    "depreciation_and_amortization": {
        "facts": _AMORTIZATION,
        "build": build_depreciation_and_amortization,
    },
    "interest_net": {
        "facts": [_OPERATING_INCOME],
        "concepts": ["income_before_taxes"],
        "build": build_interest_net,
    },
    "income_interest": {"facts": [_INTEREST_INCOME], "build": build_income_interest},
    "interest_expense": {
        "facts": [],
        "concepts": ["interest_expense"],
        "build": build_interest_expense,
    },
    "interest_expense_debt": {
        "facts": [_INTEREST_EXPENSE_DEBT],
        "build": build_interest_expense_debt,
    },
    "interest_expense_capital_lease": {
        "facts": ["us-gaap:InterestExpenseLesseeAssetsUnderCapitalLease"],
        "build": build_interest_expense_capital_lease,
    },
    "interest_income_expense_net": {
        "facts": [],
        "concepts": ["net_interest"],
        "build": build_interest_income_expense_net,
    },
    "losses_on_extinguishment_of_debt": {
        "facts": [_EXTINGUISHMENT],
        "build": build_losses_on_extinguishment_of_debt,
    },
    "nonoperating_income_expense": {
        "facts": [_NONOPERATING],
        "build": build_nonoperating_income_expense,
    },
    "other_nonoperating_income_expense": {
        "facts": ["us-gaap:OtherNonoperatingIncomeExpense"],
        "build": build_other_nonoperating_income_expense,
    },
    "debt": {"facts": _DEBT, "build": build_debt},
    "net_debt": {"facts": _DEBT, "concepts": ["cash_full"], "build": build_net_debt},
    "eps": {"facts": [], "concepts": ["eps"], "build": build_eps},
    "shares": {"facts": _SHARES, "build": build_shares},
    "market_capitalization": {"facts": _SHARES, "build": build_market_capitalization},
    "ebitda_use_income_before_taxes": {
        "facts": [_OPERATING_INCOME, *_AMORTIZATION],
        "concepts": ["income_before_taxes", "gross_interest"],
        "build": build_ebitda_use_income_before_taxes,
    },
    "ebitda_use_operating_income": {
        "facts": [_OPERATING_INCOME, *_AMORTIZATION],
        "concepts": ["non_operating", "gross_interest"],
        "build": build_ebitda_use_operating_income,
    },
    "ebitda_simple": {
        "facts": [*_AMORTIZATION, _OPERATING_INCOME],
        "build": build_ebitda_simple,
    },
    "ev": {"facts": _SHARES + _DEBT, "concepts": ["cash_full"], "build": build_ev},
    "ev_divide_by_ebitda": {
        "facts": FACT_GROUPS["ebitda"] + _SHARES + _DEBT,
        "concepts": ["cash_full"],
        "build": build_ev_divide_by_ebitda,
    },
    "liabilities_divide_by_ebitda": {
        "facts": [*FACT_GROUPS["ebitda"], *_FORMER_FACTS["cash_full"]],
        "concepts": ["liabilities"],
        "build": build_liabilities_divide_by_ebitda,
    },
    "net_debt_divide_by_ebitda": {
        "facts": FACT_GROUPS["ebitda"] + _DEBT,
        "concepts": ["cash_full"],
        "build": build_net_debt_divide_by_ebitda,
    },
    "p_divide_by_e": {"facts": _SHARES, "concepts": ["net_income"], "build": build_p_divide_by_e},
    "p_divide_by_bv": {"facts": _SHARES, "concepts": ["equity"], "build": build_p_divide_by_bv},
    "p_divide_by_s": {"facts": _SHARES, "concepts": ["revenue"], "build": build_p_divide_by_s},
    "ev_divide_by_s": {
        "facts": _DEBT + _SHARES,
        "concepts": ["cash_full", "revenue"],
        "build": build_ev_divide_by_s,
    },
    "roe": {"facts": [], "concepts": ["net_income", "equity"], "build": build_roe},
}
