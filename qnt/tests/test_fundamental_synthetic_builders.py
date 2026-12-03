from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from qnt.data import secgov_fundamental as sf

NAN = float("nan")
P = "us-gaap:"
ALL_FIELDS = sorted(
    {fact for spec in sf.GLOBAL_INDICATORS.values() for fact in spec["facts"]}
    | {"close", "split_cumprod", "dei:EntityCommonStockSharesOutstanding", sf.SHARES_PERIOD_FIELD}
)
IBT_FACT = "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments"
EQUITY_FULL = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def facts(**columns: list[float]) -> xr.DataArray:
    n = len(next(iter(columns.values())))
    data = np.full((n, len(ALL_FIELDS)), np.nan)
    for key, column in columns.items():
        name = key if ":" in key or key in ("close", "split_cumprod") else P + key
        data[:, ALL_FIELDS.index(name)] = column
    return xr.DataArray(
        data,
        dims=("time", "field"),
        coords={"time": pd.date_range("2020-01-01", periods=n), "field": ALL_FIELDS},
    )


def check(result: xr.DataArray, expected: list[float]) -> None:
    np.testing.assert_allclose(result.values, np.array(expected), rtol=1e-12, equal_nan=True)


def day(text: str) -> float:
    return float(np.datetime64(text, "D").astype(np.int64))


def test_equity_prefers_full_then_simple() -> None:
    f = facts(**{EQUITY_FULL: [11, NAN, NAN], "StockholdersEquity": [7, 5, NAN]})
    check(sf.build_equity(f), [11, 5, NAN])


def test_debt_primary_sum_and_secondary_fallback() -> None:
    nan = NAN
    f = facts(
        LongTermDebtAndCapitalLeaseObligationsCurrent=[2, 0, nan, 2, nan, -6, 2, 0, 2, 2],
        LongTermDebtAndCapitalLeaseObligations=[4, 0, nan, -2, 4, 2, 4, 0, 4, 4],
        ShortTermBorrowings=[8, 8, 8, 8, 8, 8, nan, nan, 8, nan],
        CommercialPaper=[16, 16, 16, 16, 16, 16, nan, nan, nan, 16],
        FinanceLeaseLiabilityCurrent=[32, 32, 32, 32, 32, 32, 32, nan, 32, 32],
        FinanceLeaseLiabilityNoncurrent=[64] * 10,
        LongTermDebtCurrent=[128] * 10,
        LongTermDebtNoncurrent=[256] * 10,
        CapitalLeaseObligationsCurrent=[512] * 10,
        CapitalLeaseObligationsNoncurrent=[1024] * 10,
        OperatingLeaseLiabilityCurrent=[2048] * 10,
        OperatingLeaseLiabilityNoncurrent=[4096] * 10,
    )
    check(sf.build_debt(f), [30, 8184, 8184, 8184, 28, 20, 6, 8128, 14, 22])


def test_debt_without_any_fact_is_zero() -> None:
    f = facts(LongTermDebtAndCapitalLeaseObligationsCurrent=[NAN, 0])
    check(sf.build_debt(f), [0, 0])


def test_cash_full_sums_parts_and_treats_nan_as_zero() -> None:
    nan = NAN
    f = facts(
        CashAndCashEquivalentsAtCarryingValue=[2, nan, 2, 2, 2, nan],
        ShortTermInvestments=[4, 4, nan, 4, 4, nan],
        AvailableForSaleSecuritiesCurrent=[8, 8, 8, nan, 8, nan],
        MarketableSecuritiesCurrent=[16, 16, 16, 16, nan, nan],
    )
    check(sf.build_cash_and_cash_equivalents_full(f), [30, 28, 26, 22, 14, 0])


def test_net_debt_is_debt_minus_cash() -> None:
    nan = NAN
    f = facts(
        LongTermDebtAndCapitalLeaseObligationsCurrent=[64, nan, 64],
        LongTermDebtAndCapitalLeaseObligations=[32, nan, 32],
        CashAndCashEquivalentsAtCarryingValue=[2, 2, nan],
        ShortTermInvestments=[4, nan, nan],
        AvailableForSaleSecuritiesCurrent=[8, nan, nan],
        MarketableSecuritiesCurrent=[16, nan, nan],
    )
    check(sf.build_net_debt(f), [66, -2, 96])


def test_eps_prefers_diluted() -> None:
    f = facts(EarningsPerShareDiluted=[3, NAN, NAN], EarningsPerShare=[5, 7, NAN])
    check(sf.build_eps(f), [3, 7, NAN])


def test_liabilities_fallback_total_minus_equity() -> None:
    nan = NAN
    f = facts(
        Liabilities=[8, nan, nan, nan, nan],
        LiabilitiesAndStockholdersEquity=[100, 100, 100, nan, 100],
        **{EQUITY_FULL: [40, 40, nan, nan, nan]},
        StockholdersEquity=[9, 9, 24, nan, nan],
    )
    check(sf.build_liabilities(f), [8, 60, 76, nan, nan])


def test_income_before_taxes_fallback_net_income_plus_tax() -> None:
    nan = NAN
    f = facts(
        **{IBT_FACT: [50, nan, nan, nan]},
        NetIncomeLoss=[11, 11, nan, 11],
        IncomeTaxExpenseBenefit=[3, 3, 3, nan],
    )
    check(sf.build_income_before_taxes(f), [50, 14, nan, nan])


def test_interest_net_is_operating_income_minus_income_before_taxes() -> None:
    nan = NAN
    f = facts(
        OperatingIncomeLoss=[70, 70, nan],
        **{IBT_FACT: [30, nan, 30]},
        NetIncomeLoss=[1, 20, 1],
        IncomeTaxExpenseBenefit=[1, 6, 1],
    )
    check(sf.build_interest_net(f), [40, 44, nan])


def test_depreciation_priority_chain_and_restore() -> None:
    nan = NAN
    f = facts(
        DepreciationAmortizationAndAccretionNet=[2, nan, nan, nan, nan, nan],
        DepreciationAndAmortization=[4, 4, nan, nan, nan, nan],
        DepreciationDepletionAndAmortization=[8, 8, 8, nan, nan, nan],
        Depreciation=[16, 16, 16, 16, nan, nan],
        AmortizationOfIntangibleAssets=[1, 1, 1, 1, 32, 64],
    )
    check(sf.build_depreciation_and_amortization(f), [2, 4, 8, 16, 48, 80])


@pytest.mark.parametrize(
    ("depreciation", "amortization", "expected"),
    [
        ([0, NAN], [2, 3], [0, NAN]),
        ([-4, NAN], [1, 3], [-4, NAN]),
        ([NAN, NAN], [5, 5], [NAN, NAN]),
        ([0.5, NAN], [1, 3], [0.5, 3.5]),
        ([NAN, 16, NAN], [2, 4, 8], [NAN, 16, 24]),
        ([16, NAN], [NAN, NAN], [16, NAN]),
    ],
)
def test_depreciation_restore_thresholds(
    depreciation: list[float], amortization: list[float], expected: list[float]
) -> None:
    f = facts(Depreciation=depreciation, AmortizationOfIntangibleAssets=amortization)
    check(sf.build_depreciation_and_amortization(f), expected)


def test_ebitda_use_income_before_taxes() -> None:
    nan = NAN
    f = facts(
        **{IBT_FACT: [100, 100, 100, 100, 100, 100, nan, 100]},
        NetIncomeLoss=[1, 1, 1, 1, 1, 1, 20, 1],
        IncomeTaxExpenseBenefit=[1, 1, 1, 1, 1, 1, 6, 1],
        DepreciationAmortizationAndAccretionNet=[8, 8, 8, 8, 8, nan, 8, 8],
        InterestIncomeExpenseNet=[4, 0, nan, nan, -4, 4, 4, 0],
        InterestExpense=[2, 2, 2, nan, 2, 2, 2, nan],
        InvestmentIncomeInterest=[32, 32, 32, 32, 32, 32, 32, 16],
    )
    check(sf.build_ebitda_use_income_before_taxes(f), [104, 106, 106, 108, 112, 104, 30, 108])


def test_ebitda_use_operating_income() -> None:
    nan = NAN
    f = facts(
        OperatingIncomeLoss=[2, 2, 2, 2, nan, 2, 2, 2, 2, nan],
        DepreciationAmortizationAndAccretionNet=[4, 4, 4, 4, 4, nan, 4, 4, 4, nan],
        NonoperatingIncomeExpense=[8, 8, 8, 8, 8, 8, nan, 8, 8, nan],
        GainsLossesOnExtinguishmentOfDebt=[16, 16, 16, 16, 16, 16, 16, nan, 16, nan],
        InterestExpense=[32, 0, nan, nan, 32, 32, 32, 32, -32, nan],
        InvestmentIncomeInterest=[64, 64, 64, nan, 64, 64, 64, 64, 64, nan],
    )
    check(sf.build_ebitda_use_operating_income(f), [62, 94, 94, 30, 60, 62, 54, 46, -2, 4])


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (sf.build_ebitda_use_income_before_taxes, [100, 108, 108, 108, 116, 116]),
        (sf.build_ebitda_use_operating_income, [100, 108, 108, 108, 116, 116]),
    ],
)
def test_ebitda_holds_depreciation_between_reports(
    builder: Callable[[xr.DataArray], xr.DataArray], expected: list[float]
) -> None:
    nan = NAN
    f = facts(
        **{IBT_FACT: [100] * 6},
        OperatingIncomeLoss=[100] * 6,
        DepreciationAndAmortization=[nan, 8, nan, nan, 16, nan],
    )
    check(builder(f), expected)


def test_ebitda_simple_is_operating_income_plus_depreciation() -> None:
    nan = NAN
    f = facts(
        OperatingIncomeLoss=[10, nan, 10],
        DepreciationAmortizationAndAccretionNet=[4, 4, nan],
    )
    check(sf.build_ebitda_simple(f), [14, nan, nan])


def ratio_facts() -> xr.DataArray:
    nan = NAN
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10],
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 3,
    }
    return facts(
        close=[3.5, 3.5, 2.0],
        split_cumprod=[1, 1, 1],
        **shares,
        LongTermDebtAndCapitalLeaseObligationsCurrent=[4, 4, 1],
        LongTermDebtAndCapitalLeaseObligations=[6, 6, 1],
        CashAndCashEquivalentsAtCarryingValue=[5, 5, nan],
        OperatingIncomeLoss=[10, 0, -9],
        DepreciationAndAmortization=[3, 0, 2],
        NetIncomeLoss=[4, 0, -6],
        StockholdersEquity=[8, 0, 3],
        Revenues=[16, 0, 5],
        Liabilities=[110, 50, 21],
    )


@pytest.mark.parametrize(
    ("builder", "expected"),
    [
        (sf.build_market_capitalization, [35, 35, 20]),
        (sf.build_ev, [40, 40, 22]),
        (sf.build_ebitda_simple, [13, 0, -7]),
        (sf.build_ev_divide_by_ebitda, [40 / 13, NAN, -22 / 7]),
        (sf.build_liabilities_divide_by_ebitda, [110 / 13, NAN, -3]),
        (sf.build_net_debt_divide_by_ebitda, [5 / 13, NAN, -2 / 7]),
        (sf.build_p_divide_by_e, [35 / 4, NAN, -20 / 6]),
        (sf.build_p_divide_by_bv, [35 / 8, NAN, 20 / 3]),
        (sf.build_p_divide_by_s, [35 / 16, NAN, 4]),
        (sf.build_ev_divide_by_s, [2.5, NAN, 22 / 5]),
        (sf.build_roe, [0.5, NAN, -2]),
    ],
)
def test_ratio_builders(
    builder: Callable[[xr.DataArray], xr.DataArray], expected: list[float]
) -> None:
    check(builder(ratio_facts()), expected)


def test_market_capitalization_is_continuous_around_a_split() -> None:
    # 2:1 split on 2020-01-04: the price before it is 100, 102, 104, after it 52, 53, 54;
    # close is adjusted for it (x split_cumprod). The shares of 2020-01-01 (10) are reported before
    # the split and used until the report of the shares of 2020-01-05 (20, after the split).
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10, 10, 10, 20],
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 5 + [day("2020-01-05")],
    }
    f = facts(
        close=[50, 51, 52, 52, 53, 54],
        split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1],
        **shares,
    )
    check(sf.build_market_capitalization(f), [1000, 1020, 1040, 1040, 1060, 1080])


def test_market_capitalization_takes_the_first_day_split_cumprod_for_shares_reported_earlier() -> (
    None
):
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10, 10, 10, 20],
        sf.SHARES_PERIOD_FIELD: [day("2019-12-20")] * 5 + [day("2020-01-05")],
    }
    f = facts(
        close=[50, 51, 52, 52, 53, 54],
        split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1],
        **shares,
    )
    check(sf.build_market_capitalization(f), [1000, 1020, 1040, 1040, 1060, 1080])

    unknown_day: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10],
        sf.SHARES_PERIOD_FIELD: [NAN, NAN, NAN],
    }
    f = facts(close=[50, 51, 52], split_cumprod=[0.5, 0.5, 0.5], **unknown_day)
    check(sf.build_market_capitalization(f), [NAN, NAN, NAN])


def test_market_capitalization_takes_the_split_cumprod_of_each_asset_on_its_shares_day() -> None:
    first: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10, 10, 10, 20],
        sf.SHARES_PERIOD_FIELD: [day("2020-01-02")] * 5 + [day("2020-01-05")],
    }
    second: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10, 30, 30, 30],
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 3 + [day("2020-01-04")] * 3,
    }
    f = xr.concat(
        [
            facts(close=[50, 51, 52, 52, 53, 54], split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1], **first),
            facts(close=[10, 10, 11, 12, 13, 14], split_cumprod=[1 / 3, 1, 1, 1, 1, 1], **second),
        ],
        pd.Index(["A", "B"], name="asset"),
    )
    cap = sf.build_market_capitalization(f)
    check(cap, [[1000, 1020, 1040, 1040, 1060, 1080], [300, 300, 330, 360, 390, 420]])
    check(sf.build_ev(f), [[1000, 1020, 1040, 1040, 1060, 1080], [300, 300, 330, 360, 390, 420]])
    assert set(cap.coords) == {"asset", "time"}
    assert set(sf.build_ev(f).coords) == {"asset", "time"}


def two_assets(first: xr.DataArray, second: xr.DataArray) -> xr.DataArray:
    return xr.concat([first, second], pd.Index(["A", "B"], name="asset"))


def test_market_capitalization_of_an_asset_trading_later_starts_on_its_first_day() -> None:
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10] * 6,
        sf.SHARES_PERIOD_FIELD: [day("2019-12-20")] * 6,
    }
    nan = NAN
    f = two_assets(
        facts(close=[50, 51, 52, 52, 53, 54], split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1], **shares),
        facts(
            close=[nan, nan, nan, 20, 21, 22], split_cumprod=[nan, nan, nan, 0.5, 0.5, 1], **shares
        ),
    )
    check(
        sf.build_market_capitalization(f),
        [[1000, 1020, 1040, 1040, 1060, 1080], [nan, nan, nan, 400, 420, 440]],
    )


def test_market_capitalization_takes_the_last_known_split_cumprod_before_a_missing_day() -> None:
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10] * 6,
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 2 + [day("2020-01-03")] * 4,
    }
    nan = NAN
    f = two_assets(
        facts(close=[50, 51, 52, 52, 53, 54], split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1], **shares),
        facts(close=[50, 51, nan, 52, 53, 54], split_cumprod=[0.5, 0.5, nan, 1, 1, 1], **shares),
    )
    check(
        sf.build_market_capitalization(f),
        [[1000, 1020, 1040, 1040, 1060, 1080], [1000, 1020, nan, 1040, 1060, 1080]],
    )


def test_market_capitalization_is_nan_before_the_first_known_split_cumprod() -> None:
    for shares_day in ("2019-12-20", "2020-01-01"):
        shares: dict[str, list[float]] = {
            "dei:EntityCommonStockSharesOutstanding": [10] * 4,
            sf.SHARES_PERIOD_FIELD: [day(shares_day)] * 4,
        }
        f = facts(close=[50, 51, 52, 52], split_cumprod=[NAN, 0.5, 0.5, 1], **shares)
        check(sf.build_market_capitalization(f), [NAN, 1020, 1040, 1040])

    shares = {
        "dei:EntityCommonStockSharesOutstanding": [10] * 3,
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 3,
    }
    f = facts(close=[50, 51, 52], split_cumprod=[NAN, NAN, NAN], **shares)
    check(sf.build_market_capitalization(f), [NAN, NAN, NAN])


def lookahead_facts() -> xr.DataArray:
    nan = NAN
    early, later = day("2019-12-20"), day("2020-01-05")
    first: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10] * 6 + [20] * 2,
        sf.SHARES_PERIOD_FIELD: [early] * 3 + [later] * 3 + [day("2020-01-07")] * 2,
    }
    second: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10] * 8,
        sf.SHARES_PERIOD_FIELD: [early] * 4 + [day("2020-01-06")] * 4,
    }
    third: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [nan] * 2 + [10] * 4 + [20] * 2,
        sf.SHARES_PERIOD_FIELD: [nan] * 2 + [day("2020-01-02")] * 4 + [day("2020-01-06")] * 2,
    }
    return xr.concat(
        [
            facts(
                close=[50, 51, 52, 53, 53, 54, 55, 56],
                split_cumprod=[nan, 0.5, 0.5, 0.5, 1, 1, 1, 1],
                **first,
            ),
            facts(
                close=[nan, nan, nan, 20, 21, nan, 22, 23],
                split_cumprod=[nan, nan, nan, 0.25, 0.25, nan, 0.5, 0.5],
                **second,
            ),
            facts(
                close=[30, 31, 32, 33, 34, 35, 36, 37],
                split_cumprod=[nan, nan, nan, 0.5, 0.5, 1, 1, 1],
                **third,
            ),
        ],
        pd.Index(["A", "B", "C"], name="asset"),
    )


def test_market_capitalization_does_not_look_ahead() -> None:
    f = lookahead_facts()
    full = sf.build_market_capitalization(f)
    nan = NAN
    check(
        full,
        [
            [nan, 1020, 1040, 1060, 530, 540, 1100, 1120],
            [nan, nan, nan, 800, 840, nan, 880, 920],
            [nan, nan, nan, 660, 680, 700, 720, 740],
        ],
    )
    fields = list(f.coords["field"].values)
    for k in range(1, f.sizes["time"] + 1):
        past = full.isel(time=slice(0, k)).values.tolist()
        check(sf.build_market_capitalization(f.isel(time=slice(0, k))), past)

        data = f.values.copy()
        for field, filler, factor in (("close", 7.0, 3.0), ("split_cumprod", 0.125, 2.0)):
            later = data[:, k:, fields.index(field)]
            data[:, k:, fields.index(field)] = np.where(np.isnan(later), filler, later * factor)
        changed = sf.build_market_capitalization(f.copy(data=data))
        check(changed.isel(time=slice(0, k)), past)


def split_facts() -> xr.DataArray:
    shares: dict[str, list[float]] = {
        "dei:EntityCommonStockSharesOutstanding": [10, 10, 10, 10, 10, 20],
        sf.SHARES_PERIOD_FIELD: [day("2020-01-01")] * 5 + [day("2020-01-05")],
    }
    return facts(close=[50, 51, 52, 52, 53, 54], split_cumprod=[0.5, 0.5, 0.5, 1, 1, 1], **shares)


def test_market_capitalization_rejects_time_not_in_ascending_order() -> None:
    f = split_facts()
    check(sf.build_market_capitalization(f), [1000, 1020, 1040, 1040, 1060, 1080])
    for order in ([5, 4, 3, 2, 1, 0], [2, 0, 5, 1, 4, 3]):
        with pytest.raises(
            ValueError,
            match="^the market data must have the dates in ascending order: load the data with forward_order=True$",
        ):
            sf.build_market_capitalization(f.isel(time=order))


def test_market_capitalization_accepts_repeated_times() -> None:
    f = split_facts().isel(time=[0, 1, 1, 2, 3, 4, 5])
    check(sf.build_market_capitalization(f), [1000, 1020, 1020, 1040, 1040, 1060, 1080])


@pytest.mark.parametrize("builder", [sf.build_market_capitalization, sf.build_ev])
def test_market_capitalization_without_split_cumprod_names_the_field(
    builder: Callable[[xr.DataArray], xr.DataArray],
) -> None:
    f = split_facts().drop_sel(field="split_cumprod")
    with pytest.raises(
        ValueError,
        match="^fundamental_facts must have the field 'split_cumprod' for the market capitalization$",
    ):
        builder(f)


def test_annual_indicator_names_are_those_with_only_annual_facts() -> None:
    names = sf.get_annual_indicator_names()
    expected = [
        name
        for name, spec in sf.GLOBAL_INDICATORS.items()
        if all(fact in sf.GLOBAL_ANNUAL_US_GAAPS for fact in spec["facts"])
    ]
    assert names
    assert names == expected
    assert len(names) < len(sf.GLOBAL_INDICATORS)
