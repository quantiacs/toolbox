from collections.abc import Callable

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from qnt.data import secgov_fundamental as sf

NAN = float("nan")
P = "us-gaap:"
ALL_FIELDS = sorted(
    {fact for spec in sf.GLOBAL_INDICATORS.values() for fact in sf._indicator_tags(spec)}
    | {"close", "split_cumprod", "dei:EntityCommonStockSharesOutstanding", sf.SHARES_PERIOD_FIELD}
    | set(sf._GAP_FIELDS.values())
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


def test_debt_sums_each_side_borrowings_and_paper() -> None:
    # each side: the debt with capital leases if not zero, else the long-term debt plus the
    # finance lease (zero or none: the capital lease)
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
    )
    check(sf.build_debt(f), [30, 504, 504, 24, 188, 20, 6, 960, 14, 22])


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
        AvailableForSaleSecuritiesDebtSecuritiesCurrent=[32, 32, 32, 32, 32, nan],
    )
    check(sf.build_cash_and_cash_equivalents_full(f), [62, 60, 58, 54, 46, 0])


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
    # DepreciationAmortizationAndAccretionNet; the largest total; the depreciation with the
    # amortization; the last depreciation with the amortization
    nan = NAN
    f = facts(
        DepreciationAmortizationAndAccretionNet=[2, nan, nan, nan, nan, nan],
        DepreciationAndAmortization=[4, 4, nan, nan, nan, nan],
        DepreciationDepletionAndAmortization=[8, 8, 8, nan, nan, nan],
        Depreciation=[16, 16, 16, 16, nan, nan],
        AmortizationOfIntangibleAssets=[1, 1, 1, 1, 32, 64],
    )
    check(sf.build_depreciation_and_amortization(f), [2, 8, 8, 17, 48, 80])


def test_depreciation_skips_a_negative_accretion_net_where_another_total_is_positive() -> None:
    nan = NAN
    f = facts(
        DepreciationAmortizationAndAccretionNet=[-5, -5, -5, -5],
        DepreciationAndAmortization=[7, nan, 0, nan],
        DepreciationDepletionAndAmortization=[nan, 6, nan, nan],
        OtherDepreciationAndAmortization=[9, 9, 9, 9],
    )
    check(sf.build_depreciation_and_amortization(f), [9, 9, -5, -5])


def test_depreciation_takes_the_largest_total_then_the_largest_depreciation_sum() -> None:
    # totals: DepreciationAndAmortization, DepreciationDepletionAndAmortization,
    # OtherDepreciationAndAmortization; sums: Depreciation or DepreciationNonproduction with the
    # amortization of the intangible assets
    nan = NAN
    f = facts(
        DepreciationAndAmortization=[3, nan, nan, nan, nan],
        DepreciationDepletionAndAmortization=[5, 4, nan, nan, nan],
        OtherDepreciationAndAmortization=[4, 6, nan, nan, nan],
        Depreciation=[50, 50, 10, 10, nan],
        DepreciationNonproduction=[nan, nan, 12, 8, 8],
        AmortizationOfIntangibleAssets=[1, 1, 2, nan, 3],
    )
    check(sf.build_depreciation_and_amortization(f), [5, 6, 14, 10, 11])


@pytest.mark.parametrize(
    ("depreciation", "amortization", "expected"),
    [
        ([0, NAN], [2, 3], [2, NAN]),
        ([-4, NAN], [1, 3], [-3, NAN]),
        ([NAN, NAN], [5, 5], [NAN, NAN]),
        ([0.5, NAN], [1, 3], [1.5, 3.5]),
        ([NAN, 16, NAN], [2, 4, 8], [NAN, 20, 24]),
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
    check(sf.build_ebitda_use_income_before_taxes(f), [110, 110, 110, 108, 110, 110, 36, 108])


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
    check(sf.build_ebitda_use_operating_income(f), [46, 14, 14, 14, 44, 46, 54, 46, -18, 4])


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


def gap(tag: str) -> str:
    return f"{P}{tag}:gap"


def test_revenue_takes_the_first_candidate_with_a_value_not_marked_as_a_gap() -> None:
    # Revenues; its gap; RegulatedAndUnregulated...; marked; the 4th candidate; the 13th
    nan = NAN
    f = facts(
        Revenues=[10, 0, nan, 10, nan, nan],
        **{gap("Revenues"): [0, 1, nan, 1, nan, nan]},
        RegulatedAndUnregulatedOperatingRevenue=[nan, 20, 21, nan, 22, nan],
        **{gap("RegulatedAndUnregulatedOperatingRevenue"): [nan, 0, 0, nan, 1, nan]},
        RevenueFromContractWithCustomerIncludingAssessedTax=[nan, nan, nan, 30, 30, nan],
        SalesRevenueEnergyServices=[nan, nan, nan, nan, nan, 40],
    )
    check(sf.build_revenues(f), [10, 20, 21, 30, 30, 40])


def test_revenue_without_an_unmarked_candidate_keeps_the_value_of_the_first() -> None:
    nan = NAN
    f = facts(
        Revenues=[10, 10],
        **{gap("Revenues"): [0, 1]},
        SalesRevenueNet=[nan, 5],
        **{gap("SalesRevenueNet"): [nan, 1]},
    )
    check(sf.build_revenues(f), [10, 10])


def test_net_income_falls_back_to_common_then_profit_less_minority() -> None:
    # NetIncomeLoss; common; profit less minority; minority missing; profit marked as a gap
    nan = NAN
    f = facts(
        NetIncomeLoss=[5, nan, nan, nan, nan],
        NetIncomeLossAvailableToCommonStockholdersBasic=[nan, 7, nan, nan, nan],
        ProfitLoss=[9, 9, 9, 9, 9],
        **{gap("ProfitLoss"): [0, 0, 0, 0, 1]},
        NetIncomeLossAttributableToNoncontrollingInterest=[1, 1, 1, nan, 1],
    )
    check(sf.build_net_income(f), [5, 7, 8, 9, 0])


@pytest.mark.parametrize(
    "build", [sf.build_income_before_taxes, sf.build_income_before_income_taxes]
)
def test_income_before_taxes_falls_back_to_profit_plus_tax_before_net_income(
    build: Callable[[xr.DataArray], xr.DataArray],
) -> None:
    # profit plus tax; profit marked as a gap: net income plus tax; tax marked: no fallback; MI
    nan = NAN
    f = facts(
        **{IBT_FACT: [nan, nan, nan, 50]},
        ProfitLoss=[10, 10, 10, 10],
        **{gap("ProfitLoss"): [0, 1, 0, 0]},
        IncomeTaxExpenseBenefit=[2, 2, 2, 2],
        **{gap("IncomeTaxExpenseBenefit"): [0, 0, 1, 0]},
        NetIncomeLoss=[1, 1, 1, 1],
    )
    check(build(f), [12, 3, 0, 50])


def test_equity_skips_a_negative_full_equity_where_the_parent_equity_is_positive() -> None:
    nan = NAN
    f = facts(
        **{EQUITY_FULL: [-5, -5, 7, -5]},
        StockholdersEquity=[10, -3, 10, nan],
    )
    check(sf.build_equity(f), [10, -5, 7, -5])


def test_depreciation_takes_other_before_the_depreciation_sums_then_nonproduction() -> None:
    nan = NAN
    f = facts(
        Depreciation=[6, nan, nan, nan],
        AmortizationOfIntangibleAssets=[nan, nan, nan, nan],
        OtherDepreciationAndAmortization=[3, 3, nan, nan],
        DepreciationNonproduction=[4, 4, 4, nan],
    )
    check(sf.build_depreciation_and_amortization(f), [3, 3, 4, nan])


def test_interest_expense_takes_the_candidates_in_order_after_a_gap() -> None:
    nan = NAN
    f = facts(
        InterestExpense=[nan, 0, 2, nan],
        **{gap("InterestExpense"): [nan, 1, 0, nan]},
        InterestExpenseDebt=[5, 5, nan, nan],
        InterestExpenseOperating=[nan, nan, nan, nan],
        InterestAndDebtExpense=[1, 1, 1, 7],
        **{gap("InterestAndDebtExpense"): [0, 0, 0, 0]},
    )
    check(sf.build_interest_expense(f), [5, 5, 2, 7])


def test_gross_interest_of_ebitda_is_interest_expense_alone() -> None:
    # InterestExpenseDebt is not the gross interest: income less the net interest is taken
    # nor the expense of the net interest after the end of its series (no expense: the end zero)
    f = facts(
        **{IBT_FACT: [100, 100]},
        DepreciationAmortizationAndAccretionNet=[10, 10],
        InterestExpenseDebt=[9, 9],
        InterestIncomeExpenseNet=[-3, 0],
        **{gap("InterestIncomeExpenseNet"): [0, 1]},
        InvestmentIncomeInterest=[2, 2],
    )
    check(sf.build_ebitda_use_income_before_taxes(f), [115, 110])
    check(sf.build_interest_income_expense_net(f), [-3, 0])
    check(sf.build_interest_expense(f), [9, 9])


def test_cash_falls_back_to_cash() -> None:
    nan = NAN
    f = facts(
        CashAndCashEquivalentsAtCarryingValue=[nan, 3, 0],
        **{gap("CashAndCashEquivalentsAtCarryingValue"): [nan, 0, 1]},
        Cash=[2, 9, 8],
    )
    check(sf.build_cash_and_cash_equivalents(f), [2, 3, 8])
    check(sf.build_cash_and_cash_equivalents_full(f), [2, 3, 8])


def test_cash_takes_the_candidates_in_order_after_a_gap() -> None:
    # CashAndCashEquivalentsAtCarryingValue; Cash; with the restricted cash; with the short-term
    # investments; with the federal funds sold
    nan = NAN
    f = facts(
        CashAndCashEquivalentsAtCarryingValue=[1, 0, nan, nan, nan],
        **{gap("CashAndCashEquivalentsAtCarryingValue"): [0, 1, nan, nan, nan]},
        Cash=[9, 2, nan, nan, nan],
        CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents=[9, 9, 3, nan, nan],
        CashCashEquivalentsAndShortTermInvestments=[9, 9, 9, 4, nan],
        CashCashEquivalentsAndFederalFundsSold=[9, 9, 9, 9, 5],
        ShortTermInvestments=[2, nan, nan, 6, 10],
    )
    check(sf.build_cash_and_cash_equivalents(f), [1, 2, 3, 4, 5])
    # the short-term investments are not added to the cash with them
    check(sf.build_cash_and_cash_equivalents_full(f), [3, 2, 3, 4, 15])


def test_current_securities_are_not_added_to_the_cash_with_the_short_term_investments() -> None:
    # the cash with the short-term investments includes the current securities (TGT 2015-03-13);
    # the cash without them adds the securities
    nan = NAN
    f = facts(
        CashAndCashEquivalentsAtCarryingValue=[nan, 1],
        CashCashEquivalentsAndShortTermInvestments=[10, 10],
        ShortTermInvestments=[2, 2],
        AvailableForSaleSecuritiesCurrent=[3, 3],
        MarketableSecuritiesCurrent=[4, 4],
        AvailableForSaleSecuritiesDebtSecuritiesCurrent=[5, 5],
    )
    check(sf.build_cash_and_cash_equivalents_full(f), [10, 15])


def test_debt_takes_debt_current_and_long_term_debt_where_the_side_has_no_debt() -> None:
    # no current debt: DebtCurrent; DebtCurrent not below the long-term debt current or the
    # borrowings: the whole current debt, below: not; no noncurrent debt: LongTermDebt above its
    # current part, else none (it includes the current part, compared without the current finance
    # lease); the noncurrent finance lease is added
    nan = NAN
    f = facts(
        LongTermDebtCurrent=[nan, 3, 3, nan, nan, nan, 3, 100, 6, nan],
        FinanceLeaseLiabilityCurrent=[nan, nan, nan, nan, nan, nan, nan, 10, nan, nan],
        ShortTermBorrowings=[nan, nan, nan, 4, nan, nan, nan, nan, nan, 6],
        DebtCurrent=[5, 5, 5, 5, nan, nan, nan, nan, 5, 5],
        LongTermDebtNoncurrent=[nan, nan, nan, nan, 6, nan, nan, nan, nan, nan],
        FinanceLeaseLiabilityNoncurrent=[nan, nan, nan, nan, nan, 2, 2, nan, nan, nan],
        LongTermDebt=[7, 3, 7, 7, 7, 7, 2, 105, 7, 7],
    )
    # LongTermDebt less its current part, which the current debt has: 7 - 3, 105 - 100, 7 - 6
    check(sf.build_debt(f), [12, 5, 9, 12, 6, 9, 5, 115, 7, 13])


def test_debt_current_not_below_each_current_part_replaces_them() -> None:
    # DebtCurrent with the current finance lease, the borrowings and the paper; equal to the
    # largest part; below the paper
    nan = NAN
    f = facts(
        LongTermDebtCurrent=[2, 2, nan],
        FinanceLeaseLiabilityCurrent=[1, nan, nan],
        ShortTermBorrowings=[3, 4, nan],
        CommercialPaper=[5, nan, 6],
        DebtCurrent=[8, 4, 5],
        LongTermDebtNoncurrent=[10, 10, 10],
    )
    check(sf.build_debt(f), [18, 14, 16])


def test_debt_current_below_the_mixed_current_part_does_not_replace_the_current_parts() -> None:
    # DebtCurrent below the current debt with the leases (above the borrowings): the mixed part
    # and the borrowings; not below it: the whole current debt
    f = facts(
        LongTermDebtAndCapitalLeaseObligationsCurrent=[6, 6],
        ShortTermBorrowings=[2, 2],
        DebtCurrent=[5, 9],
        LongTermDebtNoncurrent=[10, 10],
    )
    check(sf.build_debt(f), [18, 19])


def test_debt_takes_the_bank_loans_without_borrowings_and_adds_the_lines_of_credit() -> None:
    nan = NAN
    f = facts(
        ShortTermBorrowings=[3, 0, nan, nan],
        ShortTermBankLoansAndNotesPayable=[7, 7, 7, nan],
        LinesOfCreditCurrent=[1, 1, nan, 2],
        LongTermDebtNoncurrent=[10, 10, 10, 10],
    )
    check(sf.build_debt(f), [13, 18, 17, 12])


def test_debt_of_the_lines_of_credit_alone_adds_the_notes() -> None:
    # lines alone: with the notes; lines with another part: no notes; no lines: the notes
    nan = NAN
    f = facts(
        LinesOfCreditCurrent=[50, 50, 50, nan],
        UnsecuredLongTermDebt=[643, 643, nan, 643],
        LongTermDebtNoncurrent=[nan, 10, nan, nan],
    )
    check(sf.build_debt(f), [693, 60, 50, 643])


def test_debt_of_the_lines_of_credit_alone_is_the_combined_debt_where_it_is_filed() -> None:
    # lines alone with the combined debt: the combined debt; without it or with its zero (the
    # sibling zero of a report without it): the lines and the notes
    nan = NAN
    f = facts(
        LinesOfCreditCurrent=[50, 50, 50],
        DebtLongtermAndShorttermCombinedAmount=[500, nan, 0],
        UnsecuredLongTermDebt=[643, 643, 643],
    )
    check(sf.build_debt(f), [500, 693, 693])


def test_debt_counts_once_the_long_term_debt_current_equal_to_the_borrowings() -> None:
    # equal without the mixed current part: once; with it, the mixed part; not equal: both
    nan = NAN
    f = facts(
        ShortTermBorrowings=[4, 4, 4],
        LongTermDebtCurrent=[4, 4, 3],
        LongTermDebtAndCapitalLeaseObligationsCurrent=[nan, 6, nan],
        LongTermDebtNoncurrent=[10, 10, 10],
    )
    check(sf.build_debt(f), [14, 20, 17])


def test_debt_leaves_out_the_commercial_paper_the_borrowings_cover() -> None:
    f = facts(ShortTermBorrowings=[10, 3, 4], CommercialPaper=[4, 4, 4])
    check(sf.build_debt(f), [10, 7, 4])


def test_zero_debt_takes_the_combined_debt_then_the_positive_notes() -> None:
    nan = NAN
    f = facts(
        LongTermDebtNoncurrent=[nan, nan, nan, 1],
        DebtLongtermAndShorttermCombinedAmount=[11, nan, 0, 11],
        NotesPayable=[5, 5, 5, 5],
        SeniorNotes=[-3, -3, -3, -3],
        LoansPayable=[2, 2, nan, 2],
    )
    check(sf.build_debt(f), [11, 7, 5, 5])


def test_debt_and_cash_tags_are_balance_facts_of_their_indicators() -> None:
    debt_tags = [
        P + "ShortTermBankLoansAndNotesPayable",
        P + "LinesOfCreditCurrent",
        P + "WarehouseAgreementBorrowings",
        P + "AdvancesFromFederalHomeLoanBanks",
        P + "LongTermLineOfCredit",
    ]
    cash_tags = [
        P + "CashAndCashEquivalentsAtCarryingValue",
        P + "Cash",
        P + "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
        P + "CashCashEquivalentsAndShortTermInvestments",
        P + "CashCashEquivalentsAndFederalFundsSold",
    ]
    assert sf._indicator_tags(sf.GLOBAL_INDICATORS["cash_and_cash_equivalents"]) == cash_tags
    for name in ("debt", "net_debt", "ev"):
        assert set(debt_tags) <= set(sf._indicator_tags(sf.GLOBAL_INDICATORS[name]))
    for name in ("cash_and_cash_equivalents_full", "net_debt", "ev"):
        assert set(cash_tags) <= set(sf._indicator_tags(sf.GLOBAL_INDICATORS[name]))
    assert set(debt_tags + cash_tags) <= set(sf.GLOBAL_ANNUAL_US_GAAPS)
    assert all(sf._SIBLING_FACTS[tag] == (sf._ANNUAL_REPORT_FACT,) for tag in debt_tags)


def test_debt_does_not_request_the_operating_leases() -> None:
    assert not [fact for fact in sf.FACT_GROUPS["debt"] if "OperatingLease" in fact]


def test_operating_leases_stay_balance_facts_for_the_indicators_of_the_caller() -> None:
    leases = [fact for fact in sf.GLOBAL_ANNUAL_US_GAAPS if "OperatingLease" in fact]
    assert len(leases) == 2
    assert set(leases) <= sf._BALANCE_FACTS
    assert not set(leases) & set(sf.GLOBAL_INDICATORS["debt"]["facts"])


REVENUE_ORDER = [
    "Revenues",
    "RegulatedAndUnregulatedOperatingRevenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "SalesRevenueNet",
    "SalesRevenueGoodsNet",
    "SalesRevenueServicesNet",
    "RevenuesNetOfInterestExpense",
    "HomeBuildingRevenue",
    "HealthCareOrganizationRevenueNetOfPatientServiceRevenueProvisions",
    "RefiningAndMarketingRevenue",
    "OilAndGasSalesRevenue",
    "SalesRevenueEnergyServices",
]
INTEREST_ORDER = [
    "InterestExpense",
    "InterestExpenseDebt",
    "InterestExpenseOperating",
    "InterestAndDebtExpense",
]


@pytest.mark.parametrize("position", range(len(REVENUE_ORDER) - 1))
def test_revenue_takes_the_earlier_of_two_candidates(position: int) -> None:
    first, second = REVENUE_ORDER[position : position + 2]
    check(sf.build_revenues(facts(**{first: [1], second: [2]})), [1])


@pytest.mark.parametrize("position", range(len(INTEREST_ORDER) - 1))
def test_interest_expense_takes_the_earlier_of_two_candidates(position: int) -> None:
    first, second = INTEREST_ORDER[position : position + 2]
    check(sf.build_interest_expense(facts(**{first: [1], second: [2]})), [1])


def test_net_income_takes_the_net_income_before_the_income_of_the_common_stockholders() -> None:
    f = facts(NetIncomeLoss=[5], NetIncomeLossAvailableToCommonStockholdersBasic=[7], ProfitLoss=[9])
    check(sf.build_net_income(f), [5])


def test_debt_current_not_below_the_commercial_paper_replaces_it() -> None:
    check(sf.build_debt(facts(CommercialPaper=[4, 4], DebtCurrent=[5, 3])), [5, 4])


@pytest.mark.parametrize(
    "notes",
    [
        "NotesPayable",
        "ConvertibleLongTermNotesPayable",
        "ConvertibleDebtNoncurrent",
        "ConvertibleNotesPayableCurrent",
        "SeniorNotes",
        "UnsecuredLongTermDebt",
        "LoansPayable",
        "FederalHomeLoanBankAdvances",
        "OtherBorrowings",
        "SubordinatedDebt",
        "JuniorSubordinatedNotes",
        "WarehouseAgreementBorrowings",
        "AdvancesFromFederalHomeLoanBanks",
        "LongTermLineOfCredit",
    ],
)
def test_zero_debt_takes_each_of_the_notes(notes: str) -> None:
    check(sf.build_debt(facts(**{notes: [3]})), [3])


def test_annual_indicator_names_are_those_with_only_annual_facts() -> None:
    names = sf.get_annual_indicator_names()
    expected = [
        name
        for name, spec in sf.GLOBAL_INDICATORS.items()
        if all(fact in sf.GLOBAL_ANNUAL_US_GAAPS for fact in sf._indicator_tags(spec))
    ]
    assert names
    assert names == expected
    assert len(names) < len(sf.GLOBAL_INDICATORS)


def test_long_term_debt_leaves_out_its_current_part_given_with_the_leases() -> None:
    f = facts(LongTermDebt=[105], LongTermDebtAndCapitalLeaseObligationsCurrent=[100])
    check(sf.build_debt(f), [105])


def test_eps_falls_back_to_the_diluted_eps_of_continuing_operations() -> None:
    check(sf.build_eps(facts(IncomeLossFromContinuingOperationsPerDilutedShare=[3.0])), [3.0])
    both = facts(IncomeLossFromContinuingOperationsPerDilutedShare=[3.0], EarningsPerShareDiluted=[2.0])
    check(sf.build_eps(both), [2.0])


def test_revenue_of_a_bank_is_the_net_interest_and_the_noninterest_income() -> None:
    bank = facts(InterestIncomeExpenseNet=[70.0], NoninterestIncome=[30.0])
    check(sf.build_revenues(bank), [100.0])
    tagged = facts(Revenues=[500.0], InterestIncomeExpenseNet=[70.0], NoninterestIncome=[30.0])
    check(sf.build_revenues(tagged), [500.0])
    contracts = facts(
        RevenueFromContractWithCustomerIncludingAssessedTax=[6.0],
        InterestIncomeExpenseNet=[70.0],
        NoninterestIncome=[30.0],
    )
    check(sf.build_revenues(contracts), [100.0])
    check(sf.build_revenues(facts(InterestIncomeExpenseNet=[-70.0, -70.0])), [NAN, NAN])


def test_interest_expense_without_its_tag_is_taken_from_the_net_interest() -> None:
    net = facts(InterestIncomeExpenseNet=[-40.0, 40.0], InvestmentIncomeInterest=[5.0, 5.0])
    check(sf.build_interest_expense(net), [45.0, NAN])
    tagged = facts(InterestExpense=[10.0], InterestIncomeExpenseNet=[-40.0])
    check(sf.build_interest_expense(tagged), [10.0])


def test_debt_reads_the_totals_and_the_notes_given_under_other_tags() -> None:
    long_total = "LongTermDebtAndCapitalLeaseObligationsIncludingCurrentMaturities"
    check(sf.build_debt(facts(**{long_total: [90.0]}, OtherShortTermBorrowings=[10.0])), [100.0])
    check(sf.build_debt(facts(**{long_total: [90.0]}, LongTermDebtNoncurrent=[80.0])), [80.0])
    check(sf.build_debt(facts(DebtAndCapitalLeaseObligations=[77.0])), [77.0])
    check(sf.build_debt(facts(SeniorNotes=[50.0], SeniorLongTermNotes=[51.0])), [50.0])
    check(sf.build_debt(facts(SeniorLongTermNotes=[40.0], UnsecuredDebt=[5.0])), [45.0])
    check(sf.build_debt(facts(NotesPayable=[48.0, 6.0], UnsecuredDebt=[41.0, 34.0])), [48.0, 40.0])
    check(sf.build_debt(facts(ConvertibleDebtCurrent=[9.0])), [9.0])


def test_operating_income_not_reported_stays_empty() -> None:
    f = facts(
        OperatingIncomeLoss=[70.0, NAN],
        **{IBT_FACT: [30.0, 30.0]},
        InterestExpense=[8.0, 8.0],
    )
    check(sf.build_operating_income(f), [70.0, NAN])


def test_federal_home_loan_bank_advances_are_added_to_the_debt() -> None:
    f = facts(
        OtherShortTermBorrowings=[6.0, 6.0],
        LongTermDebtAndCapitalLeaseObligations=[26.0, 26.0],
        AdvancesFromFederalHomeLoanBanks=[20.0, NAN],
    )
    check(sf.build_debt(f), [52.0, 32.0])
    check(sf.build_debt(facts(AdvancesFromFederalHomeLoanBanks=[20.0])), [20.0])


def test_lines_of_credit_within_the_short_term_borrowings_are_counted_once() -> None:
    f = facts(
        ShortTermBorrowings=[906.0, 10.0],
        LinesOfCreditCurrent=[132.0, 30.0],
        LongTermDebtNoncurrent=[3245.0, 100.0],
    )
    check(sf.build_debt(f), [4151.0, 140.0])


def test_long_term_debt_is_noncurrent_where_the_combined_debt_adds_the_current_part() -> None:
    f = facts(
        LongTermDebt=[1172.0, 1172.0],
        LongTermDebtCurrent=[25.0, 25.0],
        DebtLongtermAndShorttermCombinedAmount=[1197.0, NAN],
    )
    check(sf.build_debt(f), [1197.0, 1172.0])


def test_notes_payable_above_the_debt_of_the_other_tags_are_the_debt() -> None:
    f = facts(LongTermDebt=[31.0, 1500.0], NotesPayable=[1618.0, 1505.0])
    check(sf.build_debt(f), [1618.0, 1500.0])


def test_advances_within_the_long_term_debt_are_counted_once() -> None:
    f = facts(
        LongTermDebt=[57.0],
        SeniorNotes=[38.0],
        SubordinatedDebt=[3.0],
        OtherBorrowings=[3.0],
        AdvancesFromFederalHomeLoanBanks=[13.0],
    )
    check(sf.build_debt(f), [57.0])
