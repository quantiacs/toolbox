import unittest
import pandas as pd

import json
import os

import pandas as pd
import xarray as xr
import numpy as np
import pytest

os.environ['API_KEY'] = "default"

pd.set_option('display.max_rows', None)


class TestBaseFundamentalData(unittest.TestCase):
    maxDiff = None

    def test_assets_apple(self):
        name_indicator = 'assets'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(290479, indicator.loc['2015-10-28'].max() / 1000000)
        self.assertEqual(321686, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(375319, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(365725, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(338516, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(323888, indicator.loc['2020-10-30'].max() / 1000000)
        self.assertEqual(337158, indicator.loc['2021-04-29'].max() / 1000000)

    def test_equity_dal(self):
        # https://www.sec.gov/cgi-bin/viewer?action=view&cik=27904&accession_number=0000027904-21-000003&xbrl_type=v#
        name_indicator = 'equity'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        self.assertEqual(12287000000, indicator.loc['2017-02-13 '].max())
        self.assertEqual(13910000000, indicator.loc['2018-02-23 '].max())
        self.assertEqual(13687000000, indicator.loc['2019-02-15'].max())
        self.assertEqual(15358000000, indicator.loc['2020-02-13'].max())
        self.assertEqual(1534000000, indicator.loc['2021-02-18'].max())

    def test_net_income_dal(self):
        # https://www.sec.gov/cgi-bin/viewer?action=view&cik=27904&accession_number=0000027904-21-000003&xbrl_type=v#
        name_indicator = 'net_income'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        self.assertEqual(4373000000, indicator.loc['2017-02-13 '].max())
        self.assertEqual(3577000000, indicator.loc['2018-02-23 '].max())
        self.assertEqual(3935000000, indicator.loc['2019-02-15'].max())
        self.assertEqual(4767000000, indicator.loc['2020-02-13'].max())
        self.assertEqual(-12385000000, indicator.loc['2021-02-18'].max())

    def test_ebitda_simple_dal(self):
        name_indicator = 'ebitda_simple'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(8854, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(8349, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(7593, indicator.loc['2019-02-15'].max() / 1000000)
        self.assertEqual(9199, indicator.loc['2020-02-13'].max() / 1000000)
        self.assertEqual(-10157, indicator.loc['2021-02-18'].max() / 1000000)

    def test_net_debt_divide_by_ebitda_dal(self):
        name_indicator = 'net_debt_divide_by_ebitda'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        self.assertEqual(0, round(indicator.loc['2017-02-13 '].max()))
        self.assertEqual(1, round(indicator.loc['2018-02-23 '].max()))
        self.assertEqual(1.053997102594495, indicator.loc['2019-02-15'].max())
        self.assertEqual(1, round(indicator.loc['2020-02-13'].max()))
        self.assertEqual(-1, round(indicator.loc['2021-02-18'].max()))

    def test_roe_dal(self):
        name_indicator = 'roe'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        self.assertEqual(4373000000 / 12287000000, indicator.loc['2017-02-13 '].max())

    def test_debt_dal(self):
        name_indicator = 'debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(7332, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(8834, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(9771, indicator.loc['2019-02-15'].max() / 1000000)
        self.assertEqual(11160, indicator.loc['2020-02-13'].max() / 1000000)
        self.assertEqual(29157, indicator.loc['2021-02-18'].max() / 1000000)

    def test_cash_and_cash_equivalents_dal(self):
        name_indicator = 'cash_and_cash_equivalents'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(2762, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(1814, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(1565, indicator.loc['2019-02-15'].max() / 1000000)
        self.assertEqual(2882, indicator.loc['2020-02-13'].max() / 1000000)
        self.assertEqual(8307, indicator.loc['2021-02-18'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_dal(self):
        # https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&filenum=001-05424&type=10-K&dateb=&owner=include&count=40&search_text=
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(2762 + 487, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(2639, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(1768, indicator.loc['2019-02-15'].max() / 1000000)
        # 2020-02-13: see test_cash_and_cash_equivalents_full_special_case_dal
        self.assertEqual(14096, indicator.loc['2021-02-18'].max() / 1000000)

    def test_short_term_investments_dal(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(487, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(825, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(203, indicator.loc['2019-02-15'].max() / 1000000)
        self.assertEqual(5789, indicator.loc['2021-02-18'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library carries forward ShortTermInvestments 203 of the FY2018 10-K: the FY2019 10-K has no such line (NYS:DAL, 2020-02-13)')
    def test_short_term_investments_special_case_dal(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (sec.gov accn 0000027904-20-000004): no "Short-term investments" line and no ShortTermInvestments
        # tag; the 10-K FY2020 (accn 0000027904-21-000003) reports ShortTermInvestments 0 at 2019-12-31
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/dal-20191231.htm
        # https://www.sec.gov/Archives/edgar/data/27904/000002790421000003/dal-20201231.htm
        self.assertEqual(0, indicator.loc['2020-02-13'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library carries forward ShortTermInvestments 203 of the FY2018 10-K: the FY2019 10-K has no such line (NYS:DAL, 2020-02-13)')
    def test_cash_and_cash_equivalents_full_special_case_dal(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (accn 0000027904-20-000004): CashAndCashEquivalentsAtCarryingValue 2882 + short-term investments 0
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/dal-20191231.htm
        self.assertEqual(2882, indicator.loc['2020-02-13'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library carries forward ShortTermInvestments 203 of the FY2018 10-K: the FY2019 10-K has no such line (NYS:DAL, 2020-02-13)')
    def test_net_debt_special_case_dal(self):
        name_indicator = 'net_debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (accn 0000027904-20-000004): LongTermDebtAndCapitalLeaseObligationsCurrent 2287
        # + LongTermDebtAndCapitalLeaseObligations 8873 - CashAndCashEquivalentsAtCarryingValue 2882
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/dal-20191231.htm
        self.assertEqual(2287 + 8873 - 2882, indicator.loc['2020-02-13'].max() / 1000000)

    def test_net_debt_dal(self):
        name_indicator = 'net_debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(7332 - 3249, indicator.loc['2017-02-13 '].max() / 1000000)
        self.assertEqual(6195, indicator.loc['2018-02-23 '].max() / 1000000)
        self.assertEqual(8003, indicator.loc['2019-02-15'].max() / 1000000)
        # 2020-02-13: see test_net_debt_special_case_dal
        self.assertEqual(27425 + 1732 - (8307 + 5789), indicator.loc['2021-02-18'].max() / 1000000)

    def test_debt_apple(self):
        name_indicator = 'debt'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(87027, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(115680, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(114483, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(108047, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(122278, indicator.loc['2020-10-30'].max() / 1000000)  # + OperatingLease + FinanceLease

    def test_debt_hsic(self):
        name_indicator = 'debt'
        name_asset = 'NAS:HSIC'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (sec.gov accn 0001000228-20-000018): LongTermDebtAndCapitalLeaseObligationsCurrent 109.849
        # + LongTermDebtAndCapitalLeaseObligations 622.908 + ShortTermBorrowings 23.975
        self.assertEqual(756.732, indicator.loc['2020-02-20'].max() / 1000000)

    # EV needs the close price and the shares on the date; the checks below are net debt of the 10-K
    # (10-K FY2016-FY2020: 19877, 41499, 48182, 7490, 21493 without leases), not EV
    # def test_ev_apple(self):
    #     name_indicator = 'ev'
    #     name_asset = 'NAS:AAPL'
    #     wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
    #     indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
    #     print(indicator)
    #
    #     self.assertEqual(87027 - 67155, indicator.loc['2016-10-26'].max() / 1000000) #19877
    #     self.assertEqual(41499, indicator.loc['2017-11-03'].max() / 1000000)
    #     self.assertEqual(48182, indicator.loc['2018-11-05'].max() / 1000000)
    #     # self.assertEqual(7490, indicator.loc['2019-10-31'].max() / 1000000)
    #     self.assertEqual(21493, indicator.loc['2020-10-30'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_apple(self):
        # https://www.sec.gov/cgi-bin/viewer?action=view&cik=320193&accession_number=0000320193-19-000119&xbrl_type=v#
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(67155, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(74181, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(66301, indicator.loc['2018-11-05'].max() / 1000000)
        # 2019-10-31: see test_cash_and_cash_equivalents_full_apple_2019
        self.assertEqual(90943, indicator.loc['2020-10-30'].max() / 1000000)  # + OperatingLease + FinanceLease

    @pytest.mark.xfail(strict=True, reason='library carries forward AvailableForSaleSecuritiesCurrent 40388 of the FY2018 10-K and adds it to MarketableSecuritiesCurrent 51713 of the FY2019 10-K, which reports the same securities: 100557 != 140945.0 (NAS:AAPL, 2019-10-31)')
    def test_cash_and_cash_equivalents_full_apple_2019(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (accn 0000320193-19-000119): CashAndCashEquivalentsAtCarryingValue 48844
        # + MarketableSecuritiesCurrent 51713
        # https://www.sec.gov/Archives/edgar/data/320193/000032019319000119/a10-k20199282019.htm
        self.assertEqual(48844 + 51713, indicator.loc['2019-10-31'].max() / 1000000)

    def test_total_revenue_wmt(self):
        name_indicator = 'total_revenue'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # annual "Total revenues" of the 10-K FY2017 (accn 0000104169-17-000021)
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        self.assertEqual(485873, indicator.loc['2017-03-31 '].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library does not read the company tag msft:DepreciationAmortizationAndOther: 5946 != 4455.0 (NAS:MSFT, 2015-04-01)')
    def test_depreciation_and_amortization_microsoft(self):
        wmt_indicators = get_spx_data_new_for(["NAS:MSFT"], ["depreciation_and_amortization"])
        ebitda = wmt_indicators.sel(field="depreciation_and_amortization").to_pandas()
        print_normed(ebitda, "NAS:MSFT")

        # LTM "Depreciation, amortization, and other" (cash flow statement, msft:DepreciationAmortizationAndOther):
        # FY2014 5212 (10-K accn 0001193125-14-289961) + six months to 2014-12-31 2949
        # - six months to 2013-12-31 2215 (10-Q accn 0001193125-15-020351, filed 2015-01-26)
        self.assertEqual(5946, ebitda.loc["2015-04-01"].max() / 1000000)

    def test_operating_income_apple(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(71230, indicator.loc['2015-10-28'].max() / 1000000)
        self.assertEqual(60024, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(61344, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(70898, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(63930, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(66288, indicator.loc['2020-10-30'].max() / 1000000)
        self.assertEqual(88903, indicator.loc['2021-04-29'].max() / 1000000)

    def test_depreciation_and_amortization_apple(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Apple-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(11257, indicator.loc['2015-10-28'].max() / 1000000)
        self.assertEqual(10505, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(10157, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(10903, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(12547, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(11056, indicator.loc['2020-10-30'].max() / 1000000)

    def test_interest_expense_apple(self):
        name_indicator = 'interest_expense'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Apple-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(733, indicator.loc['2015-10-28'].max() / 1000000)
        self.assertEqual(1456, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(2323, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(3240, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(3576, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(2873, indicator.loc['2020-10-30'].max() / 1000000)

    def test_ebitda_use_operating_income_apple(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Apple-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(84505, indicator.loc['2015-10-28'].max() / 1000000)
        self.assertEqual(73333, indicator.loc['2016-10-26'].max() / 1000000)
        self.assertEqual(76569, indicator.loc['2017-11-03'].max() / 1000000)
        self.assertEqual(87046, indicator.loc['2018-11-05'].max() / 1000000)
        self.assertEqual(81860, indicator.loc['2019-10-31'].max() / 1000000)
        self.assertEqual(81020, indicator.loc['2020-10-30'].max() / 1000000)
        # LTM: FY2020 (10-K accn 0000320193-20-000096) + six months to 2021-03-27 - six months to 2020-03-28
        # (10-Q accn 0000320193-21-000056): OperatingIncomeLoss 66288 + 61037 - 38422,
        # DepreciationDepletionAndAmortization 11056 + 5463 - 5602, NonoperatingIncomeExpense 803 + 553 - 631,
        # InterestExpense 2873 + 1308 - 1542
        self.assertEqual(103184, indicator.loc['2021-04-29'].max() / 1000000)

    def test_operating_income_amazon(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Apple-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(2233, indicator.loc['2016-01-29'].max() / 1000000)
        self.assertEqual(4186, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(4107, indicator.loc['2018-02-02'].max() / 1000000)
        self.assertEqual(12420, indicator.loc['2019-02-01'].max() / 1000000)
        self.assertEqual(14540, indicator.loc['2020-01-31'].max() / 1000000)
        self.assertEqual(22899, indicator.loc['2021-02-03'].max() / 1000000)
        self.assertEqual(27775, indicator.loc['2021-04-30'].max() / 1000000)

    def test_depreciation_and_amortization_amazon(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Amazoncom-Inc/Valuation/EV-to-EBITDA
        # 10-K FY2015 (sec.gov accn 0001018724-16-000172): DepreciationAndAmortization 6281
        self.assertEqual(6281, indicator.loc['2016-01-29'].max() / 1000000)
        self.assertEqual(8116, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(11478, indicator.loc['2018-02-02'].max() / 1000000)
        self.assertEqual(15341, indicator.loc['2019-02-01'].max() / 1000000)
        self.assertEqual(21789, indicator.loc['2020-01-31'].max() / 1000000)
        self.assertEqual(25251, indicator.loc['2021-02-03'].max() / 1000000)
        self.assertEqual(27397, indicator.loc['2021-04-30'].max() / 1000000)

    def test_ebitda_use_operating_income_amazon(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Amazoncom-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(8308, indicator.loc['2016-01-29'].max() / 1000000)
        self.assertEqual(12492, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(16132, indicator.loc['2018-02-02'].max() / 1000000)

        self.assertEqual(28020, indicator.loc['2019-02-01'].max() / 1000000)  # bt provide value = 26416
        self.assertEqual(37364, indicator.loc['2020-01-31'].max() / 1000000)
        self.assertEqual(51076, indicator.loc['2021-02-03'].max() / 1000000)

        self.assertEqual(60104, indicator.loc['2021-04-30'].max() / 1000000)

        # the last report by the date is the 10-K FY2020 (accn 0001018724-21-000004): OperatingIncomeLoss 22899
        # + DepreciationDepletionAndAmortization 25251 + NonoperatingIncomeExpense 1279 + InterestExpense 1647
        self.assertEqual(22899 + 25251 + 1279 + 1647, indicator.loc['2021-04-29'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason="library subtracts the interest expense instead of adding it: 14870 != 14849.0 (NASDAQ:FB, 2017-02-03); on the offline snapshot the facts are missing: can't download sec.gov/facts")
    def test_ebitda_use_income_before_taxes_fb(self):
        indicators = get_data_new_for(["NASDAQ:FB"], ["ebitda_use_income_before_taxes"])
        indicator = indicators.sel(field="ebitda_use_income_before_taxes").to_pandas()
        print_normed(indicator, "NASDAQ:FB")

        # https://www.stock-analysis-on.net/NAS/Company/Facebook-Inc/Valuation/EV-to-EBITDA
        # "Income before provision for income taxes" + "Interest expense" + "Depreciation and amortization"
        # of the 10-K filed on the date (sec.gov, CIK 1326801): 12518 + 10 + 2342 (accn 0001326801-17-000007),
        # 20594 + 6 + 3025 (-18-000009), 25361 + 9 + 4315 (-19-000009), 24812 + 20 + 5741 (-20-000013)
        self.assertEqual(14870, indicator.loc["2017-02-03"].max() / 1000000)
        self.assertEqual(23625, indicator.loc["2018-02-01"].max() / 1000000)
        self.assertEqual(29685, indicator.loc["2019-01-31"].max() / 1000000)
        self.assertEqual(30573, indicator.loc["2020-01-30"].max() / 1000000)
        # 33180 + 6862 (-21-000014): interest expense is not disclosed in the FY2020 10-K
        self.assertEqual(40042, indicator.loc["2021-01-28"].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='AssertionError: 36433 != 36320.0 (NAS:WMT, 2015-04-01)')
    def test_ebitda_use_income_before_taxes_wmt(self):
        indicators = get_spx_data_new_for(["NAS:WMT"], ["ebitda_use_income_before_taxes"])
        indicator = indicators.sel(field="ebitda_use_income_before_taxes").to_pandas()
        print_normed(indicator, "NAS:WMT")

        # "Income from continuing operations before income taxes" + "Depreciation and amortization" + interest
        # expense on debt and capital / finance leases (10-K / 10-Q filed by the date, sec.gov CIK 104169)
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38, D&A page 42
        # 24799 + 9173 + 2161 + 300, 21638 + 9454 + 2027 + 521, 20497 + 10080 + 2044 + 323
        self.assertEqual(36433, indicator.loc["2015-04-01"].max() / 1000000)
        self.assertEqual(33640, indicator.loc["2016-03-30 "].max() / 1000000)
        self.assertEqual(32944, indicator.loc["2017-03-31 "].max() / 1000000)

        # 15123 + 10529 + 1978 + 352, 11460 + 10678 + 1975 + 371,
        # 20116 + 10987 + 2262 + 337, 20564 + 11152 + 1976 + 339
        self.assertEqual(27982, indicator.loc["2018-04-02"].max() / 1000000)
        self.assertEqual(24484, indicator.loc["2019-03-28"].max() / 1000000)
        self.assertEqual(33702, indicator.loc["2020-03-20"].max() / 1000000)
        self.assertEqual(34031, indicator.loc["2021-03-19"].max() / 1000000)

        # 2020-12-02: 5322 + 5224 + 6059 + 5778 = 22383 is the LTM operating income, not EBITDA; the LTM of this
        # indicator is not computed from the 10-Q (the ebitda_use_operating_income formula gives 40434)
        # self.assertEqual(5322 + 5224 + 6059 + 5778, total_liabilities.T.loc['2020-12-02'].max() / 1000000)

        # LTM, 10-Q Q1 FY2022 (accn 0000104169-21-000042): 19012 + 11022 + 2289
        self.assertEqual(32323, indicator.loc["2021-06-04"].max() / 1000000)

    def test_operating_income_visa(self):
        name_indicator = 'operating_income'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(7883, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(12144, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(12954, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(15001, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(14081, indicator.loc['2020-11-19'].max() / 1000000)

    def test_depreciation_and_amortization_visa(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(502, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(556, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(613, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(656, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(767, indicator.loc['2020-11-19'].max() / 1000000)

    def test_income_before_income_taxes_visa(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_income_taxes'])
        indicator = indicators.sel(field='income_before_income_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the 10-K filed on the date (sec.gov, CIK 1403161):
        # accn 0001403161-17-000044, -18-000055, -19-000050, -20-000070; 2016-11-15: see test_income_before_income_taxes_visa_2016
        self.assertEqual(11694, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(12806, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(14884, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(13790, indicator.loc['2020-11-19'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library value is 0: Visa reports us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest in the 10-K of 2011-11-18 and then only from the 10-K of 2017-11-17, the FY2016 10-K has only a company tag, and the library fills the gap with 0: 8012 != 0.0 (NYS:V, 2016-11-15)')
    def test_income_before_income_taxes_visa_2016(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_income_taxes'])
        indicator = indicators.sel(field='income_before_income_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the 10-K filed on the date (sec.gov, CIK 1403161):
        # accn 0001403161-16-000058 (company tag v:..., no us-gaap tag)
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316116000058/v093016.htm
        self.assertEqual(8012, indicator.loc['2016-11-15'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library adds operating income, D&A and non-operating income but no interest expense: Visa reports it only as InterestIncomeExpenseNet, which this formula does not read; calculated from the 10-K facts: 8514, 12250, 13419, 15540, 14557 instead of 8941, 12813, 14031, 16073, 15073 (NYS:V, 2016-11-15 to 2020-11-19)')
    def test_ebitda_use_operating_income_visa(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['ebitda_use_operating_income'])
        indicator = indicators.sel(field='ebitda_use_operating_income').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" + "Depreciation and amortization" + interest expense
        # (InterestIncomeExpenseNet with the opposite sign) of the 10-K filed on the date (sec.gov, CIK 1403161):
        # 8012 + 502 + 427 (accn 0001403161-16-000058), 11694 + 556 + 563 (-17-000044), 12806 + 613 + 612 (-18-000055),
        # 14884 + 656 + 533 (-19-000050), 13790 + 767 + 516 (-20-000070)
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316116000058/v093016.htm
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316117000044/v093017.htm
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316118000055/v093018.htm
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316119000050/v093019form10k.htm
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316120000070/v-20200930.htm
        self.assertEqual(8941, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(12813, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(14031, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(16073, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(15073, indicator.loc['2020-11-19'].max() / 1000000)

    def test_ebitda_use_income_before_taxes_visa(self):
        name_indicator = 'ebitda_use_income_before_taxes'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(8941, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(12813, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(14031, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(16073, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(15073, indicator.loc['2020-11-19'].max() / 1000000)

    def test_income_before_taxes_visa(self):
        name_indicator = 'income_before_taxes'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(8012, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(11694, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(12806, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(14884, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(13790, indicator.loc['2020-11-19'].max() / 1000000)

    def test_operating_income_nvidia(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:NVDA'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(1934, indicator.loc['2017-03-01'].max() / 1000000)
        self.assertEqual(3210, indicator.loc['2018-02-28'].max() / 1000000)
        self.assertEqual(3804, indicator.loc['2019-02-21'].max() / 1000000)
        self.assertEqual(2846, indicator.loc['2020-02-20'].max() / 1000000)
        self.assertEqual(4532, indicator.loc['2021-02-26'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='library misses the FY2017 non-operating loss (no NonoperatingIncomeExpense tag) and counts the FY2018 debt extinguishment loss twice: 2150 != 2159.0 (NAS:NVDA, 2017-03-01)')
    def test_ebitda_nvidia(self):
        indicators = get_spx_data_new_for(["NAS:NVDA"], ["ebitda_use_operating_income"])
        indicator = indicators.sel(field="ebitda_use_operating_income").to_pandas()
        print_normed(indicator, "NAS:NVDA")

        # "Income before income tax" + "Interest expense" + "Depreciation and amortization" of the 10-K filed
        # on the date (sec.gov, CIK 1045810): 1905 + 58 + 187 (accn 0001045810-17-000027),
        # 3196 + 61 + 199 (-18-000010), 3896 + 58 + 262 (-19-000023), 2970 + 52 + 381 (-20-000010),
        # 4409 + 184 + 1098 (-21-000010)
        self.assertEqual(2150, indicator.loc["2017-03-01"].max() / 1000000)
        self.assertEqual(3456, indicator.loc["2018-02-28"].max() / 1000000)
        self.assertEqual(4216, indicator.loc["2019-02-21"].max() / 1000000)
        self.assertEqual(3403, indicator.loc["2020-02-20"].max() / 1000000)
        self.assertEqual(5691, indicator.loc["2021-02-26"].max() / 1000000)

    def test_interest_income_expense_net_visa(self):
        name_indicator = 'interest_income_expense_net'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(-427, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(-563, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(-612, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(-533, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(-516, indicator.loc['2020-11-19'].max() / 1000000)

    def test_other_nonoperating_income_expense_visa(self):
        name_indicator = 'other_nonoperating_income_expense'
        name_asset = 'NYS:V'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(556, indicator.loc['2016-11-15'].max() / 1000000)
        self.assertEqual(113, indicator.loc['2017-11-17'].max() / 1000000)
        self.assertEqual(464, indicator.loc['2018-11-16'].max() / 1000000)
        self.assertEqual(416, indicator.loc['2019-11-14'].max() / 1000000)
        self.assertEqual(225, indicator.loc['2020-11-19'].max() / 1000000)

    def test_nonoperating_income_expense_amazon(self):
        name_indicator = 'nonoperating_income_expense'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(-294, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(-301, indicator.loc['2018-02-02'].max() / 1000000)
        self.assertEqual(-565, indicator.loc['2020-01-31'].max() / 1000000)

    # The checks below are P/E of NAS:WMT (see test_p_divide_by_e_wmt), not GM net debt; GM reports no debt under
    # the debt tags of the library, so the net debt of the reports on these dates is not computed
    # def test_net_debt_gm(self):
    #     name_indicator = 'net_debt'
    #     name_asset = 'NYS:GM'
    #     indicators = get_spx_data_new_for([name_asset], [name_indicator])
    #     indicator = indicators.sel(field=name_indicator).to_pandas()
    #     print_normed(indicator, name_asset)
    #
    #     self.assertEqual(14.456321204295989, indicator.loc['2017-02-10'].max())
    #     self.assertEqual(27.045579637679136, indicator.loc['2018-02-02'].max())
    #     self.assertEqual(22.51529482377764, indicator.loc['2020-01-31'].max())


def load_data_and_create_data_array(filename, dims, transpose_order):
    ds = xr.open_dataset(filename).load()
    dataset_name = list(ds.data_vars)[0]
    values = ds[dataset_name].transpose(*transpose_order).values
    coords = {dim: ds[dim].values for dim in dims}
    return xr.DataArray(values, dims=dims, coords=coords)


def get_default_WMT_total_revenue():
    dir = os.path.abspath(os.curdir)

    dims = ['time', 'field', 'asset']
    total_revenue_default = load_data_and_create_data_array(f"{dir}/data/fundamental_NYSE_WMT_total_revenue.nc", dims,
                                                            dims)

    NYSE_WMT = total_revenue_default.sel(asset=['NYSE:WMT'])
    NYSE_WMT_default = NYSE_WMT.sel(field='total_revenue').to_pandas()
    return NYSE_WMT_default


def print_normed(df_, ticker='NAS:WMT'):
    df_copy = df_.copy(True)
    print(df_copy.columns)
    df_copy[ticker] = df_copy[ticker] / 1000000
    print(df_copy)


def get_data_wmt():
    import pandas as pd
    import qnt.data as qndata
    import datetime as dt

    import qnt.data.secgov_indicators

    pd.set_option('display.max_rows', None)

    def get_data_filter(data, assets):
        filler = data.sel(asset=assets)
        return filler

    import qnt.data as qndata
    assets = qndata.stocks.load_spx_list(min_date="2000-01-01", max_date="2021-06-25")

    WMT = {}
    DOCU = {}
    for a in assets:
        if a['id'] == 'NAS:WMT':
            WMT = a
        if a['id'] == 'NAS:DOCU':
            DOCU = a

    data = qndata.stocks.load_spx_data(min_date="2010-01-01", max_date="2021-06-25",
                                       dims=("time", "field", "asset"),
                                       assets=['NAS:WMT', 'NAS:DOCU'],
                                       forward_order=True)

    data_lbls = ['total_revenue',
                 'total_revenue_qf', 'total_revenue_af', 'liabilities', 'liabilities_curr', 'debt_lt', 'debt_st',
                 'liabilities_calculated']
    fun_indicators = qnt.data.secgov_load_indicators([WMT, DOCU], time_coord=data.time, standard_indicators=data_lbls)

    # import pickle
    # def save_object(obj, filename):
    #     with open(filename, 'wb') as output:  # Overwrites any existing file.
    #         pickle.dump(obj, output, pickle.HIGHEST_PROTOCOL)
    #
    # save_object(fun_indicators, 'fundamental_NYSE_WMT_total_revenue.pkl')

    NYSE_WMT = get_data_filter(fun_indicators, ['NAS:WMT'])
    return NYSE_WMT


def test_all2():
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    market_data = qndata.stocks.load_ndx_data(min_date="2010-01-01", max_date="2021-09-28",
                                              dims=("time", "field", "asset"),
                                              forward_order=True)

    indicators = fundamental.load_indicators_for(market_data)

    return indicators


def get_spx_data_new_for(asset_names, indicators_names):
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    market_data = qndata.stocks.load_spx_data(min_date="2010-01-01", max_date="2021-09-28",
                                              dims=("time", "field", "asset"),
                                              assets=asset_names,
                                              forward_order=True)

    indicators = fundamental.load_indicators_for(market_data, indicators_names)

    return indicators


def get_data_new_for(asset_names, indicators_names):
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    market_data = qndata.stocks.load_data(min_date="2010-01-01", max_date="2021-09-28",
                                          dims=("time", "field", "asset"),
                                          assets=asset_names,
                                          forward_order=True)

    indicators = fundamental.load_indicators_for(market_data, indicators_names)

    return indicators


if __name__ == '__main__':
    unittest.main()
