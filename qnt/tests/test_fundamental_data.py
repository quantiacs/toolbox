import unittest
import pandas as pd

import json
import os

import pandas as pd
import xarray as xr
import numpy as np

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

    def test_assets_apple_new_years(self):
        name_indicator = 'assets'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Total assets" (us-gaap:Assets) of each 10-K
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(351002, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(352755, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(352583, indicator.loc['2023-11-03'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm
        self.assertEqual(364980, indicator.loc['2024-11-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm
        self.assertEqual(359241, indicator.loc['2025-10-31'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm
        self.assertEqual(404548, indicator.loc['2026-11-03'].max() / 1000000)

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

    def test_equity_dal_new_years(self):
        name_indicator = 'equity'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # DAL 10-K documents:
        # FY2021 accn 0000027904-22-000003 https://www.sec.gov/Archives/edgar/data/27904/000002790422000003/dal-20211231.htm
        # FY2022 accn 0000027904-23-000003 https://www.sec.gov/Archives/edgar/data/27904/000002790423000003/dal-20221231.htm
        # FY2023 accn 0000027904-24-000003 https://www.sec.gov/Archives/edgar/data/27904/000002790424000003/dal-20231231.htm
        # FY2024 accn 0000027904-25-000004 https://www.sec.gov/Archives/edgar/data/27904/000002790425000004/dal-20241231.htm
        # FY2025 accn 0000027904-26-000013 https://www.sec.gov/Archives/edgar/data/27904/000002790426000013/dal-20251231.htm
        # balance sheet "Total stockholders' equity" (us-gaap:StockholdersEquity)
        self.assertEqual(3887000000, indicator.loc['2022-02-11'].max())  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(11105000000, indicator.loc['2024-02-12'].max())  # 10-K FY2023
        self.assertEqual(15293000000, indicator.loc['2025-02-11'].max())  # 10-K FY2024
        self.assertEqual(20853000000, indicator.loc['2026-02-11'].max())  # 10-K FY2025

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

    def test_net_income_dal_new_years(self):
        name_indicator = 'net_income'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # statement of operations "Net Income/(Loss)" / "Net Income" for the year (us-gaap:NetIncomeLoss)
        self.assertEqual(280000000, indicator.loc['2022-02-11'].max())  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(4609000000, indicator.loc['2024-02-12'].max())  # 10-K FY2023
        self.assertEqual(3457000000, indicator.loc['2025-02-11'].max())  # 10-K FY2024
        self.assertEqual(5005000000, indicator.loc['2026-02-11'].max())  # 10-K FY2025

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

    def test_ebitda_simple_dal_new_years(self):
        name_indicator = 'ebitda_simple'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Operating Income" (us-gaap:OperatingIncomeLoss)
        # + "Depreciation and amortization" (us-gaap:DepreciationDepletionAndAmortization), statement of operations
        self.assertEqual(1886 + 1998, indicator.loc['2022-02-11'].max() / 1000000)  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(5521 + 2341, indicator.loc['2024-02-12'].max() / 1000000)  # 10-K FY2023
        self.assertEqual(5995 + 2513, indicator.loc['2025-02-11'].max() / 1000000)  # 10-K FY2024
        self.assertEqual(5822 + 2443, indicator.loc['2026-02-11'].max() / 1000000)  # 10-K FY2025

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

    def test_net_debt_divide_by_ebitda_dal_new_years(self):
        name_indicator = 'net_debt_divide_by_ebitda'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # net debt (see test_net_debt_dal_new_years) / ebitda_simple (see test_ebitda_simple_dal_new_years)
        self.assertEqual(4, round(indicator.loc['2022-02-11'].max()))  # 15601 / 3884 = 4.017
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(2, round(indicator.loc['2024-02-12'].max()))  # 16186 / 7862 = 2.059
        self.assertEqual(2, round(indicator.loc['2025-02-11'].max()))  # 13125 / 8508 = 1.543
        self.assertEqual(1, round(indicator.loc['2026-02-11'].max()))  # 9802 / 8265 = 1.186

    def test_roe_dal(self):
        name_indicator = 'roe'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        self.assertEqual(4373000000 / 12287000000, indicator.loc['2017-02-13 '].max())

    def test_roe_dal_new_years(self):
        name_indicator = 'roe'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # net income / total stockholders' equity of the same 10-K
        self.assertEqual(280000000 / 3887000000, indicator.loc['2022-02-11'].max())
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(4609000000 / 11105000000, indicator.loc['2024-02-12'].max())
        self.assertEqual(3457000000 / 15293000000, indicator.loc['2025-02-11'].max())
        self.assertEqual(5005000000 / 20853000000, indicator.loc['2026-02-11'].max())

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

    def test_debt_dal_new_years(self):
        name_indicator = 'debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Current maturities of debt and finance leases" (us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent)
        # + noncurrent "Debt and finance leases" (us-gaap:LongTermDebtAndCapitalLeaseObligations)
        self.assertEqual(1782 + 25138, indicator.loc['2022-02-11'].max() / 1000000)  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(2983 + 17071, indicator.loc['2024-02-12'].max() / 1000000)  # 10-K FY2023
        self.assertEqual(2175 + 14019, indicator.loc['2025-02-11'].max() / 1000000)  # 10-K FY2024
        self.assertEqual(1605 + 12507, indicator.loc['2026-02-11'].max() / 1000000)  # 10-K FY2025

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

    def test_cash_and_cash_equivalents_dal_new_years(self):
        name_indicator = 'cash_and_cash_equivalents'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Cash and cash equivalents" (us-gaap:CashAndCashEquivalentsAtCarryingValue)
        self.assertEqual(7933, indicator.loc['2022-02-11'].max() / 1000000)  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(2741, indicator.loc['2024-02-12'].max() / 1000000)  # 10-K FY2023
        self.assertEqual(3069, indicator.loc['2025-02-11'].max() / 1000000)  # 10-K FY2024
        self.assertEqual(4310, indicator.loc['2026-02-11'].max() / 1000000)  # 10-K FY2025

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

    def test_cash_and_cash_equivalents_full_dal_new_years(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Cash and cash equivalents" + "Short-term investments"; no other current securities lines on the balance sheet
        self.assertEqual(7933 + 3386, indicator.loc['2022-02-11'].max() / 1000000)  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(2741 + 1127, indicator.loc['2024-02-12'].max() / 1000000)  # 10-K FY2023
        self.assertEqual(3069 + 0, indicator.loc['2025-02-11'].max() / 1000000)  # 10-K FY2024, short-term "—"
        self.assertEqual(4310, indicator.loc['2026-02-11'].max() / 1000000)  # 10-K FY2025, no short-term line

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

    def test_short_term_investments_dal_new_years(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Short-term investments" (us-gaap:ShortTermInvestments)
        self.assertEqual(3386, indicator.loc['2022-02-11'].max() / 1000000)  # 10-K FY2021
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(1127, indicator.loc['2024-02-12'].max() / 1000000)  # 10-K FY2023
        # 10-K FY2024: printed "—", tag ShortTermInvestments with format ixt:fixed-zero
        self.assertEqual(0, indicator.loc['2025-02-11'].max() / 1000000)
        # 10-K FY2025: no "Short-term investments" line and no ShortTermInvestments tag
        # (same case as test_short_term_investments_special_case_dal)
        self.assertEqual(0, indicator.loc['2026-02-11'].max() / 1000000)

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

    def test_cash_and_cash_equivalents_full_special_case_dal(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (accn 0000027904-20-000004): CashAndCashEquivalentsAtCarryingValue 2882 + short-term investments 0
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000004/dal-20191231.htm
        self.assertEqual(2882, indicator.loc['2020-02-13'].max() / 1000000)

    def test_short_term_investments_dal_2019_quarters(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q 2019: no "Short-term investments" line and no ShortTermInvestments tag
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000005/dal331201910q.htm
        self.assertEqual(0, indicator.loc['2019-04-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000008/dal630201910q.htm
        self.assertEqual(0, indicator.loc['2019-07-11'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000012/dal930201910q.htm
        self.assertEqual(0, indicator.loc['2019-10-10'].max() / 1000000)
        # 10-Q filed 2020-07-15: "Short-term investments" 4302
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000010/dal-20200630.htm
        self.assertEqual(4302, indicator.loc['2020-07-15'].max() / 1000000)

    def test_short_term_investments_dal_quarters_new_years(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q filed 2025-04-09 ... 2026-10-09: no "Short-term investments" line
        # and no ShortTermInvestments tag (same case as test_short_term_investments_dal_2019_quarters)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000007/dal-20250331.htm
        self.assertEqual(0, indicator.loc['2025-04-09'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000012/dal-20250630.htm
        self.assertEqual(0, indicator.loc['2025-07-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000020/dal-20250930.htm
        self.assertEqual(0, indicator.loc['2025-10-09'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000022/dal-20260331.htm
        self.assertEqual(0, indicator.loc['2026-04-08'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000031/dal-20260630.htm
        self.assertEqual(0, indicator.loc['2026-07-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000038/dal-20260930.htm
        self.assertEqual(0, indicator.loc['2026-10-09'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_dal_2019_quarters(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q: "Cash and cash equivalents", no "Short-term investments" line in 2019
        # https://www.sec.gov/Archives/edgar/data/27904/000002790418000020/dal930201810q.htm
        self.assertEqual(1380 + 478, indicator.loc['2018-10-11'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000005/dal331201910q.htm
        self.assertEqual(1910, indicator.loc['2019-04-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000008/dal630201910q.htm
        self.assertEqual(2009, indicator.loc['2019-07-11'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790419000012/dal930201910q.htm
        self.assertEqual(1899, indicator.loc['2019-10-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000007/dal-20200331.htm
        self.assertEqual(5967, indicator.loc['2020-04-22'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790420000010/dal-20200630.htm
        self.assertEqual(11366 + 4302, indicator.loc['2020-07-15'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_dal_quarters_new_years(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q: "Cash and cash equivalents" (us-gaap:CashAndCashEquivalentsAtCarryingValue),
        # no "Short-term investments" line
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000007/dal-20250331.htm
        self.assertEqual(3711, indicator.loc['2025-04-09'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000012/dal-20250630.htm
        self.assertEqual(3331, indicator.loc['2025-07-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790425000020/dal-20250930.htm
        self.assertEqual(3791, indicator.loc['2025-10-09'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000022/dal-20260331.htm
        self.assertEqual(5053, indicator.loc['2026-04-08'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000031/dal-20260630.htm
        self.assertEqual(4665, indicator.loc['2026-07-10'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/27904/000002790426000038/dal-20260930.htm
        self.assertEqual(3787, indicator.loc['2026-10-09'].max() / 1000000)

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

    def test_net_debt_dal_new_years(self):
        name_indicator = 'net_debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # debt (current + noncurrent debt and finance leases) - (cash and cash equivalents + short-term investments)
        self.assertEqual(25138 + 1782 - (7933 + 3386), indicator.loc['2022-02-11'].max() / 1000000)  # 15601
        # 2023-02-10 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(17071 + 2983 - (2741 + 1127), indicator.loc['2024-02-12'].max() / 1000000)  # 16186
        self.assertEqual(14019 + 2175 - (3069 + 0), indicator.loc['2025-02-11'].max() / 1000000)  # 13125
        self.assertEqual(12507 + 1605 - 4310, indicator.loc['2026-02-11'].max() / 1000000)  # 9802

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
        # 10-K FY2020 (accn 0000320193-20-000096): CommercialPaper 4996 + LongTermDebtCurrent 8773
        # + LongTermDebtNoncurrent 98667 + FinanceLeaseLiabilityCurrent 24 + FinanceLeaseLiabilityNoncurrent 637;
        # operating leases (OperatingLeaseLiabilityCurrent 1436, Noncurrent 7745) are not debt
        self.assertEqual(4996 + 8773 + 98667 + 24 + 637, indicator.loc['2020-10-30'].max() / 1000000)  # 113097

    def test_debt_apple_new_years(self):
        name_indicator = 'debt'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # same composition as test_debt_apple FY2020: balance sheet "Commercial paper" (CommercialPaper)
        # + current "Term debt" (LongTermDebtCurrent) + non-current "Term debt" (LongTermDebtNoncurrent)
        # + lease note: finance leases current/non-current (FinanceLeaseLiabilityCurrent/Noncurrent);
        # operating leases (OperatingLeaseLiabilityCurrent/Noncurrent) are not debt
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(6000 + 9613 + 109106 + 79 + 769, indicator.loc['2021-10-29'].max() / 1000000)  # 125567
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(9982 + 11128 + 98959 + 129 + 812, indicator.loc['2022-10-28'].max() / 1000000)  # 121010
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(5985 + 9822 + 95281 + 165 + 859, indicator.loc['2023-11-03'].max() / 1000000)  # 112112
        # https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm
        self.assertEqual(9967 + 10912 + 85750 + 144 + 752, indicator.loc['2024-11-01'].max() / 1000000)  # 107525
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm
        self.assertEqual(7979 + 12350 + 78328 + 538 + 692, indicator.loc['2025-10-31'].max() / 1000000)  # 99887
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm
        self.assertEqual(1997 + 9906 + 68208 + 700 + 756, indicator.loc['2026-11-03'].max() / 1000000)  # 81567

    def test_debt_hsic(self):
        name_indicator = 'debt'
        name_asset = 'NAS:HSIC'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2019 (sec.gov accn 0001000228-20-000018): LongTermDebtAndCapitalLeaseObligationsCurrent 109.849
        # + LongTermDebtAndCapitalLeaseObligations 622.908 + ShortTermBorrowings 23.975
        self.assertEqual(756.732, indicator.loc['2020-02-20'].max() / 1000000)

    def test_debt_hsic_new_years(self):
        name_indicator = 'debt'
        name_asset = 'NAS:HSIC'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Current maturities of long-term debt" (us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent)
        # + "Long-term debt" (us-gaap:LongTermDebtAndCapitalLeaseObligations)
        # + "Bank credit lines" (us-gaap:ShortTermBorrowings)
        # 10-K FY2021 (accn 0001000228-22-000016), in thousands: 10,640 + 811,346 + 50,530
        # https://www.sec.gov/Archives/edgar/data/1000228/000100022822000016/hsicform10k20211225.htm
        self.assertEqual(872.516, indicator.loc['2022-02-15'].max() / 1000000)
        # 10-K FY2022 (accn 0001000228-23-000011), in millions: 6 + 1,040 + 103
        # https://www.sec.gov/Archives/edgar/data/1000228/000100022823000011/hsic-20221231.htm
        self.assertEqual(6 + 1040 + 103, indicator.loc['2023-02-21'].max() / 1000000)
        # 10-K FY2023 (accn 0001000228-24-000011), in millions: 150 + 1,937 + 264
        # https://www.sec.gov/Archives/edgar/data/1000228/000100022824000011/form10k20231230.htm
        self.assertEqual(150 + 1937 + 264, indicator.loc['2024-02-28'].max() / 1000000)
        # 10-K FY2024 (accn 0001000228-25-000014), in millions: 56 + 1,830 + 650
        # https://www.sec.gov/Archives/edgar/data/1000228/000100022825000014/hsic-20241228.htm
        self.assertEqual(56 + 1830 + 650, indicator.loc['2025-02-25'].max() / 1000000)
        # 10-K FY2025 (accn 0001000228-26-000013), in millions: 33 + 2,310 + 764
        # https://www.sec.gov/Archives/edgar/data/1000228/000100022826000013/hsic-20251227.htm
        self.assertEqual(33 + 2310 + 764, indicator.loc['2026-02-24'].max() / 1000000)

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

    def test_cash_and_cash_equivalents_full_apple_new_years(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Cash and cash equivalents" (CashAndCashEquivalentsAtCarryingValue)
        # + current "Marketable securities" (MarketableSecuritiesCurrent)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(34940 + 27699, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(23646 + 24658, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(29965 + 31590, indicator.loc['2023-11-03'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm
        self.assertEqual(29943 + 35228, indicator.loc['2024-11-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm
        self.assertEqual(35934 + 18763, indicator.loc['2025-10-31'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm
        self.assertEqual(36305 + 20417, indicator.loc['2026-11-03'].max() / 1000000)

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

    def test_cash_and_cash_equivalents_full_apple_2019_quarters(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q: "Cash and cash equivalents" (CashAndCashEquivalentsAtCarryingValue)
        # + current "Marketable securities" (MarketableSecuritiesCurrent)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019319000010/a10-qq1201912292018.htm
        self.assertEqual(44771 + 41656, indicator.loc['2019-01-30'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019319000066/a10-qq220193302019.htm
        self.assertEqual(37988 + 42104, indicator.loc['2019-05-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019319000076/a10-qq320196292019.htm
        self.assertEqual(50530 + 44084, indicator.loc['2019-07-31'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_apple_quarters_new_years(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets of the 10-Q: "Cash and cash equivalents" (CashAndCashEquivalentsAtCarryingValue)
        # + current "Marketable securities" (MarketableSecuritiesCurrent)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000008/aapl-20241228.htm
        self.assertEqual(30299 + 23476, indicator.loc['2025-01-31'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000057/aapl-20250329.htm
        self.assertEqual(28162 + 20336, indicator.loc['2025-05-02'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000073/aapl-20250628.htm
        self.assertEqual(36269 + 19103, indicator.loc['2025-08-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000006/aapl-20251227.htm
        self.assertEqual(45317 + 21590, indicator.loc['2026-01-30'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000013/aapl-20260328.htm
        self.assertEqual(45572 + 22935, indicator.loc['2026-05-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000020/aapl-20260627.htm
        self.assertEqual(39544 + 22855, indicator.loc['2026-07-31'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_apple_2010(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets: "Cash and cash equivalents" (CashAndCashEquivalentsAtCarryingValue)
        # + "Short-term marketable securities" (AvailableForSaleSecuritiesDebtSecuritiesCurrent in these four filings)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312510162840/d10q.htm
        self.assertEqual(9705 + 14583, indicator.loc['2010-07-21'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312510238044/d10k.htm
        self.assertEqual(11261 + 14359, indicator.loc['2010-10-27'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312511010144/d10q.htm
        self.assertEqual(10734 + 16243, indicator.loc['2011-01-19'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312511104388/d10q.htm
        self.assertEqual(15978 + 13256, indicator.loc['2011-04-21'].max() / 1000000)

    def test_cash_and_cash_equivalents_full_apple_2011(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NAS:AAPL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheets: "Cash and cash equivalents" + "Short-term marketable securities"
        # (AvailableForSaleSecuritiesCurrent)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312510088957/d10q.htm
        self.assertEqual(10018 + 13137, indicator.loc['2010-04-21'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312511192493/d10q.htm
        self.assertEqual(12091 + 16304, indicator.loc['2011-07-20'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000119312511282113/d220209d10k.htm
        self.assertEqual(9815 + 16137, indicator.loc['2011-10-26'].max() / 1000000)

    def test_total_revenue_wmt(self):
        name_indicator = 'total_revenue'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # annual "Total revenues" of the 10-K FY2017 (accn 0000104169-17-000021)
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        self.assertEqual(485873, indicator.loc['2017-03-31 '].max() / 1000000)

    def test_total_revenue_wmt_new_years(self):
        indicators = get_spx_data_new_for(["NAS:WMT"], ["total_revenue"], max_date="2026-11-20")
        indicator = indicators.sel(field="total_revenue").to_pandas()
        print_normed(indicator, "NAS:WMT")

        # "Total revenues" of the Consolidated Statements of Income (us-gaap:Revenues), 10-K sec.gov CIK 104169
        # https://www.sec.gov/Archives/edgar/data/104169/000010416922000012/wmt-20220131.htm  FY2022
        self.assertEqual(572754, indicator.loc["2022-03-18"].max() / 1000000)
        # 2023-03-17 (10-K FY2023): see test_fundamental_data_failing.py
        # https://www.sec.gov/Archives/edgar/data/104169/000010416924000056/wmt-20240131.htm  FY2024
        self.assertEqual(648125, indicator.loc["2024-03-15"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/104169/000010416925000021/wmt-20250131.htm  FY2025
        self.assertEqual(680985, indicator.loc["2025-03-14"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/104169/000010416926000055/wmt-20260131.htm  FY2026
        self.assertEqual(713163, indicator.loc["2026-03-13"].max() / 1000000)

    # test_depreciation_and_amortization_microsoft, test_depreciation_and_amortization_microsoft_new_years:
    # see test_fundamental_data_failing.py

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

    def test_operating_income_apple_new_years(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # income statement "Operating income" (OperatingIncomeLoss), fiscal year of each 10-K
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(108949, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(119437, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(114301, indicator.loc['2023-11-03'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm
        self.assertEqual(123216, indicator.loc['2024-11-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm
        self.assertEqual(133050, indicator.loc['2025-10-31'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm
        self.assertEqual(158063, indicator.loc['2026-11-03'].max() / 1000000)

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

    def test_depreciation_and_amortization_apple_new_years(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # cash flow statement "Depreciation and amortization" (DepreciationDepletionAndAmortization), fiscal year
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(11284, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(11104, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(11519, indicator.loc['2023-11-03'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019324000123/aapl-20240928.htm
        self.assertEqual(11445, indicator.loc['2024-11-01'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019325000079/aapl-20250927.htm
        self.assertEqual(11698, indicator.loc['2025-10-31'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019326000026/aapl-20260926.htm
        self.assertEqual(13423, indicator.loc['2026-11-03'].max() / 1000000)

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

    def test_interest_expense_apple_new_years(self):
        name_indicator = 'interest_expense'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # note "Other Income/(Expense), Net": "Interest expense" (InterestExpense), fiscal year
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(2645, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(2931, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(3933, indicator.loc['2023-11-03'].max() / 1000000)
        # 10-K FY2024, FY2025, FY2026 (filed 2024-11-01, 2025-10-31, 2026-11-03): no "Interest expense" line,
        # no InterestExpense tag; expectation not set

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

    def test_ebitda_use_operating_income_apple_new_years(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NAS:AAPL'
        indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # as in the sample (FY2020 81020 = 66288 + 11056 + 803 + 2873): "Operating income" (OperatingIncomeLoss)
        # + "Depreciation and amortization" (DepreciationDepletionAndAmortization)
        # + "Other income/(expense), net" (NonoperatingIncomeExpense) + "Interest expense" (InterestExpense)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019321000105/aapl-20210925.htm
        self.assertEqual(108949 + 11284 + 258 + 2645, indicator.loc['2021-10-29'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019322000108/aapl-20220924.htm
        self.assertEqual(119437 + 11104 - 334 + 2931, indicator.loc['2022-10-28'].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/320193/000032019323000106/aapl-20230930.htm
        self.assertEqual(114301 + 11519 - 565 + 3933, indicator.loc['2023-11-03'].max() / 1000000)
        # 10-K FY2024-FY2026: no "Interest expense" line -> two readings, expectation not set;
        #   without interest: 2024-11-01 123216 + 11445 + 269 = 134930; 2025-10-31 133050 + 11698 - 321 = 144427;
        #   2026-11-03 158063 + 13423 + 1174 = 172660

    def test_operating_income_amazon(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # https://www.stock-analysis-on.net/NAS/Company/Apple-Inc/Valuation/EV-to-EBITDA
        self.assertEqual(2233, indicator.loc['2016-01-29'].max() / 1000000)
        self.assertEqual(4186, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(4106, indicator.loc['2018-02-02'].max() / 1000000)
        self.assertEqual(12421, indicator.loc['2019-02-01'].max() / 1000000)
        self.assertEqual(14541, indicator.loc['2020-01-31'].max() / 1000000)
        self.assertEqual(22899, indicator.loc['2021-02-03'].max() / 1000000)
        self.assertEqual(27775, indicator.loc['2021-04-30'].max() / 1000000)

    def test_operating_income_amazon_new_years(self):
        indicators = get_spx_data_new_for(["NAS:AMZN"], ["operating_income"], max_date="2026-11-20")
        indicator = indicators.sel(field="operating_income").to_pandas()
        print_normed(indicator, "NAS:AMZN")

        # "Operating income" of the Consolidated Statements of Operations (OperatingIncomeLoss), sec.gov CIK 1018724
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872422000005/amzn-20211231.htm
        self.assertEqual(24879, indicator.loc["2022-02-04"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872423000004/amzn-20221231.htm
        self.assertEqual(12248, indicator.loc["2023-02-03"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872424000008/amzn-20231231.htm
        self.assertEqual(36852, indicator.loc["2024-02-02"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm
        self.assertEqual(68593, indicator.loc["2025-02-07"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm
        self.assertEqual(79975, indicator.loc["2026-02-06"].max() / 1000000)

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

    def test_depreciation_and_amortization_amazon_new_years(self):
        indicators = get_spx_data_new_for(["NAS:AMZN"], ["depreciation_and_amortization"], max_date="2026-11-20")
        indicator = indicators.sel(field="depreciation_and_amortization").to_pandas()
        print_normed(indicator, "NAS:AMZN")

        # cash flows "Depreciation and amortization of property and equipment and capitalized content costs,
        # operating lease assets, and other" (DepreciationDepletionAndAmortization), current-year column of the 10-K
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872422000005/amzn-20211231.htm
        self.assertEqual(34296, indicator.loc["2022-02-04"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872423000004/amzn-20221231.htm
        self.assertEqual(41921, indicator.loc["2023-02-03"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872424000008/amzn-20231231.htm
        self.assertEqual(48663, indicator.loc["2024-02-02"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm
        self.assertEqual(52795, indicator.loc["2025-02-07"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm
        self.assertEqual(65756, indicator.loc["2026-02-06"].max() / 1000000)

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

        # 10-K FY2018, FY2019: OperatingIncomeLoss + DepreciationDepletionAndAmortization + NonoperatingIncomeExpense
        # + InterestExpense: 12421 + 15341 - 1160 + 1417, 14541 + 21789 - 565 + 1600
        # (stock-analysis-on.net gives 28020 and 37364)
        self.assertEqual(28019, indicator.loc['2019-02-01'].max() / 1000000)  # bt provide value = 26416
        self.assertEqual(37365, indicator.loc['2020-01-31'].max() / 1000000)
        self.assertEqual(51076, indicator.loc['2021-02-03'].max() / 1000000)

        self.assertEqual(60104, indicator.loc['2021-04-30'].max() / 1000000)

        # the last report by the date is the 10-K FY2020 (accn 0001018724-21-000004): OperatingIncomeLoss 22899
        # + DepreciationDepletionAndAmortization 25251 + NonoperatingIncomeExpense 1279 + InterestExpense 1647
        self.assertEqual(22899 + 25251 + 1279 + 1647, indicator.loc['2021-04-29'].max() / 1000000)

    def test_ebitda_use_operating_income_amazon_new_years(self):
        indicators = get_spx_data_new_for(["NAS:AMZN"], ["ebitda_use_operating_income"], max_date="2026-11-20")
        indicator = indicators.sel(field="ebitda_use_operating_income").to_pandas()
        print_normed(indicator, "NAS:AMZN")

        # "Operating income" + D&A (cash flows) + "Total non-operating income (expense)" (NonoperatingIncomeExpense)
        # + "Interest expense" (as a positive number), as in the sample's 2021-04-29 check
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872422000005/amzn-20211231.htm  InterestExpense
        self.assertEqual(24879 + 34296 + 13272 + 1809, indicator.loc["2022-02-04"].max() / 1000000)  # 74256
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872423000004/amzn-20221231.htm  InterestExpense
        self.assertEqual(12248 + 41921 - 18184 + 2367, indicator.loc["2023-02-03"].max() / 1000000)  # 38352
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872424000008/amzn-20231231.htm  InterestExpense
        self.assertEqual(36852 + 48663 + 705 + 3182, indicator.loc["2024-02-02"].max() / 1000000)  # 89402
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm
        # interest expense tagged InterestExpenseNonoperating (not InterestExpense) in this filing
        self.assertEqual(68593 + 52795 + 21 + 2406, indicator.loc["2025-02-07"].max() / 1000000)  # 123815
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm
        # interest expense tagged InterestExpenseNonoperating; label "Total non-operating income"
        self.assertEqual(79975 + 65756 + 17336 + 2274, indicator.loc["2026-02-06"].max() / 1000000)  # 165341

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

    def test_ebitda_use_income_before_taxes_fb_new_years(self):
        indicators = get_data_new_for(["NASDAQ:FB"], ["ebitda_use_income_before_taxes"], max_date="2026-11-20")
        indicator = indicators.sel(field="ebitda_use_income_before_taxes").to_pandas()
        print_normed(indicator, "NASDAQ:FB")

        # "Income before provision for income taxes" + "Interest expense" + "Depreciation and amortization" (cash flows)
        # of the 10-K filed on the date (sec.gov CIK 1326801)
        # FY2021 and FY2022: no "Interest expense" line in the 10-K (as the sample's FY2020 case)
        # https://www.sec.gov/Archives/edgar/data/1326801/000132680122000018/fb-20211231.htm
        self.assertEqual(47284 + 7967, indicator.loc["2022-02-03"].max() / 1000000)  # 55251
        # https://www.sec.gov/Archives/edgar/data/1326801/000132680123000013/meta-20221231.htm
        self.assertEqual(28819 + 8686, indicator.loc["2023-02-02"].max() / 1000000)  # 37505
        # https://www.sec.gov/Archives/edgar/data/1326801/000132680124000012/meta-20231231.htm  InterestExpense
        self.assertEqual(47428 + 446 + 11178, indicator.loc["2024-02-02"].max() / 1000000)  # 59052
        # https://www.sec.gov/Archives/edgar/data/1326801/000132680125000017/meta-20241231.htm  InterestExpenseNonoperating
        self.assertEqual(70663 + 715 + 15498, indicator.loc["2025-01-30"].max() / 1000000)  # 86876
        # https://www.sec.gov/Archives/edgar/data/1326801/000162828026003942/meta-20251231.htm  InterestExpenseNonoperating
        self.assertEqual(85932 + 1165 + 18616, indicator.loc["2026-01-29"].max() / 1000000)  # 105713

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

    def test_ebitda_use_income_before_taxes_wmt_new_years(self):
        indicators = get_spx_data_new_for(["NAS:WMT"], ["ebitda_use_income_before_taxes"], max_date="2026-11-20")
        indicator = indicators.sel(field="ebitda_use_income_before_taxes").to_pandas()
        print_normed(indicator, "NAS:WMT")

        # "Income before income taxes" + "Depreciation and amortization" (cash flows) + interest "Debt"
        # + interest "Finance lease" of the 10-K filed on the date (sec.gov CIK 104169); tags:
        # IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest,
        # DepreciationAmortizationAndAccretionNet, InterestExpenseDebt, wmt:FinanceLeaseAndFinancingObligationInterestExpense
        # https://www.sec.gov/Archives/edgar/data/104169/000010416922000012/wmt-20220131.htm
        self.assertEqual(18696 + 10658 + 1674 + 320, indicator.loc["2022-03-18"].max() / 1000000)  # 31348
        # 2023-03-17 (10-K FY2023): see test_fundamental_data_failing.py
        # https://www.sec.gov/Archives/edgar/data/104169/000010416924000056/wmt-20240131.htm
        self.assertEqual(21848 + 11853 + 2259 + 424, indicator.loc["2024-03-15"].max() / 1000000)  # 36384
        # https://www.sec.gov/Archives/edgar/data/104169/000010416925000021/wmt-20250131.htm
        self.assertEqual(26309 + 12973 + 2249 + 479, indicator.loc["2025-03-14"].max() / 1000000)  # 42010
        # https://www.sec.gov/Archives/edgar/data/104169/000010416926000055/wmt-20260131.htm
        self.assertEqual(29469 + 14203 + 2318 + 481, indicator.loc["2026-03-13"].max() / 1000000)  # 46471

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

    def test_operating_income_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['operating_income'], max_date="2026-11-20")
        indicator = indicators.sel(field='operating_income').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Operating income" of the consolidated statements of operations (us-gaap:OperatingIncomeLoss)
        # of the 10-K filed on the date (Visa, CIK 1403161):
        #   FY2021 accn 0001403161-21-000060 https://www.sec.gov/Archives/edgar/data/1403161/000140316121000060/v-20210930.htm
        #   FY2022 accn 0001403161-22-000081 https://www.sec.gov/Archives/edgar/data/1403161/000140316122000081/v-20220930.htm
        #   FY2023 accn 0001403161-23-000099 https://www.sec.gov/Archives/edgar/data/1403161/000140316123000099/v-20230930.htm
        #   FY2024 accn 0001403161-24-000058 https://www.sec.gov/Archives/edgar/data/1403161/000140316124000058/v-20240930.htm
        #   FY2025 accn 0001403161-25-000089 https://www.sec.gov/Archives/edgar/data/1403161/000140316125000089/v-20250930.htm
        #   FY2026 accn 0001403161-26-000134 https://www.sec.gov/Archives/edgar/data/1403161/000140316126000134/v-20260930.htm
        self.assertEqual(15804, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(21000, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(23595, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(23994, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(28110, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_depreciation_and_amortization_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['depreciation_and_amortization'], max_date="2026-11-20")
        indicator = indicators.sel(field='depreciation_and_amortization').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Depreciation and amortization" of the statements of operations (us-gaap:DepreciationAndAmortization;
        # the cash-flow line has the same numbers) of the 10-K filed on the date
        self.assertEqual(804, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(943, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(1034, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(1220, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(1403, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_income_before_income_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_income_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='income_before_income_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the statements of operations and "Total income before (income) taxes"
        # of the income-tax note (both us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItems
        # NoncontrollingInterest) of the 10-K filed on the date
        self.assertEqual(16063, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(21037, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(23916, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(24194, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(28093, indicator.loc['2026-11-05'].max() / 1000000)

    def test_income_before_income_taxes_visa_2016(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_income_taxes'])
        indicator = indicators.sel(field='income_before_income_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the 10-K filed on the date (sec.gov, CIK 1403161):
        # accn 0001403161-16-000058 (company tag v:..., no us-gaap tag)
        # https://www.sec.gov/Archives/edgar/data/1403161/000140316116000058/v093016.htm
        self.assertEqual(8012, indicator.loc['2016-11-15'].max() / 1000000)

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

    def test_ebitda_use_operating_income_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['ebitda_use_operating_income'], max_date="2026-11-20")
        indicator = indicators.sel(field='ebitda_use_operating_income').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" + "Depreciation and amortization" + interest expense (row "Interest expense,
        # net" FY2021 / "Interest expense" FY2022+, with the opposite sign) of the 10-K filed on the date:
        # 16063 + 804 + 513 (FY2021), 18136 + 861 + 538 (FY2022), 21037 + 943 + 644 (FY2023),
        # 23916 + 1034 + 641 (FY2024), 24194 + 1220 + 589 (FY2025), 28093 + 1403 + 758 (FY2026)
        # FY2024+: the interest row is tagged us-gaap:InterestExpenseNonoperating, not InterestIncomeExpenseNet
        self.assertEqual(17380, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(22624, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(25591, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(26003, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(30254, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_ebitda_use_income_before_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['ebitda_use_income_before_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='ebitda_use_income_before_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # same sums as in test_ebitda_use_operating_income_visa_new_years:
        # 16063 + 804 + 513, 18136 + 861 + 538, 21037 + 943 + 644, 23916 + 1034 + 641, 24194 + 1220 + 589,
        # 28093 + 1403 + 758; FY2024+ interest row tagged us-gaap:InterestExpenseNonoperating
        # (reading without the interest term for FY2024+: 24950, 25414, 29496)
        self.assertEqual(17380, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(22624, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(25591, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(26003, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(30254, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_income_before_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='income_before_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the statements of operations of the 10-K filed on the date
        # ("Net income" + "Income tax provision" gives the same numbers in every report)
        self.assertEqual(16063, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(21037, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(23916, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(24194, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(28093, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_operating_income_nvidia_new_years(self):
        indicators = get_spx_data_new_for(['NAS:NVDA'], ['operating_income'], max_date="2026-11-20")
        indicator = indicators.sel(field='operating_income').to_pandas()
        print_normed(indicator, 'NAS:NVDA')

        # "Income from operations" (FY2022, FY2023) / "Operating income" (FY2024+), us-gaap:OperatingIncomeLoss,
        # of the 10-K filed on the date (NVIDIA, CIK 1045810):
        #   FY2022 accn 0001045810-22-000036 https://www.sec.gov/Archives/edgar/data/1045810/000104581022000036/nvda-20220130.htm
        #   FY2023 accn 0001045810-23-000017 https://www.sec.gov/Archives/edgar/data/1045810/000104581023000017/nvda-20230129.htm
        #   FY2024 accn 0001045810-24-000029 https://www.sec.gov/Archives/edgar/data/1045810/000104581024000029/nvda-20240128.htm
        #   FY2025 accn 0001045810-25-000023 https://www.sec.gov/Archives/edgar/data/1045810/000104581025000023/nvda-20250126.htm
        #   FY2026 accn 0001045810-26-000021 https://www.sec.gov/Archives/edgar/data/1045810/000104581026000021/nvda-20260125.htm
        self.assertEqual(10041, indicator.loc['2022-03-18'].max() / 1000000)
        self.assertEqual(4224, indicator.loc['2023-02-24'].max() / 1000000)
        self.assertEqual(32972, indicator.loc['2024-02-21'].max() / 1000000)
        self.assertEqual(81453, indicator.loc['2025-02-26'].max() / 1000000)
        self.assertEqual(130387, indicator.loc['2026-02-25'].max() / 1000000)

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

    def test_ebitda_nvidia_new_years(self):
        indicators = get_spx_data_new_for(["NAS:NVDA"], ["ebitda_use_operating_income"], max_date="2026-11-20")
        indicator = indicators.sel(field="ebitda_use_operating_income").to_pandas()
        print_normed(indicator, "NAS:NVDA")

        # "Income before income tax" + "Interest expense" + "Depreciation and amortization" (cash-flow statement)
        # of the 10-K filed on the date: 9941 + 236 + 1174 (FY2022), 4181 + 262 + 1544 (FY2023),
        # 33818 + 257 + 1508 (FY2024), 84026 + 247 + 1864 (FY2025), 141450 + 259 + 2843 (FY2026)
        # FY2025+: "Interest expense" is tagged us-gaap:InterestExpenseNonoperating, not us-gaap:InterestExpense
        self.assertEqual(11351, indicator.loc["2022-03-18"].max() / 1000000)
        self.assertEqual(5987, indicator.loc["2023-02-24"].max() / 1000000)
        self.assertEqual(35583, indicator.loc["2024-02-21"].max() / 1000000)
        self.assertEqual(86137, indicator.loc["2025-02-26"].max() / 1000000)
        self.assertEqual(144552, indicator.loc["2026-02-25"].max() / 1000000)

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

    def test_interest_income_expense_net_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['interest_income_expense_net'], max_date="2026-11-20")
        indicator = indicators.sel(field='interest_income_expense_net').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Interest expense, net" (FY2021) / "Interest expense" (FY2022, FY2023), us-gaap:InterestIncomeExpenseNet
        self.assertEqual(-513, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(-644, indicator.loc['2023-11-15'].max() / 1000000)
        # FY2024+: row "Interest expense" is tagged us-gaap:InterestExpenseNonoperating (positive fact), the
        # 10-K has no InterestIncomeExpenseNet fact; values below = the printed row with its sign.
        # Other reading: the indicator (tag InterestIncomeExpenseNet) has no value in these reports
        self.assertEqual(-641, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(-589, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(-758, indicator.loc['2026-11-05'].max() / 1000000)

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

    def test_other_nonoperating_income_expense_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['other_nonoperating_income_expense'], max_date="2026-11-20")
        indicator = indicators.sel(field='other_nonoperating_income_expense').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Investment income and other" (FY2021) / "Investment income (expense) and other" (FY2022+),
        # us-gaap:OtherNonoperatingIncomeExpense, of the 10-K filed on the date
        self.assertEqual(772, indicator.loc['2021-11-18'].max() / 1000000)
        # 2022-11-16 (10-K FY2022): see test_fundamental_data_failing.py
        self.assertEqual(681, indicator.loc['2023-11-15'].max() / 1000000)
        self.assertEqual(962, indicator.loc['2024-11-13'].max() / 1000000)
        self.assertEqual(789, indicator.loc['2025-11-06'].max() / 1000000)
        self.assertEqual(741, indicator.loc['2026-11-05'].max() / 1000000)

    def test_nonoperating_income_expense_amazon(self):
        name_indicator = 'nonoperating_income_expense'
        name_asset = 'NAS:AMZN'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(-294, indicator.loc['2017-02-10'].max() / 1000000)
        self.assertEqual(-300, indicator.loc['2018-02-02'].max() / 1000000)
        self.assertEqual(-565, indicator.loc['2020-01-31'].max() / 1000000)

    def test_nonoperating_income_expense_amazon_new_years(self):
        indicators = get_spx_data_new_for(["NAS:AMZN"], ["nonoperating_income_expense"], max_date="2026-11-20")
        indicator = indicators.sel(field="nonoperating_income_expense").to_pandas()
        print_normed(indicator, "NAS:AMZN")

        # "Total non-operating income (expense)" (NonoperatingIncomeExpense); FY2025: "Total non-operating income"
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872422000005/amzn-20211231.htm
        self.assertEqual(13272, indicator.loc["2022-02-04"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872423000004/amzn-20221231.htm
        self.assertEqual(-18184, indicator.loc["2023-02-03"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872424000008/amzn-20231231.htm
        self.assertEqual(705, indicator.loc["2024-02-02"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872425000004/amzn-20241231.htm
        self.assertEqual(21, indicator.loc["2025-02-07"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/1018724/000101872426000004/amzn-20251231.htm
        self.assertEqual(17336, indicator.loc["2026-02-06"].max() / 1000000)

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


def get_spx_data_new_for(asset_names, indicators_names, max_date="2021-09-28"):
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    market_data = qndata.stocks.load_spx_data(min_date="2010-01-01", max_date=max_date,
                                              dims=("time", "field", "asset"),
                                              assets=asset_names,
                                              forward_order=True)

    indicators = fundamental.load_indicators_for(market_data, indicators_names)

    return indicators


def get_data_new_for(asset_names, indicators_names, max_date="2021-09-28"):
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    market_data = qndata.stocks.load_data(min_date="2010-01-01", max_date=max_date,
                                          dims=("time", "field", "asset"),
                                          assets=asset_names,
                                          forward_order=True)

    indicators = fundamental.load_indicators_for(market_data, indicators_names)

    return indicators


if __name__ == '__main__':
    unittest.main()
