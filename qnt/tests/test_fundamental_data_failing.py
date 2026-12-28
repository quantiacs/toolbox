import os
import unittest

import pandas as pd
import pytest

from qnt.tests.test_fundamental_data import (
    get_data_new_for,
    get_data_wmt,
    get_default_WMT_total_revenue,
    get_spx_data_new_for,
    print_normed,
)

os.environ["API_KEY"] = "default"

pd.set_option("display.max_rows", None)

# the server keeps split-adjusted prices rounded to a cent: the restored price is up to a cent off
PRICE_REL_TOLERANCE = 2e-4

# reports printed on EDGAR but missing from the server (sec.gov/facts): no code can pass these checks
NO_DAL_10K_2023_02_10 = ('no data on the server: the 10-K of 2023-02-10 (accn 0000027904-23-000003) and the 10-Q of '
                         '2022-07 to 2023-04 are missing, for CIK 27904 the report of 2022-04-13 is followed by '
                         '2023-07-13 (NYS:DAL, 2023-02-10)')
NO_V_10K_2022_11_16 = ('no data on the server: the 10-K of 2022-11-16 (accn 0001403161-22-000081) and the 10-Q of '
                       '2022-07 to 2023-04 are missing, for CIK 1403161 the report of 2022-04-28 is followed by '
                       '2023-07-26 (NYS:V, 2022-11-16)')
NO_WMT_10K_2023_03_17 = ('no data on the server: the 10-K of 2023-03-17 (accn 0000104169-23-000020) and the 10-Q of '
                         '2022-09 and 2022-12 are missing, for CIK 104169 the report of 2022-06-03 is followed by '
                         '2023-06-02 (NAS:WMT, 2023-03-17)')
NO_MSFT_DA_TAG = ('no data on the server: the report line is the company tag msft:DepreciationAmortizationAndOther, '
                  'the server does not return company (msft:) tags and no us-gaap tag equals the line '
                  '(NAS:MSFT, 2015-04-01 and 2022-07-28 to 2026-07-29)')


class TestFailingFundamentalData(unittest.TestCase):
    maxDiff = None

    def test_total_revenue_wmt_quarter(self):
        wmt_indicators = get_data_wmt()
        indicator = wmt_indicators.sel(field='total_revenue_qf').to_pandas()
        print_normed(indicator, ticker='NAS:WMT')

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf page 61
        # quarterly "Total revenues"
        self.assertEqual(114826, indicator.loc['2015-06-05'].max() / 1000000)  # q1 2016
        self.assertEqual(120229, indicator.loc['2015-09-09'].max() / 1000000)  # q2
        self.assertEqual(117408, indicator.loc['2015-12-02'].max() / 1000000)  # q3
        self.assertEqual(129667, indicator.loc['2016-03-30'].max() / 1000000)  # q4
        self.assertEqual(115904, indicator.loc['2016-06-03'].max() / 1000000)  # q1 2017
        self.assertEqual(120854, indicator.loc['2016-08-31'].max() / 1000000)  # q2
        self.assertEqual(118179, indicator.loc['2016-12-01'].max() / 1000000)  # q3
        self.assertEqual(118179, indicator.loc['2017-03-30'].max() / 1000000)  # q3
        self.assertEqual(130936, indicator.loc['2017-03-31'].max() / 1000000)  # q4

    def test_total_revenue_wmt_annual(self):
        wmt_indicators = get_data_wmt()
        indicator = wmt_indicators.sel(field='total_revenue_af').to_pandas()
        print_normed(indicator, ticker='NAS:WMT')

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 61
        # annual "Total revenues" (also page 38)
        self.assertEqual(482130, indicator.loc['2016-03-31'].max() / 1000000)
        self.assertEqual(482130, indicator.loc['2016-12-01'].max() / 1000000)
        self.assertEqual(482130, indicator.loc['2017-03-30'].max() / 1000000)

        self.assertEqual(485873, indicator.loc['2017-03-31'].max() / 1000000)
        self.assertEqual(485873, indicator.loc['2018-03-29'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 52
        self.assertEqual(523964, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021, sec.gov accn 0000104169-21-000033
        self.assertEqual(559151, indicator.loc['2021-03-19'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason='FileNotFoundError: data/fundamental_NYSE_WMT_total_revenue.nc is missing')
    def test_total_revenue_wmt_ltm(self):
        wmt_indicators = get_data_wmt()
        indicator = wmt_indicators.sel(field='total_revenue').to_pandas()
        print_normed(indicator, ticker='NAS:WMT')

        revenue = indicator.head(10).to_json(orient="table")
        NYSE_WMT_default = get_default_WMT_total_revenue().head(10).to_json(orient="table")
        # self.assertEqual(json.loads(NYSE_WMT_default), json.loads(revenue))
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 61
        self.assertEqual(482130, indicator.loc['2016-03-31'].max() / 1000000)
        self.assertEqual(484604, indicator.loc['2016-12-01'].max() / 1000000)  # 485873 - 130936 + 129667
        self.assertEqual(484604, indicator.loc['2017-03-30'].max() / 1000000)  # 485873 - 130936 + 129667
        self.assertEqual(485873, indicator.loc['2017-03-31'].max() / 1000000)

    def test_liabilities_wmt(self):
        name_indicator = 'liabilities'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Total assets" - "Total equity" of the last balance sheet filed by the date:
        # 10-Q / 10-K on sec.gov (CIK 104169); for 2017-03-31
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 40
        self.assertEqual(126382, indicator.loc['2017-03-30'].max() / 1000000)
        self.assertEqual(118290, indicator.loc['2017-03-31'].max() / 1000000)
        self.assertEqual(123604, indicator.loc['2017-06-02'].max() / 1000000)
        self.assertEqual(122520, indicator.loc['2017-08-31'].max() / 1000000)
        self.assertEqual(130508, indicator.loc['2017-12-01'].max() / 1000000)

        self.assertEqual(123700, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(139661, indicator.loc['2019-03-28'].max() / 1000000)

        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 54
        self.assertEqual(154943, indicator.loc['2020-03-31'].max() / 1000000)
        self.assertEqual(154943, indicator.loc['2020-03-31'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033), 10-Q Q1 FY2022 (accn 0000104169-21-000042)
        self.assertEqual(164965, indicator.loc['2021-03-31'].max() / 1000000)
        self.assertEqual(151989, indicator.loc['2021-06-04'].max() / 1000000)

    def test_cash_and_cash_equivalents_wmt(self):
        name_indicator = 'cash_and_cash_equivalents'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Cash and cash equivalents" of the last balance sheet filed by the date
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 40
        self.assertEqual(8705, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(6867, indicator.loc['2017-03-31 '].max() / 1000000)
        # 10-K FY2018, FY2019 on sec.gov (accn 0000104169-18-000028, 0000104169-19-000016)
        self.assertEqual(6756, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(7722, indicator.loc['2019-03-28'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 54
        self.assertEqual(9465, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(17741, indicator.loc['2021-03-19'].max() / 1000000)

        # 10-Q Q1-Q3 FY2021 (accn 0000104169-20-000020, -20-000042, -20-000076)
        self.assertEqual(14930, indicator.loc['2020-06-03'].max() / 1000000)
        self.assertEqual(16906, indicator.loc['2020-09-02'].max() / 1000000)
        self.assertEqual(14325, indicator.loc['2020-12-02'].max() / 1000000)

    def test_assets_wmt(self):
        name_indicator = 'assets'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator)

        # "Total assets" of the last balance sheet filed by the date
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 40
        self.assertEqual(199581, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(198825, indicator.loc['2017-03-31 '].max() / 1000000)
        # 10-K FY2018, FY2019 on sec.gov (accn 0000104169-18-000028, 0000104169-19-000016)
        self.assertEqual(204522, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(219295, indicator.loc['2019-03-28'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 54
        self.assertEqual(236495, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(252496, indicator.loc['2021-03-19'].max() / 1000000)

        # 10-Q Q1-Q3 FY2021 (accn 0000104169-20-000020, -20-000042, -20-000076)
        self.assertEqual(232892, indicator.loc['2020-06-03'].max() / 1000000)
        self.assertEqual(237382, indicator.loc['2020-09-02'].max() / 1000000)
        self.assertEqual(250863, indicator.loc['2020-12-02'].max() / 1000000)

    def test_equity_wmt(self):
        name_indicator = 'equity'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator)

        # "Total equity" (with noncontrolling interest) of the last balance sheet filed by the date
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 40
        self.assertEqual(83611, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(80535, indicator.loc['2017-03-31 '].max() / 1000000)
        # 10-K FY2018, FY2019 on sec.gov (accn 0000104169-18-000028, 0000104169-19-000016)
        self.assertEqual(80822, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(79634, indicator.loc['2019-03-28'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 54
        self.assertEqual(81552, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(87531, indicator.loc['2021-03-19'].max() / 1000000)

        # 10-Q Q1-Q3 FY2021 (accn 0000104169-20-000020, -20-000042, -20-000076)
        self.assertEqual(74110, indicator.loc['2020-06-03'].max() / 1000000)
        self.assertEqual(81197, indicator.loc['2020-09-02'].max() / 1000000)
        self.assertEqual(87504, indicator.loc['2020-12-02'].max() / 1000000)

    def test_income_before_taxes_wmt(self):
        name_indicator = 'income_before_taxes'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        # "Income from continuing operations before income taxes"
        self.assertEqual(24799, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(21638, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(20497, indicator.loc['2017-03-31 '].max() / 1000000)

    def test_net_income_wmt(self):
        name_indicator = 'net_income'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        # "Consolidated net income attributable to Walmart"
        self.assertEqual(16363, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(14694, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(13643, indicator.loc['2017-03-31 '].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(13510, indicator.loc['2021-03-19'].max() / 1000000)
        # LTM: FY2021 13510 + Q1 FY2022 2730 - Q1 FY2021 3990 (10-Q accn 0000104169-21-000042)
        self.assertEqual(12250, indicator.loc['2021-06-04'].max() / 1000000)

    def test_operating_income_wmt(self):
        name_indicator = 'operating_income'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        # "Operating income"
        self.assertEqual(27147, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(24105, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(22764, indicator.loc['2017-03-31 '].max() / 1000000)
        # 10-K FY2018, FY2019 (accn 0000104169-18-000028, 0000104169-19-000016)
        self.assertEqual(20437, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(21957, indicator.loc['2019-03-28'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 52
        self.assertEqual(20568, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(22548, indicator.loc['2021-03-19'].max() / 1000000)

        # LTM: 9M FY2021 17061 (10-Q accn 0000104169-20-000076) + FY2020 20568 - 9M FY2020 15246
        self.assertEqual(5322 + 5224 + 6059 + 5778, indicator.loc['2020-12-02'].max() / 1000000)
        # LTM: FY2021 22548 + Q1 FY2022 6909 - Q1 FY2021 5224 (10-Q accn 0000104169-21-000042)
        self.assertEqual(24233, indicator.loc['2021-06-04'].max() / 1000000)

    def test_interest_net_wmt(self):
        name_indicator = 'interest_net'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        # "Interest, net"
        self.assertEqual(2348, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(2467, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(2267, indicator.loc['2017-03-31 '].max() / 1000000)

    def test_depreciation_and_amortization_wmt(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Depreciation and amortization" (cash flow statement)
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 42
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf 35
        self.assertEqual(9173, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(9454, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(10080, indicator.loc['2017-03-31 '].max() / 1000000)
        self.assertEqual(10678, indicator.loc['2019-03-28 '].max() / 1000000)
        self.assertEqual(10987, indicator.loc['2020-03-20 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2021/ar/WMT_2021_AnnualReport.pdf 81
        self.assertEqual(11152, indicator.loc['2021-03-19'].max() / 1000000)

        # https://s2.q4cdn.com/056532643/files/doc_financials/2022/q1/Earnings-Release-(FY22-Q1).pdf
        # cash flow statement (8-K accn 0000104169-21-000037); LTM: FY2021 + Q1 FY2022 - Q1 FY2021
        self.assertEqual(11152 + 2661 - 2791, indicator.loc['2021-06-04 '].max() / 1000000)

    def test_income_interest_wmt(self):
        name_indicator = 'income_interest'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38
        # "Interest income"
        self.assertEqual(113, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(81, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(100, indicator.loc['2017-03-31 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 52
        self.assertEqual(152, indicator.loc['2018-04-02 '].max() / 1000000)
        self.assertEqual(217, indicator.loc['2019-03-28 '].max() / 1000000)
        self.assertEqual(189, indicator.loc['2020-03-20 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2021/ar/WMT_2021_AnnualReport.pdf page 56
        self.assertEqual(121, indicator.loc['2021-03-19 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2022/q1/Earnings-Release-(FY22-Q1).pdf page 5
        # LTM: FY2021 + Q1 FY2022 - Q1 FY2021
        self.assertEqual(121 + 30 - 43, indicator.loc['2021-06-04 '].max() / 1000000)

    def test_nonoperating_income_expense_wmt(self):
        name_indicator = 'nonoperating_income_expense'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Other (gains) and losses" with the opposite sign
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 52
        self.assertEqual(-8368, indicator.loc['2019-03-28 '].max() / 1000000)
        self.assertEqual(1958, indicator.loc['2020-03-20 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2021/ar/WMT_2021_AnnualReport.pdf page 56
        self.assertEqual(210, indicator.loc['2021-03-19 '].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2022/q1/Earnings-Release-(FY22-Q1).pdf page 5
        # LTM: FY2021 + Q1 FY2022 - Q1 FY2021
        self.assertEqual(210 + (-2529 - 721), indicator.loc['2021-06-04 '].max() / 1000000)

    def test_ebitda_use_operating_income_wmt(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Operating income" + "Depreciation and amortization" + "Interest income" - "Loss on extinguishment of debt"
        # - "Other (gains) and losses" (= income before taxes + D&A + interest expense on debt and leases)
        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 38, D&A page 42
        self.assertEqual(36433, indicator.loc['2015-04-01'].max() / 1000000)
        self.assertEqual(33640, indicator.loc['2016-03-30 '].max() / 1000000)
        self.assertEqual(32944, indicator.loc['2017-03-31 '].max() / 1000000)

        # 10-K FY2018, FY2019 (accn 0000104169-18-000028, 0000104169-19-000016)
        self.assertEqual(27982, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(24484, indicator.loc['2019-03-28'].max() / 1000000)
        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 52, D&A page 35
        self.assertEqual(33702, indicator.loc['2020-03-20'].max() / 1000000)
        # 10-K FY2021 (accn 0000104169-21-000033)
        self.assertEqual(34031, indicator.loc['2021-03-19'].max() / 1000000)

        # self.assertEqual(5322 + 5224 + 6059 + 5778, total_liabilities.T.loc['2020-12-02'].max() / 1000000)
        # LTM: 24233 + 11022 + 108 - 3040 (10-Q Q1 FY2022, accn 0000104169-21-000042)
        self.assertEqual(32323, indicator.loc['2021-06-04'].max() / 1000000)

    def test_shares_wmt(self):
        name_indicator = 'shares'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # shares of common stock outstanding on the cover page of the 10-K / 10-Q filed by the date:
        # accn 0000104169-17-000021, -18-000028, -19-000016, -20-000011, -21-000033, -21-000042
        self.assertEqual(3033.009079, indicator.loc['2017-03-31 '].max() / 1000000)

        self.assertEqual(2950.696818, indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(2869.684230, indicator.loc['2019-03-28'].max() / 1000000)
        self.assertEqual(2832.277220, indicator.loc['2020-03-20'].max() / 1000000)
        self.assertEqual(2817.071695, indicator.loc['2021-03-19'].max() / 1000000)

        self.assertEqual(2802.145927, indicator.loc['2021-06-04'].max() / 1000000)

    def test_market_capitalization_wmt(self):
        name_indicator = 'market_capitalization'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator)

        # shares on the cover page of the 10-K / 10-Q (see test_shares_wmt) x close price not adjusted for
        # the 2024 split: 3033009079 x 72.08, 2950696818 x 85.55, 2869684230 x 97.13, 2832277220 x 113.97,
        # 2817071695 x 131.74, 2802145927 x 141.85 (prices implied by the expectations, not checked against a quote)
        self.assertEqual(pytest.approx(218619, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max() / 1000000)

        self.assertEqual(pytest.approx(252432, rel=PRICE_REL_TOLERANCE), indicator.loc['2018-04-02'].max() / 1000000)
        self.assertEqual(pytest.approx(278732, rel=PRICE_REL_TOLERANCE), indicator.loc['2019-03-28'].max() / 1000000)
        self.assertEqual(pytest.approx(322795, rel=PRICE_REL_TOLERANCE), indicator.loc['2020-03-20'].max() / 1000000)
        self.assertEqual(pytest.approx(371121, rel=PRICE_REL_TOLERANCE), indicator.loc['2021-03-19'].max() / 1000000)

        self.assertEqual(pytest.approx(397484, rel=PRICE_REL_TOLERANCE), indicator.loc['2021-06-04'].max() / 1000000)

    def test_eps_wmt(self):
        name_indicator = 'eps'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # 10-K days: the annual "Diluted net income per common share attributable to Walmart" line of the 10-K
        # (FY2017 - http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf page 38).
        # It differs from the sum of the four quarterly lines (FY2017: 0.98 + 1.21 + 0.98 + 1.22 = 4.39).
        # 2021-06-04 (10-Q): sum of the last four quarters; the 10-K FY2021 has no Q4 line, Q4 is taken as
        # the annual 4.75 - nine months 5.48 = -0.73 (2.27 + 1.80 - 0.73 + 0.97 = 4.31)
        self.assertEqual(4.38, indicator.loc['2017-03-31 '].max())

        self.assertEqual(3.28, indicator.loc['2018-04-02'].max())
        self.assertEqual(2.26, indicator.loc['2019-03-28'].max())
        self.assertEqual(5.19, indicator.loc['2020-03-20'].max())
        self.assertEqual(4.75, indicator.loc['2021-03-19'].max())

        self.assertEqual(4.31, indicator.loc['2021-06-04'].max())

    def test_debt_wmt(self):
        name_indicator = 'debt'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # http://s2.q4cdn.com/056532643/files/doc_financials/2017/Annual/WMT_2017_AR-(1).pdf  page 40
        # "Short-term borrowings" + "Long-term debt due within one year" + "Capital lease and financing obligations
        # due within one year" + "Long-term debt" + "Long-term capital lease and financing obligations"
        self.assertEqual(1099 + 2256 + 565 + 36015 + 6003, indicator.loc['2017-03-31 '].max() / 1000000)

        # https://s2.q4cdn.com/056532643/files/doc_financials/2020/ar/Walmart_2020_Annual_Report.pdf page 54
        # https://www.sec.gov/cgi-bin/browse-edgar?filenum=001-06991&action=getcompany
        # 10-K FY2020 (accn 0000104169-20-000011): ShortTermBorrowings 575 + LongTermDebtCurrent 5362
        # + FinanceLeaseLiabilityCurrent 511 + LongTermDebtNoncurrent 43714 + FinanceLeaseLiabilityNoncurrent 4307;
        # operating lease obligations (OperatingLeaseLiabilityCurrent 1793, Noncurrent 16171) are not debt
        self.assertEqual(575 + 5362 + 511 + 43714 + 4307, indicator.loc['2020-03-20 '].max() / 1000000)  # 54469

    def test_ev_tesla(self):
        name_indicator = 'ev'
        name_asset = 'NAS:TSLA'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K FY2016 (sec.gov accn 0001564590-17-003118, filed 2017-03-01): 161670428 shares on the cover page
        # x close 250.02 (not adjusted for the 2020 and 2022 splits; restored from the server price 16.668 x 15,
        # not checked against a quote) + net debt of the balance sheet:
        # LongTermDebtAndCapitalLeaseObligationsCurrent 984.211 + LongTermDebtAndCapitalLeaseObligations 5860.049
        # - CashAndCashEquivalentsAtCarryingValue 3393.216
        self.assertAlmostEqual(43871.88440856, indicator.loc['2017-03-01 '].max() / 1000000)

    def test_net_debt_divide_by_ebitda_wmt(self):
        name_indicator = 'net_debt_divide_by_ebitda'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # net debt (test_net_debt_wmt) / ("Operating income" + "Depreciation and amortization"):
        # 39071 / (22764 + 10080) (annual report 2017 pages 38, 42);
        # 45004 / (20568 + 10987) (annual report 2020 pages 52, 35)
        self.assertEqual(1.1895932285957862, indicator.loc['2017-03-31 '].max())
        self.assertEqual(1.426208207890984, indicator.loc['2020-03-20 '].max())

    def test_net_debt_wmt(self):
        name_indicator = 'net_debt'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # debt (test_debt_wmt) - "Cash and cash equivalents": 45938 - 6867 (annual report 2017 page 40),
        # https://www.sec.gov/cgi-bin/browse-edgar?filenum=001-06991&action=getcompany
        # 54469 - 9465 (10-K FY2020, accn 0000104169-20-000011, CashAndCashEquivalentsAtCarryingValue)
        self.assertEqual(39071, indicator.loc['2017-03-31 '].max() / 1000000)
        self.assertEqual(54469 - 9465, indicator.loc['2020-03-20 '].max() / 1000000)  # 45004

    def test_ev_wmt(self):
        name_indicator = 'ev'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator)

        # market capitalization (test_market_capitalization_wmt) + net debt: 3033009079 x 72.08 + 39071 (10-K FY2017);
        # 2802145927 x 141.85 + 25598 (10-Q Q1 FY2022, accn 0000104169-21-000042, 2021-04-30: ShortTermBorrowings 362
        # + LongTermDebtCurrent 3500 + FinanceLeaseLiabilityCurrent 507 + LongTermDebtNoncurrent 40273
        # + FinanceLeaseLiabilityNoncurrent 3802 - CashAndCashEquivalentsAtCarryingValue 22846; operating leases
        # 1448 + 12930 are not debt)
        self.assertEqual(pytest.approx(257690.2944143203, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max() / 1000000)
        self.assertEqual(pytest.approx(423082.39974495, rel=PRICE_REL_TOLERANCE), indicator.loc['2021-06-04'].max() / 1000000)

    def test_ev_divide_by_ebitda_wmt(self):
        name_indicator = 'ev_divide_by_ebitda'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # EV (test_ev_wmt) / ("Operating income" + "Depreciation and amortization"), LTM:
        # 257690.29 / (22764 + 10080); 423082.40 / (24233 + 11022)
        self.assertEqual(pytest.approx(7.845886445448797, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max())
        self.assertEqual(pytest.approx(12.000635363634945, rel=PRICE_REL_TOLERANCE), indicator.loc['2021-06-04'].max())

    def test_p_divide_by_bv_wmt(self):
        name_indicator = 'p_divide_by_bv'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # market capitalization 218619.29 / "Total equity" 80535 (annual report 2017 page 40)
        self.assertEqual(pytest.approx(2.714587377094683, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max())

    def test_p_divide_by_s_wmt(self):
        name_indicator = 'p_divide_by_s'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # market capitalization 218619.29 / "Total revenues" 485873 (annual report 2017 page 38)
        self.assertEqual(pytest.approx(0.4499515190478176, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max())

    def test_ev_divide_by_s_wmt(self):
        name_indicator = 'ev_divide_by_s'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # EV 257690.29 / "Total revenues" 485873 (annual report 2017 page 38)
        self.assertEqual(pytest.approx(0.5303655367026369, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-03-31 '].max())

    def test_roe_wmt(self):
        name_indicator = 'roe'
        name_asset = 'NAS:WMT'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # "Consolidated net income attributable to Walmart" 13643 / "Total equity" 80535 (annual report 2017 pages 38, 40)
        self.assertEqual(0.1694046066927423, indicator.loc['2017-03-31 '].max())

    def test_ev_dal(self):
        name_indicator = 'ev'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # 10-K on sec.gov (CIK 27904) filed by the date: shares on the cover page x close price
        # (server price, not checked against a quote)
        # + LongTermDebtAndCapitalLeaseObligations + LongTermDebtAndCapitalLeaseObligationsCurrent
        # - CashAndCashEquivalentsAtCarryingValue - ShortTermInvestments
        # accn 0000027904-17-000004: 730770638 x 50.06 + 6201 + 1131 - 2762 - 487
        self.assertEqual(40665.37813828, indicator.loc['2017-02-13 '].max() / 1000000)
        # accn 0000027904-18-000006: 706913358 x 53.46 + 6592 + 2242 - 1814 - 825
        self.assertEqual(43986.58811868, indicator.loc['2018-02-23 '].max() / 1000000)
        # accn 0000027904-19-000003: 678950098 x 51.08 + 8253 + 1518 - 1565 - 203
        self.assertEqual(42684, round(indicator.loc['2019-02-15'].max() / 1000000))
        # accn 0000027904-20-000004: 640093995 x 59.13 + 8873 + 2287 - 2882 (no short-term investments reported)
        self.assertEqual(46127, round(indicator.loc['2020-02-13'].max() / 1000000))
        # accn 0000027904-21-000003: 638146665 x 44.38 + 27425 + 1732 - 8307 - 5789
        self.assertEqual(43382, round(indicator.loc['2021-02-18'].max() / 1000000))

    def test_ev_divide_by_ebitda_dal(self):
        name_indicator = 'ev_divide_by_ebitda'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # EV (test_ev_dal) / ("Operating income" + "Depreciation and amortization") of the same 10-K:
        # 40665.38 / (6952 + 1902), 43986.59 / (6114 + 2235), 42683.77 / (5264 + 2329), 46126.76 / (6618 + 2581),
        # 43381.95 / (-12469 + 2312)
        self.assertEqual(5, round(indicator.loc['2017-02-13 '].max()))
        self.assertEqual(5, round(indicator.loc['2018-02-23 '].max()))
        self.assertEqual(5.62146332224944, indicator.loc['2019-02-15'].max())
        self.assertEqual(5, round(indicator.loc['2020-02-13'].max()))
        self.assertEqual(-4, round(indicator.loc['2021-02-18'].max()))

    def test_p_divide_by_e_dal(self):
        name_indicator = 'p_divide_by_e'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # market capitalization 730770638 x 50.06 / "Net income" 4373 (10-K FY2016, accn 0000027904-17-000004);
        # 50.06 is the server close price, not checked against a quote
        self.assertEqual(8.365510665053739, indicator.loc['2017-02-13 '].max())

    def test_depreciation_and_amortization_ASRT(self):
        # https://www.sec.gov/cgi-bin/viewer?action=view&cik=1005201&accession_number=0001005201-19-000040&xbrl_type=v
        # annual DepreciationDepletionAndAmortization of the 10-K filed on the date:
        # accn 0001558370-17-000959, 0001558370-18-001325, 0001005201-19-000040, 0001005201-20-000021
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NASDAQ:ASRT'
        wmt_indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        self.assertEqual(109.375, indicator.loc['2017-02-24'].max() / 1000000)
        self.assertEqual(105.502, indicator.loc['2018-03-01'].max() / 1000000)
        self.assertEqual(106.426, indicator.loc['2019-03-11'].max() / 1000000)
        self.assertEqual(102.946, indicator.loc['2020-03-10'].max() / 1000000)

    def test_operating_income_fb_annual_line(self):
        name_indicator = 'operating_income'
        name_asset = 'NASDAQ:FB'
        indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Income from operations" of the 10-K filed on the date (sec.gov, CIK 1326801):
        # accn 0001326801-17-000007, -18-000009
        self.assertEqual(12427, indicator.loc['2017-02-03'].max() / 1000000)
        self.assertEqual(20203, indicator.loc['2018-02-01'].max() / 1000000)

    def test_operating_income_fb(self):
        name_indicator = 'operating_income'
        name_asset = 'NASDAQ:FB'
        indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Income from operations" of the 10-K filed on the date (sec.gov, CIK 1326801):
        # accn 0001326801-19-000009, -20-000013, -21-000014
        self.assertEqual(24913, indicator.loc['2019-01-31'].max() / 1000000)
        self.assertEqual(23986, indicator.loc['2020-01-30'].max() / 1000000)
        self.assertEqual(32671, indicator.loc['2021-01-28'].max() / 1000000)

        # LTM: FY2020 32671 + Q1 2021 11378 - Q1 2020 5893 (10-Q accn 0001326801-21-000033)
        self.assertEqual(38156, indicator.loc['2021-04-29'].max() / 1000000)

    def test_depreciation_and_amortization_fb(self):
        name_indicator = 'depreciation_and_amortization'
        name_asset = 'NASDAQ:FB'
        indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Depreciation and amortization" (cash flow statement, DepreciationDepletionAndAmortization) of the 10-K
        # filed on the date: accn 0001326801-17-000007, -18-000009, -19-000009, -20-000013, -21-000014
        self.assertEqual(2342, indicator.loc['2017-02-03'].max() / 1000000)
        self.assertEqual(3025, indicator.loc['2018-02-01'].max() / 1000000)
        self.assertEqual(4315, indicator.loc['2019-01-31'].max() / 1000000)
        self.assertEqual(5741, indicator.loc['2020-01-30'].max() / 1000000)
        self.assertEqual(6862, indicator.loc['2021-01-28'].max() / 1000000)

    def test_ebitda_use_operating_income_fb_annual_line(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NASDAQ:FB'
        indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Income from operations" + "Interest and other income/(expense), net" + "Interest expense"
        # + "Depreciation and amortization" of the 10-K filed on the date (sec.gov, CIK 1326801):
        # 12427 + 91 + 10 + 2342 (accn 0001326801-17-000007)
        self.assertEqual(14870, indicator.loc['2017-02-03'].max() / 1000000)
        # 32671 + 509 + 6862 (-21-000014): interest expense is not disclosed in the FY2020 10-K
        self.assertEqual(40042, indicator.loc['2021-01-28'].max() / 1000000)

    def test_ebitda_use_operating_income_fb(self):
        name_indicator = 'ebitda_use_operating_income'
        name_asset = 'NASDAQ:FB'
        indicators = get_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Income from operations" + "Interest and other income/(expense), net" + "Interest expense"
        # + "Depreciation and amortization" of the 10-K filed on the date (sec.gov, CIK 1326801):
        # 20203 + 391 + 6 + 3025 (accn 0001326801-18-000009),
        # 24913 + 448 + 9 + 4315 (-19-000009), 23986 + 826 + 20 + 5741 (-20-000013)
        self.assertEqual(23625, indicator.loc['2018-02-01'].max() / 1000000)
        self.assertEqual(29685, indicator.loc['2019-01-31'].max() / 1000000)
        self.assertEqual(30573, indicator.loc['2020-01-30'].max() / 1000000)

    def test_liabilities_divide_by_ebitda_wmt(self):
        name_indicator = 'liabilities_divide_by_ebitda'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # liabilities ("Total assets" - "Total equity") / LTM ("Operating income" + "Depreciation and amortization")
        # of the last 10-Q (accn 0000104169-16-000140, -17-000081, -19-000088):
        # 126382 / (23201 + 9805), 130508 / (22175 + 10533), 161523 / (21313 + 10890)
        self.assertEqual(3.829061382778889, indicator.loc['2017-02-10'].max())
        self.assertEqual(3.990094166564755, indicator.loc['2018-02-02'].max())
        self.assertEqual(5.015774927801758, indicator.loc['2020-01-31'].max())

    def test_p_divide_by_e_wmt(self):
        name_indicator = 'p_divide_by_e'
        name_asset = 'NAS:WMT'
        indicators = get_spx_data_new_for([name_asset], [name_indicator])
        indicator = indicators.sel(field=name_indicator).to_pandas()
        print(indicator.T)

        # shares (as in test_shares_wmt) x close price / LTM "Consolidated net income attributable to Walmart" of the last
        # 10-Q (accn 0000104169-16-000140, -17-000081, -19-000088): 3073190306 x 68.02 / 14460,
        # 2962381445 x 104.48 / 11444, 2837174936 x 114.49 / 14427 (prices implied by the expectations, not checked)
        self.assertEqual(pytest.approx(14.456321204295989, rel=PRICE_REL_TOLERANCE), indicator.loc['2017-02-10'].max())
        self.assertEqual(pytest.approx(27.045579637679136, rel=PRICE_REL_TOLERANCE), indicator.loc['2018-02-02'].max())
        self.assertEqual(pytest.approx(22.51529482377764, rel=PRICE_REL_TOLERANCE), indicator.loc['2020-01-31'].max())

    def test_all_indicators_list(self):
        import qnt.data.secgov_fundamental as fundamental
        all_indicators = fundamental.get_all_indicator_names()

        self.assertEqual(
            ['total_revenue',
             'liabilities',
             'assets',
             'equity',
             'net_income',
             'short_term_investments',
             'cash_and_cash_equivalents',
             'cash_and_cash_equivalents_full',
             'operating_income',
             'income_before_taxes',
             'income_before_income_taxes',
             'depreciation_and_amortization',
             'interest_net',
             'income_interest',
             'interest_expense',
             'interest_expense_debt',
             'interest_expense_capital_lease',
             'interest_income_expense_net',
             'losses_on_extinguishment_of_debt',
             'nonoperating_income_expense',
             'other_nonoperating_income_expense',
             'debt',
             'net_debt',
             'eps',
             'shares',
             'market_capitalization',
             'ebitda_use_income_before_taxes',
             'ebitda_use_operating_income',
             'ebitda_simple',
             'ev',
             'ev_divide_by_ebitda',
             'liabilities_divide_by_ebitda',
             'net_debt_divide_by_ebitda',
             'p_divide_by_e',
             'p_divide_by_bv',
             'p_divide_by_s',
             'ev_divide_by_s',
             'roe']

            , all_indicators)

        self.assertEqual(
            ['market_capitalization',
             'ebitda_use_income_before_taxes',
             'ebitda_use_operating_income',
             'ebitda_simple',
             'ev',
             'ev_divide_by_ebitda',
             'liabilities_divide_by_ebitda',
             'net_debt_divide_by_ebitda',
             'p_divide_by_e',
             'p_divide_by_bv',
             'p_divide_by_s',
             'ev_divide_by_s',
             'roe']
            , fundamental.get_complex_indicator_names())

        self.assertEqual(
            ['total_revenue',
             'liabilities',
             'assets',
             'equity',
             'net_income',
             'short_term_investments',
             'cash_and_cash_equivalents',
             'cash_and_cash_equivalents_full',
             'operating_income',
             'income_before_taxes',
             'income_before_income_taxes',
             'depreciation_and_amortization',
             'interest_net',
             'income_interest',
             'interest_expense',
             'interest_expense_debt',
             'interest_expense_capital_lease',
             'interest_income_expense_net',
             'losses_on_extinguishment_of_debt',
             'nonoperating_income_expense',
             'other_nonoperating_income_expense',
             'debt',
             'net_debt',
             'eps',
             'shares', ]
            , fundamental.get_standard_indicator_names())

        self.assertEqual(
            ['liabilities',
             'assets',
             'equity',
             'short_term_investments',
             'cash_and_cash_equivalents',
             'cash_and_cash_equivalents_full',
             'losses_on_extinguishment_of_debt',
             'debt',
             'net_debt',
             'shares',
             'market_capitalization',
             'ev',
             'p_divide_by_bv']
            , fundamental.get_annual_indicator_names())

    @pytest.mark.xfail(strict=True, reason=NO_MSFT_DA_TAG)
    def test_depreciation_and_amortization_microsoft(self):
        wmt_indicators = get_spx_data_new_for(["NAS:MSFT"], ["depreciation_and_amortization"])
        ebitda = wmt_indicators.sel(field="depreciation_and_amortization").to_pandas()
        print_normed(ebitda, "NAS:MSFT")

        # LTM "Depreciation, amortization, and other" (cash flow statement, msft:DepreciationAmortizationAndOther):
        # FY2014 5212 (10-K accn 0001193125-14-289961) + six months to 2014-12-31 2949
        # - six months to 2013-12-31 2215 (10-Q accn 0001193125-15-020351, filed 2015-01-26)
        self.assertEqual(5946, ebitda.loc["2015-04-01"].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_MSFT_DA_TAG)
    def test_depreciation_and_amortization_microsoft_new_years(self):
        indicators = get_spx_data_new_for(["NAS:MSFT"], ["depreciation_and_amortization"], max_date="2026-11-20")
        ebitda = indicators.sel(field="depreciation_and_amortization").to_pandas()
        print_normed(ebitda, "NAS:MSFT")

        # cash flow statement "Depreciation, amortization, and other" (msft:DepreciationAmortizationAndOther),
        # fiscal year of each 10-K as first printed
        # https://www.sec.gov/Archives/edgar/data/789019/000156459022026876/msft-10k_20220630.htm
        self.assertEqual(14460, ebitda.loc["2022-07-28"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/789019/000095017023035122/msft-20230630.htm
        self.assertEqual(13861, ebitda.loc["2023-07-27"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/789019/000095017024087843/msft-20240630.htm
        self.assertEqual(22287, ebitda.loc["2024-07-30"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm
        # (10-K FY2026 recasts FY2025 to 29433)
        self.assertEqual(34153, ebitda.loc["2025-07-30"].max() / 1000000)
        # https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm
        self.assertEqual(38534, ebitda.loc["2026-07-29"].max() / 1000000)

    # DAL 10-K FY2022 accn 0000027904-23-000003
    # https://www.sec.gov/Archives/edgar/data/27904/000002790423000003/dal-20221231.htm

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_equity_dal_new_years(self):
        name_indicator = 'equity'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # balance sheet "Total stockholders' equity" (us-gaap:StockholdersEquity)
        self.assertEqual(6582000000, indicator.loc['2023-02-10'].max())  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_net_income_dal_new_years(self):
        name_indicator = 'net_income'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # statement of operations "Net Income/(Loss)" / "Net Income" for the year (us-gaap:NetIncomeLoss)
        self.assertEqual(1318000000, indicator.loc['2023-02-10'].max())  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_ebitda_simple_dal_new_years(self):
        name_indicator = 'ebitda_simple'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Operating Income" (us-gaap:OperatingIncomeLoss)
        # + "Depreciation and amortization" (us-gaap:DepreciationDepletionAndAmortization), statement of operations
        self.assertEqual(3661 + 2107, indicator.loc['2023-02-10'].max() / 1000000)  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_net_debt_divide_by_ebitda_dal_new_years(self):
        name_indicator = 'net_debt_divide_by_ebitda'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # net debt (see test_net_debt_dal_new_years) / ebitda_simple (see test_ebitda_simple_dal_new_years)
        self.assertEqual(3, round(indicator.loc['2023-02-10'].max()))  # 16496 / 5768 = 2.860

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_roe_dal_new_years(self):
        name_indicator = 'roe'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print(indicator)

        # net income / total stockholders' equity of the same 10-K
        self.assertEqual(1318000000 / 6582000000, indicator.loc['2023-02-10'].max())

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_debt_dal_new_years(self):
        name_indicator = 'debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Current maturities of debt and finance leases" (us-gaap:LongTermDebtAndCapitalLeaseObligationsCurrent)
        # + noncurrent "Debt and finance leases" (us-gaap:LongTermDebtAndCapitalLeaseObligations)
        self.assertEqual(2359 + 20671, indicator.loc['2023-02-10'].max() / 1000000)  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_cash_and_cash_equivalents_dal_new_years(self):
        name_indicator = 'cash_and_cash_equivalents'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Cash and cash equivalents" (us-gaap:CashAndCashEquivalentsAtCarryingValue)
        self.assertEqual(3266, indicator.loc['2023-02-10'].max() / 1000000)  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_cash_and_cash_equivalents_full_dal_new_years(self):
        name_indicator = 'cash_and_cash_equivalents_full'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # "Cash and cash equivalents" + "Short-term investments"; no other current securities lines on the balance sheet
        self.assertEqual(3266 + 3268, indicator.loc['2023-02-10'].max() / 1000000)  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_short_term_investments_dal_new_years(self):
        name_indicator = 'short_term_investments'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # balance sheet "Short-term investments" (us-gaap:ShortTermInvestments)
        self.assertEqual(3268, indicator.loc['2023-02-10'].max() / 1000000)  # 10-K FY2022

    @pytest.mark.xfail(strict=True, reason=NO_DAL_10K_2023_02_10)
    def test_net_debt_dal_new_years(self):
        name_indicator = 'net_debt'
        name_asset = 'NYS:DAL'
        wmt_indicators = get_spx_data_new_for([name_asset], [name_indicator], max_date="2026-11-20")
        indicator = wmt_indicators.sel(field=name_indicator).to_pandas()
        print_normed(indicator, name_asset)

        # debt (current + noncurrent debt and finance leases) - (cash and cash equivalents + short-term investments)
        self.assertEqual(20671 + 2359 - (3266 + 3268), indicator.loc['2023-02-10'].max() / 1000000)  # 16496

    # Visa 10-K FY2022 accn 0001403161-22-000081
    # https://www.sec.gov/Archives/edgar/data/1403161/000140316122000081/v-20220930.htm

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_operating_income_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['operating_income'], max_date="2026-11-20")
        indicator = indicators.sel(field='operating_income').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Operating income" of the consolidated statements of operations (us-gaap:OperatingIncomeLoss)
        self.assertEqual(18813, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_depreciation_and_amortization_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['depreciation_and_amortization'], max_date="2026-11-20")
        indicator = indicators.sel(field='depreciation_and_amortization').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Depreciation and amortization" of the statements of operations (us-gaap:DepreciationAndAmortization;
        # the cash-flow line has the same numbers)
        self.assertEqual(861, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_income_before_income_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_income_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='income_before_income_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the statements of operations
        # (us-gaap:IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest)
        self.assertEqual(18136, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_ebitda_use_operating_income_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['ebitda_use_operating_income'], max_date="2026-11-20")
        indicator = indicators.sel(field='ebitda_use_operating_income').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" + "Depreciation and amortization" + "Interest expense" (with the opposite
        # sign): 18136 + 861 + 538
        self.assertEqual(19535, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_ebitda_use_income_before_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['ebitda_use_income_before_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='ebitda_use_income_before_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # same sum as in test_ebitda_use_operating_income_visa_new_years: 18136 + 861 + 538
        self.assertEqual(19535, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_income_before_taxes_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['income_before_taxes'], max_date="2026-11-20")
        indicator = indicators.sel(field='income_before_taxes').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Income before income taxes" of the statements of operations
        self.assertEqual(18136, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_interest_income_expense_net_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['interest_income_expense_net'], max_date="2026-11-20")
        indicator = indicators.sel(field='interest_income_expense_net').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Interest expense" (us-gaap:InterestIncomeExpenseNet)
        self.assertEqual(-538, indicator.loc['2022-11-16'].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_V_10K_2022_11_16)
    def test_other_nonoperating_income_expense_visa_new_years(self):
        indicators = get_spx_data_new_for(['NYS:V'], ['other_nonoperating_income_expense'], max_date="2026-11-20")
        indicator = indicators.sel(field='other_nonoperating_income_expense').to_pandas()
        print_normed(indicator, 'NYS:V')

        # "Investment income (expense) and other" (us-gaap:OtherNonoperatingIncomeExpense)
        self.assertEqual(-139, indicator.loc['2022-11-16'].max() / 1000000)

    # WMT 10-K FY2023 accn 0000104169-23-000020
    # https://www.sec.gov/Archives/edgar/data/104169/000010416923000020/wmt-20230131.htm

    @pytest.mark.xfail(strict=True, reason=NO_WMT_10K_2023_03_17)
    def test_total_revenue_wmt_new_years(self):
        indicators = get_spx_data_new_for(["NAS:WMT"], ["total_revenue"], max_date="2026-11-20")
        indicator = indicators.sel(field="total_revenue").to_pandas()
        print_normed(indicator, "NAS:WMT")

        # "Total revenues" of the Consolidated Statements of Income (us-gaap:Revenues)
        self.assertEqual(611289, indicator.loc["2023-03-17"].max() / 1000000)

    @pytest.mark.xfail(strict=True, reason=NO_WMT_10K_2023_03_17)
    def test_ebitda_use_income_before_taxes_wmt_new_years(self):
        indicators = get_spx_data_new_for(["NAS:WMT"], ["ebitda_use_income_before_taxes"], max_date="2026-11-20")
        indicator = indicators.sel(field="ebitda_use_income_before_taxes").to_pandas()
        print_normed(indicator, "NAS:WMT")

        # "Income before income taxes" + "Depreciation and amortization" (cash flows) + interest "Debt"
        # + interest "Finance lease"; tags:
        # IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest,
        # DepreciationAmortizationAndAccretionNet, InterestExpenseDebt, wmt:FinanceLeaseAndFinancingObligationInterestExpense
        self.assertEqual(17016 + 10945 + 1787 + 341, indicator.loc["2023-03-17"].max() / 1000000)  # 30089


@pytest.mark.xfail(strict=True, reason='ValueError: zero-size array to reduction operation minimum which has no identity')
def test_all1():
    import pandas as pd
    import qnt.data as qndata
    import datetime as dt

    import qnt.data.secgov_indicators

    pd.set_option('display.max_rows', None)
    assets = qndata.load_assets(min_date="2010-01-01", max_date="2021-06-25")

    WMT = {}
    for a in assets:
        if a['id'] == 'NYS:WMT':
            WMT = a

    data = qndata.stocks.load_ndx_data(min_date="2010-01-01", max_date="2021-07-28",
                                       dims=("time", "field", "asset"),
                                       assets=['NYS:WMT'],
                                       forward_order=True)

    data_lbls = ['assets', 'liabilities', 'operating_expense', 'ivestment_short_term', 'shares', 'invested_capital',
                 'assets_curr', 'equity', 'liabilities_curr', 'debt_lt', 'debt_st', 'goodwill', 'inventory', 'ppent',
                 'cash_equivalent',
                 'sales_revenue', 'total_revenue', 'cashflow_op', 'cogs', 'divs', 'eps', 'income', 'interest_expense',
                 'operating_income', 'rd_expense', 'sales_ps', 'sga_expense', 'sales_revenue_qf', 'sales_revenue_af',
                 'total_revenue_qf', 'total_revenue_af', 'cashflow_op_qf', 'cashflow_op_af', 'cogs_qf', 'cogs_af',
                 'divs_qf', 'divs_af',
                 'eps_qf', 'eps_af', 'income_qf', 'income_af', 'interest_expense_qf', 'interest_expense_af',
                 'operating_expense_qf',
                 'operating_expense_af', 'operating_income_qf', 'operating_income_af', 'rd_expense_qf', 'rd_expense_af',
                 'sales_ps_qf',
                 'sga_expense_qf', 'sga_expense_af']

    fun_data1 = qnt.data.secgov_load_indicators(assets, time_coord=data.time, standard_indicators=data_lbls)

    return fun_data1


if __name__ == '__main__':
    unittest.main()
