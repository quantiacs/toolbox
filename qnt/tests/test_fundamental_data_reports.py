"""Indicators against the figures printed in the 10-K of each company.

Every expected value is read from the statements and the notes of the report itself
(https://www.sec.gov/Archives/edgar/data/<report>/R<n>.htm), in millions of USD,
and is checked on the day the report was filed. The figures of a 20-F are in its reporting
currency, unless the report gives the line in USD too (the per-share lines as well); the
per-share figures are not in millions.
"""
import functools
import os

import pytest

os.environ['API_KEY'] = "default"

INDICATORS = ['debt', 'interest_expense', 'total_revenue', 'operating_income', 'income_before_taxes',
              'income_before_income_taxes', 'net_income', 'eps', 'cash_and_cash_equivalents']
PER_SHARE = {'eps'}
# the assets of the NASDAQ-100 alone
NDX_ASSETS = {'NAS:ASML', 'NAS:PDD', 'NAS:CHKP', 'NAS:JD', 'NAS:NBIS'}

# (asset, day of the 10-K, report, {indicator: figure of the report})
REPORTS = [
    ('NYS:JPM', '2024-02-16', '19617/000001961724000225', {
        'debt': 44712 + 391825,  # short-term borrowings + long-term debt
        'interest_expense': 81321,
        'total_revenue': 158104,  # total net revenue
    }),
    ('NYS:BAC', '2024-02-20', '70858/000007085824000122', {
        'debt': 32098 + 302204,  # short-term borrowings + long-term debt
        'interest_expense': 73331,
        'total_revenue': 98581,  # total revenue, net of interest expense
    }),
    ('NYS:USB', '2024-02-20', '36104/000003610424000018', {
        'debt': 15279 + 51480,  # short-term borrowings + long-term debt
        'interest_expense': 12611,
    }),
    ('NYS:STT', '2024-02-15', '93751/000009375124000498', {
        'debt': 2660 + 18839,  # other short-term borrowings + long-term debt
        'interest_expense': 6421,
        'total_revenue': 11945,
    }),
    ('NYS:FITB', '2024-02-27', '35527/000003552724000088', {
        'debt': 2861 + 16380,  # other short-term borrowings + long-term debt
        'interest_expense': 3933,
        'total_revenue': 5827 + 2881,  # net interest income + total noninterest income
    }),
    ('NYS:BK', '2024-02-28', '1390777/000139077724000051', {
        'interest_expense': 16303,
        'total_revenue': 17502,
    }),
    ('NYS:SCHW', '2024-02-23', '316709/000031670924000018', {
        # other short-term borrowings + Federal Home Loan Bank borrowings + long-term debt
        'debt': 6553 + 26400 + 26128,
        'interest_expense': 6684,
        'total_revenue': 18837,  # total net revenues
    }),
    ('NYS:DFS', '2024-02-23', '1393612/000139361224000010', {
        'debt': 750 + 20581,  # short-term borrowings + long-term borrowings
        'interest_expense': 4746,
    }),
    ('NYS:SYF', '2024-02-08', '1601712/000160171224000047', {
        'interest_expense': 3711,
    }),
    ('NYS:TFC', '2024-02-27', '92230/000009223024000010', {
        'interest_expense': 9856,
    }),
    ('NYS:MTB', '2024-02-21', '36270/000095017024017990', {
        'interest_expense': 3109,
    }),
    ('NAS:ACGL', '2024-02-23', '947484/000094748424000020', {
        'debt': 2726,  # senior notes
        'interest_expense': 133,
        'total_revenue': 13634,
    }),
    ('NYS:AIZ', '2024-02-15', '1267238/000126723824000008', {
        'debt': 2080.6,
        'interest_expense': 108.0,
        'total_revenue': 11131.6,
    }),
    ('NYS:AFL', '2024-02-22', '4977/000000497724000053', {
        'debt': 7364,  # notes payable and lease obligations
        'interest_expense': 195,
        'total_revenue': 18701,
    }),
    ('NYS:BRK.B', '2024-02-26', '1067983/000095017024019719', {
        # notes payable and other borrowings: insurance and other + railroad, utilities and energy
        'debt': 42692 + 85579,
        'interest_expense': 5003,
        'total_revenue': 364482,
    }),
    ('NYS:CAT', '2024-02-16', '18230/000001823024000009', {
        # short-term borrowings + long-term debt due within one year + due after one year,
        # Machinery, Energy & Transportation and Financial Products
        'debt': 4643 + 1044 + 7719 + 8579 + 15893,
        'operating_income': 12966,  # operating profit
        'income_before_taxes': 13050,  # consolidated profit before taxes
    }),
    ('NAS:GM', '2024-01-30', '1467858/000146785824000031', {
        'interest_expense': 911,  # automotive interest expense
        'operating_income': 9298,
        'income_before_income_taxes': 10403,
    }),
    ('NYS:GE', '2024-02-02', '40545/000004054524000027', {
        'interest_expense': 1118,  # interest and other financial charges
        'total_revenue': 67954,
    }),
    ('NYS:EQR', '2024-02-15', '906107/000095017024015907', {
        # mortgage notes payable + notes + line of credit and commercial paper, in thousands
        'debt': (1632902 + 5348417 + 409131) / 1000,
    }),
    ('NYS:CVX', '2024-02-26', '93410/000009341024000013', {
        'interest_expense': 469,  # interest and debt expense
    }),
    ('NAS:ADP', '2024-08-07', '8670/000000867024000024', {
        'interest_expense': 361.4,
        'total_revenue': 19202.6,
    }),
    ('NYS:EMR', '2024-11-12', '32604/000003260424000041', {
        'interest_expense': 175 + 148,  # "interest expense, net of interest income of $148": 175
        'debt': 532 + 7155,  # short-term borrowings and current maturities + long-term debt
    }),
    ('NYS:ETN', '2024-02-29', '1551182/000155118224000006', {
        'interest_expense': 151,  # interest expense - net
        'debt': 8 + 1017 + 8244,  # short-term debt + current portion of long-term debt + long-term debt
    }),
    ('NYS:TXT', '2024-02-12', '217346/000021734624000017', {
        'interest_expense': 77,  # interest expense, net
        'total_revenue': 13683,
    }),
    ('NYS:NEM', '2024-02-29', '1164727/000116472724000016', {
        'interest_expense': 243,  # interest expense, net of capitalized interest
    }),
    ('NYS:AWK', '2024-02-14', '1410636/000141063624000050', {
        'interest_expense': 460,
        'operating_income': 1504,
    }),
    ('NAS:ROST', '2024-04-02', '745732/000074573224000009', {
        'debt': (249713 + 2211017) / 1000,  # current portion of long-term debt + long-term debt
    }),
    ('NYS:NKE', '2024-07-25', '320187/000032018724000044', {
        'debt': 1000 + 6 + 7903,  # current portion of long-term debt + notes payable + long-term debt
        'total_revenue': 51362,
        'income_before_taxes': 6700,
    }),
    # a random sample of the S&P 500, the 10-K of the fiscal years 2024 and 2025
    ('NAS:AAPL', '2025-10-31', '320193/000032019325000079', {
        'debt': 7979 + 12350 + 78328 + 1230,  # commercial paper + term debt + finance leases
        'total_revenue': 416161,
        'operating_income': 133050,
        'income_before_taxes': 132729,
    }),
    ('NAS:AAPL', '2026-11-03', '320193/000032019326000026', {
        'debt': 1997 + 9906 + 68208 + 1456,  # commercial paper + term debt + finance leases
        'total_revenue': 478834,
        'operating_income': 158063,
        'income_before_taxes': 159237,
    }),
    ('NAS:APA', '2025-02-28', '1841666/000204026625000007', {
        'debt': 6044,
        'total_revenue': 9737,
        'income_before_taxes': 1535,
    }),
    ('NAS:APA', '2026-02-26', '1841666/000184166626000015', {
        'debt': 4493,
        'total_revenue': 8920,
        'income_before_taxes': 2791,
    }),
    ('NAS:AVGO', '2025-12-18', '1730168/000173016825000121', {
        'debt': 65136,
        'interest_expense': 3210,
        'total_revenue': 63887,
        'operating_income': 25484,
        'income_before_taxes': 22729,
    }),
    ('NAS:CHRW', '2025-02-14', '1043277/000104327725000012', {
        'debt': 1377.65,
        'total_revenue': 17725,
        'operating_income': 669.141,
        'income_before_taxes': 579.204,
    }),
    ('NAS:CHRW', '2026-02-13', '1043277/000104327726000009', {
        'debt': 1089.44,
        'total_revenue': 16232.8,
        'operating_income': 794.961,
        'income_before_taxes': 722.457,
    }),
    ('NAS:CMCSA', '2025-01-31', '1166691/000116669125000011', {
        'debt': 99093,
        'interest_expense': 4134,
        'total_revenue': 123731,
        'operating_income': 23297,
        'income_before_taxes': 18673,
    }),
    ('NAS:CMCSA', '2026-02-03', '1166691/000162828026004994', {
        'debt': 98937,
        'interest_expense': 4409,
        'total_revenue': 123707,
        'operating_income': 20672,
        'income_before_taxes': 25766,
    }),
    ('NAS:CSGP', '2025-02-20', '1057352/000105735225000016', {
        'debt': 991.9 + 15,  # long-term debt + finance leases
        'total_revenue': 2736.2,
        'operating_income': 4.7,
        'income_before_taxes': 210.1,
    }),
    ('NAS:CSGP', '2026-02-26', '1057352/000105735226000020', {
        'debt': 993 + 11,  # long-term debt + finance leases
        'total_revenue': 3247,
        'income_before_taxes': 30,
    }),
    ('NAS:CSX', '2025-02-27', '277948/000027794825000008', {
        'debt': 18503,
        'interest_expense': 832,
        'total_revenue': 14540,
        'operating_income': 5245,
        'income_before_taxes': 4555,
    }),
    ('NAS:CSX', '2026-02-12', '277948/000027794826000006', {
        'debt': 18873,
        'interest_expense': 844,
        'total_revenue': 14092,
        'operating_income': 4521,
        'income_before_taxes': 3769,
    }),
    ('NAS:EBAY', '2025-02-27', '1065088/000106508825000037', {
        'debt': 7425,
        'interest_expense': 259,
        'total_revenue': 10283,
        'operating_income': 2318,
        'income_before_taxes': 2278,
    }),
    ('NAS:EBAY', '2026-02-19', '1065088/000106508826000027', {
        'debt': 6746,
        'interest_expense': 246,
        'total_revenue': 11100,
        'operating_income': 2277,
        'income_before_taxes': 2307,
    }),
    ('NAS:FAST', '2025-02-06', '815556/000081555625000065', {
        'debt': 200,
        'interest_expense': 7.3,
        'total_revenue': 7546,
        'operating_income': 1510,
        'income_before_taxes': 1508.1,
    }),
    ('NAS:FAST', '2026-02-05', '815556/000081555626000009', {
        'debt': 125,
        'interest_expense': 6.2,
        'total_revenue': 8200.5,
        'operating_income': 1655.7,
        'income_before_taxes': 1655,
    }),
    ('NAS:GOOGL', '2025-02-05', '1652044/000165204425000014', {
        'debt': 10883 + 999 + 2300 + 1677,  # long-term debt + its current part + commercial paper + finance leases
        'total_revenue': 350018,
        'operating_income': 112390,
        'income_before_taxes': 119815,
    }),
    ('NAS:GOOGL', '2026-02-05', '1652044/000165204426000018', {
        'debt': 46547 + 1996 + 2500,  # long-term debt + its current part + finance leases
        'total_revenue': 402836,
        'operating_income': 129039,
        'income_before_taxes': 158826,
    }),
    ('NAS:MNST', '2025-02-28', '865752/000141057825000248', {
        'debt': 373.951 + 4.249,  # long-term debt + finance leases
        'total_revenue': 7492.71,
        'operating_income': 1930.29,
        'income_before_taxes': 1989.46,
    }),
    ('NAS:MNST', '2026-02-27', '865752/000110465926020831', {
        'total_revenue': 8294.34,
        'operating_income': 2419.35,
        'income_before_taxes': 2482.53,
    }),
    ('NAS:NFLX', '2025-01-27', '1065280/000106528025000044', {
        'debt': 15582.8,
        'interest_expense': 718.733,
        'total_revenue': 39001,
        'operating_income': 10417.6,
        'income_before_taxes': 9965.66,
    }),
    ('NAS:NFLX', '2026-01-23', '1065280/000106528026000034', {
        'debt': 14462.8,
        'interest_expense': 776.51,
        'total_revenue': 45183,
        'operating_income': 13326.6,
        'income_before_taxes': 12722.6,
    }),
    ('NAS:NVDA', '2025-02-26', '1045810/000104581025000023', {
        'debt': 8463,
        'interest_expense': 247,
        'total_revenue': 130497,
        'operating_income': 81453,
        'income_before_taxes': 84026,
    }),
    ('NAS:NVDA', '2026-02-25', '1045810/000104581026000021', {
        'debt': 8468,
        'interest_expense': 259,
        'total_revenue': 215938,
        'operating_income': 130387,
        'income_before_taxes': 141450,
    }),
    ('NAS:PARA~1', '2025-02-26', '813828/000081382825000005', {
        'debt': 14501,
        'interest_expense': 860,
        'total_revenue': 29213,
        'operating_income': -5269,
        'income_before_taxes': -6177,
    }),
    ('NAS:PTC', '2025-11-21', '857005/000119312525291326', {
        'debt': 1197.43,
        'interest_expense': 77.019,
        'total_revenue': 2739.23,
        'operating_income': 982.385,
        'income_before_taxes': 920.177,
    }),
    ('NAS:PTC', '2026-11-20', '857005/000119312526470217', {
        'debt': 1609.76,
        'interest_expense': 70.005,
        'total_revenue': 2733.43,
        'operating_income': 896.062,
        'income_before_taxes': 1297.24,
    }),
    ('NAS:QCOM', '2025-11-05', '804328/000080432825000085', {
        'debt': 14811,
        'interest_expense': 664,
        'total_revenue': 44284,
        'operating_income': 12355,
        'income_before_taxes': 12663,
    }),
    ('NAS:QCOM', '2026-11-04', '804328/000080432826000128', {
        'debt': 15112,
        'interest_expense': 689,
        'total_revenue': 43120,
        'operating_income': 8658,
        'income_before_taxes': 9414,
    }),
    ('NYS:BLDR', '2025-02-20', '1316835/000095017025023953', {
        'debt': 3704.11,
        'total_revenue': 16400.5,
        'operating_income': 1595.25,
        'income_before_taxes': 1387.53,
    }),
    ('NYS:BLDR', '2026-02-17', '1316835/000119312526054643', {
        'debt': 4441.37,
        'total_revenue': 15190.6,
        'operating_income': 786.276,
        'income_before_taxes': 512.382,
    }),
    ('NYS:BMY', '2025-02-12', '14272/000001427225000039', {
        'debt': 49649,
        'total_revenue': 48300,
        'income_before_taxes': -8379,
    }),
    ('NYS:BMY', '2026-02-11', '14272/000001427226000004', {
        'debt': 45111,
        'total_revenue': 48194,
        'income_before_taxes': 9328,
    }),
    ('NYS:BSX', '2025-02-18', '885725/000088572525000011', {
        'debt': 10746,
        'interest_expense': 305,
        'total_revenue': 16747,
        'operating_income': 2603,
        'income_before_taxes': 2282,
    }),
    ('NYS:BSX', '2026-02-17', '885725/000088572526000010', {
        'debt': 11436,
        'interest_expense': 349,
        'total_revenue': 20074,
        'operating_income': 3613,
        'income_before_taxes': 3385,
    }),
    ('NYS:CB', '2025-02-27', '896159/000089615925000004', {
        'debt': 800 + 14379 + 419,  # short-term + long-term + hybrid debt
        'interest_expense': 741,
        'total_revenue': 55753,
        'income_before_taxes': 11455,
    }),
    ('NYS:CB', '2026-02-27', '896159/000089615926000005', {
        'debt': 1499 + 15728 + 422,  # short-term + long-term + hybrid debt
        'interest_expense': 764,
        'total_revenue': 59402,
        'income_before_taxes': 13044,
    }),
    ('NYS:CBRE', '2025-02-14', '1138118/000113811825000005', {
        'debt': 552 + 132 + 222 + 36 + 3245 + 165,  # warehouse lines + revolver + other short-term + current + long-term debt + finance leases
        'total_revenue': 35767,
        'operating_income': 1413,
        'income_before_taxes': 1218,
    }),
    ('NYS:CBRE', '2026-02-12', '1138118/000113811826000005', {
        'debt': 1609 + 856 + 71 + 5050 + 236,  # warehouse lines + other short-term + current + long-term debt + finance leases
        'total_revenue': 40550,
        'operating_income': 1753,
        'income_before_taxes': 1594,
    }),
    ('NYS:CFG', '2025-02-13', '759944/000075994425000013', {
        'interest_expense': 4553,
        'total_revenue': 7809,
        'income_before_taxes': 1888,
    }),
    ('NYS:CFG', '2026-02-12', '759944/000075994426000028', {
        'interest_expense': 3810,
        'total_revenue': 8247,
        'income_before_taxes': 2328,
    }),
    ('NYS:DOV', '2025-02-14', '29905/000002990525000006', {
        'debt': 400.056 + 2529.346 + 9.146,  # short-term borrowings and current debt + long-term debt + finance leases
        'interest_expense': 131.171,
        'total_revenue': 7745.91,
        'operating_income': 1206.36,
        'income_before_taxes': 1757.02,
    }),
    ('NYS:DOV', '2026-02-13', '29905/000002990526000009', {
        'debt': 706.677 + 2621.295 + 9.649,  # short-term borrowings and current debt + long-term debt + finance leases
        'interest_expense': 109.772,
        'total_revenue': 8092.57,
        'income_before_taxes': 1374.25,
    }),
    ('NYS:EQT', '2025-02-19', '33213/000003321325000011', {
        'debt': 320.8 + 150 + 8853.377 + 34.866,  # current debt + revolver + senior notes + finance leases
        'total_revenue': 5273.31,
        'operating_income': 685.296,
        'income_before_taxes': 264.194,
    }),
    ('NYS:EQT', '2026-02-18', '33213/000003321326000018', {
        'debt': 507.119 + 360 + 6933.209 + 37.055,  # current debt + revolver + senior notes + finance leases
        'operating_income': 3249.62,
        'income_before_taxes': 2977.54,
    }),
    ('NYS:FDS', '2025-10-22', '1013237/000162828025045769', {
        'debt': 1368.26,
        'interest_expense': 56.324,
        'total_revenue': 2321.75,
        'operating_income': 748.303,
        'income_before_taxes': 720.958,
    }),
    ('NYS:FDS', '2026-10-20', '1013237/000162828026066391', {
        'debt': 1370.02,
        'interest_expense': 54.684,
        'total_revenue': 2476.26,
        'operating_income': 699.957,
        'income_before_taxes': 649.716,
    }),
    ('NYS:GL', '2025-02-26', '320335/000032033525000013', {
        'debt': 2739.65,
        'interest_expense': 127.092,
        'total_revenue': 5778.07,
        'income_before_taxes': 1326.64,
    }),
    ('NYS:GL', '2026-02-25', '320335/000032033526000090', {
        'debt': 2625.45,
        'interest_expense': 141.221,
        'total_revenue': 5994.32,
        'income_before_taxes': 1435.97,
    }),
    ('NYS:GNRC', '2025-02-19', '1474735/000143774925004353', {
        'debt': 1334.22,
        'interest_expense': 89.713,
        'operating_income': 536.742,
    }),
    ('NYS:GNRC', '2026-02-18', '1474735/000143774926004568', {
        'debt': 1333.07,
        'interest_expense': 70.697,
        'operating_income': 289.191,
    }),
    ('NYS:HAL', '2025-02-12', '45012/000004501225000010', {
        'debt': 7541,
        'total_revenue': 22944,
        'operating_income': 3822,
        'income_before_taxes': 3234,
    }),
    ('NYS:HAL', '2026-02-06', '45012/000004501226000015', {
        'debt': 7158 + 183,  # long-term debt + finance leases
        'total_revenue': 22184,
        'operating_income': 2260,
        'income_before_taxes': 1771,
    }),
    ('NYS:IRM', '2025-02-14', '1020569/000102056925000040', {
        'debt': 13719.1,
        'total_revenue': 6149.91,
        'operating_income': 1009.52,
        'income_before_taxes': 244.538,
    }),
    ('NYS:IRM', '2026-02-12', '1020569/000102056926000013', {
        'debt': 16432,
        'total_revenue': 6901.74,
        'operating_income': 1163.82,
        'income_before_taxes': 211.188,
    }),
    ('NYS:KKR', '2025-02-28', '1404912/000140491225000015', {
        'debt': 45933.92 + 3713.336,  # debt obligations of asset management + of insurance
        'interest_expense': 3034.14,
        'total_revenue': 21878.7,
        'income_before_taxes': 5860.43,
    }),
    ('NYS:KKR', '2026-02-27', '1404912/000140491226000007', {
        'debt': 49117.744 + 3820.407,  # debt obligations of asset management + of insurance
        'interest_expense': 2776.95,
        'total_revenue': 19464.3,
        'income_before_taxes': 7099.16,
    }),
    ('NYS:KO', '2025-02-20', '21344/000002134425000011', {
        'debt': 44522,
        'interest_expense': 1656,
        'total_revenue': 47061,
        'operating_income': 9992,
        'income_before_taxes': 13086,
    }),
    ('NYS:KO', '2026-02-20', '21344/000162828026010047', {
        'debt': 45492,
        'interest_expense': 1654,
        'operating_income': 13762,
        'income_before_taxes': 15998,
    }),
    ('NYS:MOH', '2025-02-11', '1179929/000117992925000023', {
        'debt': 2923 + 218,  # long-term debt + finance leases
        'interest_expense': 118,
        'total_revenue': 40650,
        'operating_income': 1707,
        'income_before_taxes': 1589,
    }),
    ('NYS:MOH', '2026-02-10', '1179929/000117992926000005', {
        'debt': 3766 + 209,  # long-term debt + finance leases
        'interest_expense': 192,
        'total_revenue': 45426,
        'operating_income': 781,
        'income_before_taxes': 589,
    }),
    ('NYS:PHM', '2025-02-06', '822416/000082241625000007', {
        'debt': 1618.586 + 526.906,  # notes payable + Financial Services debt
        'total_revenue': 17947,
        'income_before_taxes': 4005.88,
    }),
    ('NYS:PHM', '2026-02-04', '822416/000082241626000007', {
        'debt': 1631.098 + 532.338,  # notes payable + Financial Services debt
        'total_revenue': 17312,
        'income_before_taxes': 2911.32,
    }),
    ('NYS:PLD', '2025-02-14', '1045609/000095017025021272', {
        'debt': 30879.3,
        'interest_expense': 863.932,
        'total_revenue': 8201.61,
        'operating_income': 4415.92,
        'income_before_taxes': 4114.88,
    }),
    ('NYS:PLD', '2026-02-13', '1045609/000119312526051453', {
        'debt': 35037.1,
        'interest_expense': 1002.34,
        'total_revenue': 8790.13,
        'operating_income': 4357.86,
        'income_before_taxes': 3769.32,
    }),
    ('NYS:PNW', '2025-02-25', '764622/000076462225000023', {
        'debt': 9427.1,
        'total_revenue': 5124.91,
        'operating_income': 1012.06,
        'income_before_taxes': 736.559,
    }),
    ('NYS:PNW', '2026-02-25', '764622/000076462226000011', {
        'debt': 10562.7,
        'operating_income': 1067.63,
        'income_before_taxes': 738.369,
    }),
    ('NYS:PPL', '2025-02-13', '922224/000092222425000009', {
        'debt': 16806,
        'interest_expense': 738,
        'operating_income': 1740,
        'income_before_income_taxes': 1116,
    }),
    ('NYS:PPL', '2026-02-20', '922224/000092222426000008', {
        'debt': 19350,
        'interest_expense': 808,
        'operating_income': 2129,
        'income_before_income_taxes': 1472,
    }),
    ('NYS:PSA', '2025-02-24', '1393311/000139331125000036', {
        'debt': 9353.03,
        'interest_expense': 287.401,
        'total_revenue': 4695.62,
        'income_before_taxes': 2089.08,
    }),
    ('NYS:PSA', '2026-02-12', '1393311/000162828026007696', {
        'debt': 10253.9,
        'interest_expense': 304.495,
        'total_revenue': 4824.11,
        'income_before_taxes': 1789.8,
    }),
    ('NYS:SYK', '2025-02-12', '310764/000031076425000023', {
        'debt': 13597,
        'total_revenue': 22595,
        'operating_income': 3689,
        'income_before_taxes': 3492,
    }),
    ('NYS:SYK', '2026-02-11', '310764/000031076426000010', {
        'debt': 15859,
        'interest_expense': 607,
        'total_revenue': 25116,
        'operating_income': 4889,
        'income_before_taxes': 4514,
    }),
    ('NYS:WAB', '2025-02-12', '943452/000162828025005100', {
        'debt': 3980,
        'total_revenue': 10387,
        'operating_income': 1609,
        'income_before_taxes': 1410,
    }),
    ('NYS:WAB', '2026-02-13', '943452/000162828026008067', {
        'debt': 5541,
        'total_revenue': 11167,
        'operating_income': 1793,
        'income_before_taxes': 1592,
    }),
    # the companies whose debt the rules found on the sample have changed
    ('NYS:F', '2026-02-11', '37996/000003799626000015', {
        'debt': 5550 + 16369 + 51752 + 89665,  # company excluding Ford Credit + Ford Credit
    }),
    ('NYS:NVR', '2026-02-11', '906163/000090616326000018', {
        'debt': 909.16,  # senior notes
    }),
    ('NYS:PNC', '2026-02-20', '713676/000071367626000020', {
        'debt': 57101,  # total borrowed funds
    }),
    ('NYS:COF', '2026-02-19', '927628/000092762826000024', {
        'debt': 12853 + 38147,  # securitized debt obligations + total other debt
    }),
    ('NAS:BIIB', '2026-02-06', '875045/000087504526000013', {
        'debt': 6286.8,  # notes payable
    }),
    ('NYS:LEN', '2026-01-28', '920760/000162828026003870', {
        'debt': 5874.995,  # senior notes and other debts payable
    }),
    ('NYS:BNY', '2026-02-25', '1390777/000139077726000033', {
        'debt': 2003 + 422 + 31873,  # commercial paper + other borrowed funds + long-term debt
    }),
    ('NYS:O', '2026-02-25', '726728/000072672826000011', {
        # credit facilities and commercial paper + term loans + mortgages + notes payable
        'debt': 2023.414 + 1701.615 + 37.761 + 25031.947,
    }),
    ('NAS:PCAR', '2026-02-18', '75362/000119312526057025', {
        'debt': 4989.5 + 10646.8,  # commercial paper and bank loans + term notes
    }),
    ('NYS:BXP', '2026-02-27', '1037540/000103754026000006', {
        # mortgage notes + senior notes + exchangeable notes + term loans + commercial paper + finance leases
        'debt': 4280.067 + 9806.1 + 976.263 + 797.053 + 750 + 360.039,
    }),
    ('NAS:HST', '2026-02-25', '1070750/000107075026000054', {
        'debt': 5077,  # total debt
    }),
    # 20-F filers: the year of the 20-F is the LTM from its filing day
    ('NAS:ASML', '2024-02-14', '937966/000093796624000008', {  # R3, in millions of EUR
        'total_revenue': 27558.5,  # total net sales
        'operating_income': 9042.3,  # income from operations
        'net_income': 7839.0,
        'eps': 19.89,  # diluted net income per ordinary share, EUR
    }),
    ('NAS:PDD', '2024-04-25', '1737806/000110465924051610', {  # R4, the USD column where given
        'total_revenue': 34879.253,
        'operating_income': 8267.548,  # operating profit
        'net_income': 8454.562,
        'eps': 1.45,  # diluted, USD
    }),
    # the 20-F of a year gives the USD column (the currency of the report): interest expenses nil
    ('NAS:PDD', '2025-04-28', '1737806/000141057825000951', {  # R4
        'interest_expense': 0,  # interest expenses: nil in 2024 (RMB43,987 thousand in 2023)
        'total_revenue': 53955.324,
        'net_income': 15403.464,
        'eps': 2.6,  # diluted, USD
    }),
    # the year of a 20-F stays until the next 20-F, filed 385 days later on 2025-03-05
    ('NAS:ASML', '2025-03-03', '937966/000093796624000008', {  # R3 of the 20-F for 2023, EUR
        'total_revenue': 27558.5,
        'net_income': 7839.0,
        'eps': 19.89,
    }),
    # the 20-F changes the revenue tag from Revenues to RevenueFromContractWith...
    ('NYS:SE', '2019-03-01', '1703399/000114420419011639', {  # R4, in thousands of USD
        'total_revenue': 826.968,
    }),
    # the 20-F changes the tag of the income before taxes; the tag of 2021 is not held
    ('NAS:CHKP', '2023-04-27', '1015922/000119312523122355', {  # R4
        'income_before_taxes': 928.3,  # income before taxes on income
    }),
    # the annual report of 2019 is a 20-F/A: the tag of 2018 is not held
    ('NAS:NBIS', '2020-04-02', '1513845/000155837020003563', {  # R4, the USD column
        'income_before_taxes': 289.9,  # income before income tax expense
    }),
    # the balance sheet in its USD column (RMB, US$ and RMB columns): no RMB line in the USD values
    ('NAS:JD', '2026-04-16', '1549802/000119312526157870', {  # R2
        'cash_and_cash_equivalents': 19660,
        # short-term debts + unsecured senior notes (current, non-current) + long-term debts
        'debt': 1146 + 502 + 2974 + 5959,
    }),
]


@functools.cache
def load_indicators(asset):
    import qnt.data as qndata
    import qnt.data.secgov_fundamental as fundamental

    load = qndata.stocks.load_ndx_data if asset in NDX_ASSETS else qndata.stocks.load_spx_data
    market_data = load(min_date="2019-01-01", max_date="2026-12-10",
                       dims=("time", "field", "asset"),
                       assets=[asset],
                       forward_order=True)
    return fundamental.load_indicators_for(market_data, INDICATORS)


# figures the library does not reach: the line of the report has no tag the library reads
NOT_REACHED = {
    ('NYS:DFS', 'debt'): 'short-term borrowings are filed as us-gaap:CollateralizedFinancings',
    ('NAS:GM', 'interest_expense'): 'InterestExpense is filed only for the member gm:AutomotiveMember',
    ('NYS:GE', 'interest_expense'): 'interest and other financial charges have a tag of the company',
    ('NYS:NEM', 'interest_expense'): 'the expense is filed as the net interest, whose formula adds the interest income',
    ('NYS:AWK', 'interest_expense'): 'the 10-K has no interest expense tag without segment',
    ('NAS:GOOGL', 'debt', '2025-02-05'): 'LongTermDebtAndCapitalLeaseObligations is filed for the debt without the leases',
    ('NYS:DOV', 'debt', '2025-02-14'): 'the current long-term debt is filed twice: in ShortTermBorrowings and in LongTermDebtCurrent',
    ('NYS:PHM', 'debt'): 'the Financial Services debt is filed by two axes at once',
    ('NYS:CB', 'debt'): 'the hybrid debt is filed as OtherBorrowings, a part of the total debt of other companies',
    ('NYS:BNY', 'debt'): 'the other borrowed funds are filed as OtherBorrowings, a part of the total debt of other companies',
    ('NYS:O', 'debt'): 'the term loans, the credit facilities and the mortgages have no tag the library reads',
    ('NAS:PCAR', 'debt'): 'the commercial paper and bank loans are filed by the Financial Services member only',
    ('NYS:BXP', 'debt'): 'the mortgage and the senior notes have no tag the library reads',
    ('NAS:HST', 'debt'): 'the senior notes and the credit facility have no tag the library reads',
    ('NYS:EQR', 'debt'): 'the balance lines have tags of the company; LongTermDebt is the principal of the notes',
    ('NAS:JD', 'debt'): 'the long-term debts are filed as LongTermLoansFromBank and the current notes as '
                        'SeniorNotesCurrent in USD; LongTermDebt is in RMB only',
}


def not_reached(asset, indicator, day):
    return NOT_REACHED.get((asset, indicator, day)) or NOT_REACHED.get((asset, indicator))


CASES = [
    pytest.param(
        asset, day, indicator, expected, id=f"{asset}-{day[:4]}-{indicator}",
        marks=[pytest.mark.xfail(strict=True, reason=not_reached(asset, indicator, day))]
        if not_reached(asset, indicator, day) else [],
    )
    for asset, day, _report, figures in REPORTS
    for indicator, expected in figures.items()
]


@pytest.mark.parametrize("asset, day, indicator, expected", CASES)
def test_indicator_equals_the_figure_of_the_report(asset, day, indicator, expected):
    series = load_indicators(asset).sel(field=indicator, asset=asset).to_pandas()

    scale = 1 if indicator in PER_SHARE else 1000000
    assert series.loc[day] / scale == pytest.approx(expected, abs=0.05)
