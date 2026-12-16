"""Run offline: python -m unittest -v test_rsi"""
import unittest
import tempfile
from pathlib import Path
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

import rsi_monitor as legacy
import valuation_alerts as alerts
from rsi_common import wilder_values


class RSITests(unittest.TestCase):
    def prices(self):
        # Wilder's published worked example; expected RSI is calculated separately.
        return [44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42,
                45.84, 46.08, 45.89, 46.03, 45.61, 46.28, 46.28, 46.00,
                46.03, 46.41, 46.22, 45.64, 46.21]

    def closes(self):
        return pd.Series(self.prices(), index=pd.date_range('2026-10-14', periods=21, freq='B'))

    def test_wilder_reference(self):
        expected = [70.464135, 66.249619, 66.480942, 69.346853,
                    66.294713, 57.915021, 62.880718]
        for actual, target in zip(wilder_values(self.prices()), expected):
            self.assertAlmostEqual(actual, target, places=5)
        self.assertEqual(len(wilder_values(self.prices())), len(expected))

    def test_edges(self):
        self.assertEqual(wilder_values(range(15)), [100.0])
        self.assertEqual(wilder_values(range(15, 0, -1)), [0.0])
        self.assertEqual(wilder_values([10] * 15), [100.0])
        self.assertEqual(wilder_values(range(14)), [])
        self.assertEqual(wilder_values([]), [])

    def test_bad_inputs(self):
        for period in (0, -1, 1.5):
            with self.assertRaises(ValueError):
                wilder_values(self.prices(), period)
        with self.assertRaises(ValueError):
            wilder_values([1, float('nan'), 2])

    def test_both_entrypoints_agree_and_align(self):
        close = self.closes()
        actual = legacy.compute_rsi(close)
        self.assertTrue(actual.iloc[:14].isna().all())
        self.assertEqual(actual.index.tolist(), close.index.tolist())
        self.assertEqual(actual.iloc[14:].tolist(), alerts.rsi_series(close))

    def test_latest_candle_used_for_both_stock_paths(self):
        close = self.closes()
        item = alerts.Item('NVDA', 'Nvidia', 'US', 'NVDA')
        for info in (None, {'currentPrice': 176.7}):
            with patch.object(alerts, 'fetch_closes', return_value=close), \
                 patch.object(alerts, 'fetch_info', return_value=info), \
                 patch.object(alerts.time, 'sleep'):
                df, _, _, rsi_only = alerts.run_stocks({'NVDA': item}, set())
            row = rsi_only[0] if df is None else df.loc['NVDA']
            self.assertAlmostEqual(row['rsi'], 62.880718, places=5)
            self.assertEqual(row['bar_date'], close.index[-1].date().isoformat())
            self.assertEqual(row['bar_close'], close.iloc[-1])

    def test_single_and_multi_ticker_download_shapes(self):
        close = self.closes()
        for symbols in (['NVDA'], ['NVDA', 'AMD']):
            multi = pd.concat({t: pd.DataFrame({'Close': close}) for t in symbols}, axis=1)
            with patch.object(legacy.yf, 'download', return_value=multi) as download:
                values = legacy.fetch_rsi_for_batch(symbols)
            self.assertEqual(set(values), set(symbols))
            self.assertTrue(all(v == 62.88 for v in values.values()))
            self.assertFalse(download.call_args.kwargs['auto_adjust'])
            self.assertEqual(download.call_args.kwargs['interval'], '1d')
        with patch.object(legacy.yf, 'download', return_value=pd.DataFrame({'Close': close})):
            self.assertEqual(legacy.fetch_rsi_for_batch(['NVDA']), {'NVDA': 62.88})

    def test_report_is_compact(self):
        row = {'ticker': 'NVDA', 'name': 'Nvidia', 'rsi': 26.04,
               'bar_date': '2026-11-11', 'bar_close': 166.19}
        report = alerts.rsi_report('US', datetime(2026, 11, 11, 12, tzinfo=ZoneInfo('America/New_York')),
                                  [row], [], set(), True, [])
        self.assertIn('Nvidia</b> (NVDA) · 26.04', report)
        self.assertIn('🟥', report)
        self.assertIn('RSI &lt; 30</b>', report)
        self.assertNotIn('RSI < 30', report)
        for clutter in ('close', '166.19', 'forming', 'Yahoo', 'Neutral', 'None', 'Valuation'):
            self.assertNotIn(clutter, report)

    def test_strict_stock_thresholds_and_crypto_bought_membership(self):
        def row(ticker, rsi, bought=False):
            return dict(ticker=ticker, name=ticker, rsi=rsi, overbought_watch=bought)
        stocks = [row('LOW', 29.99), row('AT30', 30), row('NEUTRAL', 60),
                  row('AT70', 70, True), row('HELD', 70.01, True), row('NOTHELD', 99),
                  row('BOUGHTLOW', 20, True), dict(ticker='ONLYBOUGHTLOW', name='ONLYBOUGHTLOW', rsi=15,
                      oversold_watch=False, overbought_watch=True), row('BAD', float('nan'))]
        crypto = [row('CLOW', 24.99), row('AT25', 25), row('AT75', 75, True),
                  row('CHELD', 75.01, True), row('CNOTHELD', 99)]
        report = alerts.rsi_report('US', datetime.now(), stocks, crypto)
        for ticker in ('LOW', 'HELD', 'NOTHELD', 'BOUGHTLOW', 'ONLYBOUGHTLOW', 'CLOW', 'CHELD'):
            self.assertIn(f'<b>{ticker}</b>', report)
        for ticker in ('AT30', 'NEUTRAL', 'AT70', 'BAD', 'AT25', 'AT75', 'CNOTHELD'):
            self.assertNotIn(f'<b>{ticker}</b>', report)
        self.assertIn('🟩', report)
        for threshold in ('&lt; 30', '&lt; 25', '&gt; 70', '&gt; 75'):
            self.assertIn('RSI ' + threshold, report)

    def test_both_stock_markets_include_all_extreme_rsi(self):
        stocks = [
            dict(ticker='LOW', name='Low', rsi=29.99, oversold_watch=False),
            dict(ticker='HIGH', name='High', rsi=70.01, overbought_watch=False),
            dict(ticker='AT30', name='At30', rsi=30),
            dict(ticker='AT70', name='At70', rsi=70),
        ]
        for market in ('IN', 'US'):
            with self.subTest(market=market):
                report = alerts.rsi_report(market, datetime.now(), stocks, [])
                self.assertIn('(LOW) · 29.99', report)
                self.assertIn('(HIGH) · 70.01', report)
                self.assertNotIn('(AT30)', report)
                self.assertNotIn('(AT70)', report)

    def test_stock_grades_in_both_market_reports(self):
        stocks = [
            dict(ticker='LOW', name='Low', rsi=29.0, grade='A+'),
            dict(ticker='HIGH', name='High', rsi=71.0, grade='B'),
            dict(ticker='ETF', name='ETF', rsi=72.0),
            dict(ticker='RISKY', name='Risky', rsi=25.0, grade='C'),
            dict(ticker='NEUTRAL', name='Neutral', rsi=50.0, grade='A'),
        ]
        crypto = [dict(ticker='COIN', name='Coin', rsi=20.0, grade='A')]
        for market in ('IN', 'US'):
            with self.subTest(market=market):
                report = alerts.rsi_report(market, datetime.now(), stocks,
                                           crypto if market == 'US' else [])
                self.assertIn('(LOW) · 29.00 · <b>[A+]</b>', report)
                self.assertIn('(HIGH) · 71.00 · <b>[B]</b>', report)
                self.assertIn('(RISKY) · 25.00 · <b>[C]</b>', report)
                self.assertIn('<b>ETF</b> · 72.00', report)
                self.assertNotIn('72.00 ·', report)
                self.assertNotIn('NEUTRAL', report)
                self.assertNotIn('[A]', report)
                if market == 'US':
                    self.assertIn('(COIN) · 20.00', report)
                    self.assertNotIn('20.00 ·', report)

    def test_grades_are_parsed_without_changing_symbols_or_names(self):
        fixture = """US STOCK WATCHLIST :
NVDA - Nvidia [A+]
QBTS - D-Wave Quantum [C]
NVDA - Nvidia [A+]
INDIA STOCK WATCHLIST :
TITAN [A+]
ARE&M - Amara Raja [A]
GOLDIETF - Gold ETF
CRYPTO [USD] :
SOL - Solana
BOUGHT :
NVDA - Nvidia
NEW - New stock [B]
"""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'watchlist.txt'
            path.write_text(fixture, encoding='utf-8')
            lists, _ = alerts.load_watchlist(path)
        self.assertEqual(lists['US']['NVDA'].grade, 'A+')
        self.assertEqual(lists['US']['NVDA'].name, 'Nvidia')
        self.assertEqual(lists['US']['QBTS'].grade, 'C')
        self.assertEqual(lists['US']['QBTS'].name, 'D-Wave Quantum')
        self.assertEqual(lists['IN']['TITAN'].grade, 'A+')
        self.assertEqual(lists['IN']['ARE&M'].grade, 'A')
        self.assertEqual(lists['IN']['ARE&M'].yahoo, 'ARE&M.NS')
        self.assertEqual(lists['US']['NEW'].grade, 'B')
        self.assertIsNone(lists['IN']['GOLDIETF'].grade)
        self.assertIsNone(lists['CRYPTO']['SOL'].grade)

    def test_no_matches_means_no_message(self):
        self.assertIsNone(alerts.rsi_report('IN', datetime.now(), [
            dict(ticker='TEST', name='Test', rsi=50)], []))
        self.assertIsNone(alerts.rsi_report('US', datetime.now(), [], []))

    def test_bought_parser_preserves_markets_and_scan_membership(self):
        fixture = '''US STOCK WATCHLIST :
NVDA - Nvidia
INDIA STOCK WATCHLIST :
TITAN
CRYPTO [USD] :
SOL - Solana
BOUGHT :
NVDA - Nvidia
TITAN
SOL - Solana
XRP-USD - XRP
NEW - New stock
'''
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'watchlist.txt'
            path.write_text(fixture, encoding='utf-8')
            lists, bought = alerts.load_watchlist(path)
        self.assertEqual(set(lists['US']), {'NVDA', 'NEW'})
        self.assertEqual(set(lists['IN']), {'TITAN'})
        self.assertEqual(set(lists['CRYPTO']), {'SOL', 'XRP'})
        for market, ticker in [('US', 'NVDA'), ('IN', 'TITAN'), ('CRYPTO', 'SOL')]:
            self.assertTrue(lists[market][ticker].overbought_watch)
            self.assertTrue(lists[market][ticker].oversold_watch)
        self.assertFalse(lists['US']['NEW'].oversold_watch)
        self.assertTrue(lists['US']['NEW'].overbought_watch)
        self.assertEqual(lists['CRYPTO']['XRP'].yahoo, 'XRP-USD')
        self.assertEqual(len(bought), 5)

    def test_latest_candle_collection_needs_no_fundamentals(self):
        item = alerts.Item('NVDA', 'Nvidia', 'US', 'NVDA', overbought_watch=True, grade='A+')
        with patch.object(alerts, 'fetch_closes', return_value=self.closes()), \
             patch.object(alerts, 'fetch_info') as info, patch.object(alerts.time, 'sleep'):
            rows, missing = alerts.collect_rsi({'NVDA': item})
        self.assertEqual(missing, [])
        self.assertAlmostEqual(rows[0]['rsi'], 62.880718, places=5)
        self.assertTrue(rows[0]['overbought_watch'])
        self.assertEqual(rows[0]['grade'], 'A+')
        info.assert_not_called()

    def test_main_sends_only_one_compact_message(self):
        with tempfile.TemporaryDirectory() as folder:
            flag = Path(folder) / 'sent.flag'
            with patch.object(alerts, 'load_watchlist', return_value=({'US': {}, 'CRYPTO': {}}, [])), \
                 patch.object(alerts, 'collect_rsi', side_effect=[([
                     dict(ticker='NVDA', name='Nvidia', rsi=26.0)], []), ([], [])]), \
                 patch.object(alerts, 'send_telegram') as send, \
                 patch.object(alerts, 'run_stocks') as valuation, \
                 patch.dict('os.environ', {'SENT_FLAG': str(flag)}):
                alerts.main(['--market', 'us'])
            send.assert_called_once()
            self.assertIn('Nvidia', send.call_args.args[0])
            valuation.assert_not_called()
            self.assertTrue(flag.exists())

    def test_preopen_does_not_fetch_or_send(self):
        with patch('sys.argv', ['valuation_alerts.py']), \
             patch.dict('os.environ', {'CRON_SCHEDULE': '45 13 * * 1-5'}), \
             patch.object(alerts, 'datetime') as clock, \
             patch.object(alerts, 'load_watchlist') as load, \
             patch.object(alerts, 'send_telegram') as send:
            clock.now.return_value = datetime(2026, 11, 11, 8, 45, tzinfo=ZoneInfo('America/New_York'))
            alerts.main()
            load.assert_not_called()
            send.assert_not_called()

    def test_empty_run_and_failed_data_do_not_send(self):
        for failures in ([], ['NVDA']):
            with tempfile.TemporaryDirectory() as folder:
                flag = Path(folder) / 'sent.flag'
                with patch.object(alerts, 'load_watchlist', return_value=({'IN': {}}, [])), \
                     patch.object(alerts, 'collect_rsi', return_value=([], failures)), \
                     patch.object(alerts, 'send_telegram') as send, \
                     patch.dict('os.environ', {'SENT_FLAG': str(flag)}):
                    if failures:
                        with self.assertRaises(SystemExit):
                            alerts.main(['--market', 'india'])
                    else:
                        alerts.main(['--market', 'india'])
                    send.assert_not_called()
                self.assertEqual(flag.exists(), not bool(failures))

    def test_dry_run_does_not_set_sent_flag(self):
        with tempfile.TemporaryDirectory() as folder:
            flag = Path(folder) / 'sent.flag'
            with patch.object(alerts, 'load_watchlist', return_value=({'IN': {}}, [])), \
                 patch.object(alerts, 'collect_rsi', return_value=([
                     dict(ticker='TEST', name='Test', rsi=20)], [])), \
                 patch.object(alerts, 'send_telegram') as send, \
                 patch.dict('os.environ', {'SENT_FLAG': str(flag)}):
                alerts.main(['--market', 'india', '--dry-run'])
                self.assertTrue(send.call_args.kwargs['dry_run'])
                self.assertFalse(flag.exists())


if __name__ == '__main__':
    unittest.main()
