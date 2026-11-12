"""Run offline: python -m unittest -v test_rsi"""
import unittest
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

    def test_report_explains_candle_and_price(self):
        row = {'ticker': 'NVDA', 'name': 'Nvidia', **alerts.technicals(self.closes())}
        report = alerts.rsi_report('US', datetime(2026, 11, 11, 12, tzinfo=ZoneInfo('America/New_York')),
                                  [row], [], set(), True, [])
        self.assertIn('2026-11-11 close 46.21', report)
        self.assertIn('still forming', report)
        self.assertNotIn('last close', report)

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


if __name__ == '__main__':
    unittest.main()
