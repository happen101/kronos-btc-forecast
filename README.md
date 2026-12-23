# Kronos BTC Forecast Runner

Automated hourly GitHub Actions runner that fetches live BTC/USDT K-lines, runs `NeoQuasar/Kronos-small` (from `shiyu-coder/Kronos`) Monte Carlo probabilistic forecasts (1H -> 24h, 1D 60d-lookback -> 14d, plus past-24h out-of-sample backtest), and pushes the resulting JSON payload to the US Market Intelligence Dashboard VPS.
