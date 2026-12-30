<div align="center">
  <img src="docs/images/logo.svg" width="72" alt="">
  <h1>Terminal Open Source</h1>
  <p><b>A free quantitative research terminal you can change.</b><br>Test your strategies on your own computer, with your own data, and keep everything at home.</p>
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-F4F0E4?style=flat-square">
  <img alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-F4F0E4?style=flat-square">
  <img alt="Windows, Mac, Linux" src="https://img.shields.io/badge/Windows%20%7C%20Mac%20%7C%20Linux-F4F0E4?style=flat-square">
  <img alt="French and English" src="https://img.shields.io/badge/fran%C3%A7ais%20%7C%20english-F4F0E4?style=flat-square">
  <p><a href="#install">Install</a> &nbsp; <a href="docs/FONCTIONS.md">Features (French)</a> &nbsp; <a href="CONTRIBUTING.md">Contribute (French)</a> &nbsp; <a href="README.md">Français</a></p>
</div>

<img src="docs/images/backtest.jpg" alt="The backtest screen">

Some trading terminals sell for thousands. This one is free, its code is open, and you can check every calculation. No account to create, no paid version, no server keeping your strategies.

The interface is in French and English: the button is at the top right.

## Install

```powershell
# Windows, PowerShell
irm https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.ps1 | iex
```

```bash
# Mac, Linux
curl -fsSL https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.sh | sh
```

Nothing to prepare: no Python, no git, no administrator password. Allow about 700 MB. The terminal opens in your browser and downloads its first free markets.

## What you can do

| | |
|---|---|
| **Create a strategy** | From a sentence, with menus, or by combining indicators. More than 2800 indicators and patterns, 1000 example strategies. |
| **Test it** | Fees, slippage, stops and targets. 30% of the history stays hidden, and you open it once, at the end. |
| **Find out if it holds** | Twelve trials, Monte Carlo, market regimes, 13 optimisers, walk-forward. |
| **Aim for a prop firm** | 404 accounts from 24 firms with their rules. The terminal searches for strategies and measures them on days never seen. |
| **Follow the markets** | Charts, official macro data, seasonality, order flow, options, correlations. |
| **Run it** | Live paper trading, Alpaca or OANDA demo accounts, Telegram and Discord alerts. |
| **Take it with you** | Export to Python, Pine Script, MQL5 and NinjaScript. |
| **Plug in your data** | 117 markets without an account, 77 crypto exchanges, brokers, data providers, CSV files. |
| **Work with an AI** | Claude, Codex or a local model can read your screen and run tests. Optional. |

The full list, in French, is in [docs/FONCTIONS.md](docs/FONCTIONS.md).

<table>
  <tr>
    <td width="50%"><img src="docs/images/verdict.jpg" alt="The verdict"><br><b>The verdict</b><br>Twelve trials, with rules written before the test.</td>
    <td width="50%"><img src="docs/images/prop.jpg" alt="Prop firm"><br><b>Prop firm</b><br>Thousands of simulated accounts, day by day.</td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/images/macro.jpg" alt="Macro"><br><b>Macro</b><br>Rates, inflation, jobs and liquidity, from official sources.</td>
    <td width="50%"><img src="docs/images/trades.jpg" alt="Trade by trade"><br><b>Trade by trade</b><br>Where the stop is too wide, where the gain was given back.</td>
  </tr>
</table>

<sub>Screenshots made with an example strategy. Results simulated on the past say nothing about future results.</sub>

## Truly open

- **MIT license.** Read the code, change it, share it and use it in your projects.
- **Everything runs at home.** Your strategies, journal and settings are files on your computer. No tracking, no account.
- **Nothing locked.** There is no paid version.
- **One improvement helps everyone.** You propose it, it is reviewed, then everyone gets it through the update button.

## A backtest that tries not to lie to you

A decision made at the close is executed at the next open. If the stop and the target fall in the same candle, the stop counts first. The costs of the market tested (spread, slippage, commission, nights) are counted by default, and the backtest shows both the gross and the net curve. A second engine, written separately, must find the same trades.

The strategies provided have no proven edge: they are starting points.

## Your keys and your orders

- Your keys stay in a file that only your user account can read. They are sent only to the service they belong to.
- The terminal can only be reached from your computer. Other sites and other machines are refused.
- No order can reach a real account. Demo accounts are off by default.

To report a flaw: [SECURITY.md](SECURITY.md).

## Contribute

A bug, an idea, a missing indicator: open an issue. To propose code, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Disclaimer

Educational tool, not investment advice. Trading carries a risk of losing capital. Past or simulated results guarantee nothing.

[MIT](LICENSE) license. Projects used and their licenses: [THIRD_PARTY.md](THIRD_PARTY.md).
