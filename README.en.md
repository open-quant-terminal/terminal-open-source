<div align="center">
  <img src="docs/images/logo.svg" width="72" alt="">
  <h1>Terminal Open Source</h1>
  <p><b>The research terminal you can open, understand and change.</b><br>Free. It runs on your computer, and your work stays there.</p>
  <img alt="MIT license" src="https://img.shields.io/badge/license-MIT-F4F0E4?style=flat-square">
  <img alt="Python 3.11 or later" src="https://img.shields.io/badge/python-3.11%2B-F4F0E4?style=flat-square">
  <img alt="Windows, Mac, Linux" src="https://img.shields.io/badge/Windows%20%7C%20Mac%20%7C%20Linux-F4F0E4?style=flat-square">
  <img alt="French and English" src="https://img.shields.io/badge/fran%C3%A7ais%20%7C%20english-F4F0E4?style=flat-square">
  <p><a href="#install">Install</a> &nbsp; <a href="docs/FONCTIONS.md">Features (French)</a> &nbsp; <a href="https://discord.gg/BMWenR9JXW">Discord</a> &nbsp; <a href="README.md">Français</a></p>
</div>

<img src="docs/images/en/backtest.jpg" alt="The backtest screen">

You have a trading idea. Does it hold up, or did you just get lucky on three months of charts? A serious answer takes clean data, realistic costs and tests that try to prove you wrong. Tools that do this often sell for thousands.

This one is free and its code is open. You write your idea in one sentence, you test it, and if a number looks odd, you can go and read how it is calculated.

The interface speaks French and English, with a button at the top right.

## Install

```powershell
# Windows, PowerShell
irm https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.ps1 | iex
```

```bash
# Mac, Linux
curl -fsSL https://github.com/open-quant-terminal/terminal-open-source/releases/latest/download/install.sh | sh
```

Paste the line for your system and let it work. You don't need Python or an administrator password, just about 700 MB. The terminal opens in your browser, and the first free markets arrive in under a minute on a good connection.

### Update

1. Open your terminal and click the version number, at the very bottom right.
2. Click "Look for an update", then "Update".
3. At the end, click "Restart on the new version".

Your strategies, journal, settings and keys stay in place. If the terminal doesn't come back within a minute, close its window and open it again from your desktop. As a last resort, paste the install line for your system again, it updates too.

## What you can do

<table>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/pencil-line.svg" width="40" alt=""><br><br><b>Create</b><br>Write your idea in one sentence, paste your Pine or MQL5 script, or build it from more than 2800 indicators and patterns. 1000 example strategies to start from.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/chart-line.svg" width="40" alt=""><br><br><b>Test</b><br>Spread, slippage, commission and nights are counted by default. 30% of the history stays hidden until you decide to open it.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/shield-check.svg" width="40" alt=""><br><br><b>Check</b><br>Twelve trials, Monte Carlo, market regimes, walk-forward and 13 optimisers to see if it holds.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/trophy.svg" width="40" alt=""><br><br><b>Aim for a prop firm</b><br>404 accounts from 24 firms, with their rules. The terminal generates strategies and judges them on days never seen.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/globe.svg" width="40" alt=""><br><br><b>Follow the markets</b><br>Charts, official macro data, seasonality, order book, options and correlations.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/radio.svg" width="40" alt=""><br><br><b>Run it</b><br>Live, with paper money. You can connect plenty of platforms, including cTrader, TradeLocker, Capital.com, Tradovate and 77 crypto exchanges.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="33%" valign="top"><br><img src="docs/images/icons/file-code.svg" width="40" alt=""><br><br><b>Export it</b><br>Your strategy comes out in Python, Pine Script, MQL5 or NinjaScript.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/plug.svg" width="40" alt=""><br><br><b>Plug in your data</b><br>117 markets without creating an account. Add your broker, your data provider or your CSV files.<br><br></td>
    <td width="33%" valign="top"><br><img src="docs/images/icons/bot.svg" width="40" alt=""><br><br><b>Add an AI</b><br>If you want one. It reads your screen and runs tests, and a model running at home works too.<br><br></td>
  </tr>
</table>

Every screen is described, in French, in [the list of features](docs/FONCTIONS.md), and the state of each connection in [the data page](docs/CONNEXIONS.md).

## What it looks like

<table>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/en/create.jpg"><img src="docs/images/en/create.jpg" alt="One sentence, one strategy"></a><br><br><b>One sentence, one strategy</b><br>You write what you want or paste your script, the terminal turns it into clear rules. You read them, then you test.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/en/generator.jpg"><img src="docs/images/en/generator.jpg" alt="The strategy generator"></a><br><br><b>The strategy generator</b><br>It builds 500 in one go, keeps the best and replays them on days they have never seen.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/en/indicators.jpg"><img src="docs/images/en/indicators.jpg" alt="2842 indicators and patterns"></a><br><br><b>2842 indicators and patterns</b><br>Each one drawn on your data. One click and it goes on your chart.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/en/prop.jpg"><img src="docs/images/en/prop.jpg" alt="The prop firm simulator"></a><br><br><b>The prop firm simulator</b><br>Thousands of challenges replayed day by day, with the real rules of the account and the size to take.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/en/verdict.jpg"><img src="docs/images/en/verdict.jpg" alt="The verdict"></a><br><br><b>The verdict</b><br>Twelve trials, and rules set before the test. Good, doubt or fail.<br><br></td>
    <td width="50%" valign="top"><a href="docs/images/en/macro.jpg"><img src="docs/images/en/macro.jpg" alt="Macro"></a><br><br><b>Macro</b><br>Rates, inflation, jobs and liquidity, straight from official sources.<br><br></td>
  </tr>
</table>

<sub>Screenshots made with an example strategy. These results are simulated on the past and say nothing about future results.</sub>

## Truly open

<table>
  <tr>
    <td width="50%" valign="top"><br><img src="docs/images/icons/scale.svg" width="40" alt=""><br><br><b>MIT license</b><br>Read the code, change it, share it and use it in your own projects.<br><br></td>
    <td width="50%" valign="top"><br><img src="docs/images/icons/house.svg" width="40" alt=""><br><br><b>Everything stays at home</b><br>Strategies, journal and settings are files on your computer. There is no account to create and nobody tracks what you do.<br><br></td>
  </tr>
  <tr></tr>
  <tr>
    <td width="50%" valign="top"><br><img src="docs/images/icons/lock-open.svg" width="40" alt=""><br><br><b>Nothing locked</b><br>There is no paid version. What you see, you can use.<br><br></td>
    <td width="50%" valign="top"><br><img src="docs/images/icons/git-pull-request.svg" width="40" alt=""><br><br><b>We improve it together</b><br>You propose a change, it is reviewed, then everyone gets it through the update button.<br><br></td>
  </tr>
</table>

## A backtest that tries not to lie to you

When a decision is made at the close, the order goes out at the next open. If the stop and the target fall in the same candle, the stop counts first. You see the gross curve next to the curve after costs, and a second engine, written separately, must find the same trades.

The strategies provided are starting points, none has a proven edge.

## Your keys and your orders

Your keys stay in a file that only your user account can read, and are sent only to the service they belong to. The terminal answers only your own computer.

As for orders, nothing can reach a real account. The terminal can only place orders on Alpaca and OANDA demo accounts, and that option is off by default.

Found a flaw? Here is [how to report it](SECURITY.md).

## Take part

A bug, an idea, a missing indicator, [open an issue](https://github.com/open-quant-terminal/terminal-open-source/issues) or come and talk about it on [Discord](https://discord.gg/BMWenR9JXW). To propose code, the steps are in [the contribution guide](CONTRIBUTING.md).

<sub>Educational tool, not investment advice. Trading carries a risk of losing capital, and past or simulated results guarantee nothing. [MIT](LICENSE) license, projects used and their licenses in [THIRD_PARTY.md](THIRD_PARTY.md).</sub>
