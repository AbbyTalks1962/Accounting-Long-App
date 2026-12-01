# Long-Only Equity Screening Lab

A Streamlit educational app that screens a US-listed stock universe using the requested long-only method, displays selected companies, provides company research and financial statements, and runs a historical-price comparison.

## Screening methodology

1. Calculate STA = (net income - operating cash flow) / total assets from the latest available SEC-derived fundamentals.
2. Exclude companies with missing STA. Remove the 50% with the highest STA; the lower-STA half advances.
3. Among companies with both valuation metrics, rank P/E and Enterprise Yield separately in descending order (rank 1 = highest value).
4. Average the two ranks and select the top 15% of rankable companies (lowest average rank).

The requested higher-is-better P/E convention is implemented, but it is not the usual value-investing interpretation. Negative/non-positive P/E values are treated as unavailable. P/E and Enterprise Yield may be proxies depending on source fields. Enterprise Yield is EBIT / Enterprise Value; where direct EV is unavailable, the app estimates EV only when required components exist. The P/E proxy uses public float divided by positive net income and should not be mistaken for a fully verified market-cap-based trailing P/E.

## Data-source priority

- **Yahoo Finance is the primary source for selected-company research:** the Company Research tab retrieves the available business profile, annual and quarterly income statements, balance sheets and cash-flow statements through `yfinance`. Yahoo Finance also supplies adjusted historical prices for the backtest. Data is requested only for a company the user selects, rather than making thousands of requests when the app opens.
- **Google Finance is supplemental:** each company profile includes a Google Finance lookup. When Yahoo Finance does not return a company description, profile field or statement, the app displays a Google Finance link so the user can manually cross-check or look for additional information.
- **Important Google Finance limitation:** Google does not provide a supported public API for this Streamlit app to automatically retrieve full financial statements or historical quotes. The app therefore does not scrape Google Finance or claim that Google data has automatically filled a missing Yahoo field. A Google Finance link is a manual research fallback, not an imported data value.
- **Screening fundamentals remain separate:** the broad-universe STA, P/E and Enterprise Yield screening calculations use the latest available SEC-derived dataset from [JANalytics US stock universe](https://github.com/JANalytics/us-stock-universe). This avoids making individual Yahoo requests for the entire universe and keeps the source of each screening metric explicit.

Yahoo Finance access through `yfinance` is unofficial and may be rate-limited or unavailable. Statement coverage, line items, units and reporting periods vary by ticker. Verify values and reporting dates before using them in coursework. Missing values are not fabricated.

## Backtesting limitation

The backtest applies historical adjusted prices to the companies selected by today's screen. It does not reconstruct which stocks would have passed the screen at each historical date. Because the screen uses latest available fundamentals and a current listed-company universe, results have look-ahead and survivorship bias. Treat it as a historical-price illustration, not a valid point-in-time strategy backtest.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app requires internet access to retrieve the company universe and selected-company research data. Yahoo Finance downloads may fail intermittently; Google Finance supplemental lookups open in a browser and are not automatically imported.
