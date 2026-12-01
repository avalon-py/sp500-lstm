# S&P 500 Next-Day Closing Price Prediction with LSTM

Notebook: [sp500_lstm.ipynb](sp500_lstm.ipynb) | [Open in Colab](https://colab.research.google.com/drive/1fGofnLDXwQIdL4qOxGjXavcWJcMQIUGM?usp=sharing)
---

## 1. Introduction

We want to predict the next day's closing price of the S&P500, which is the aggregate value of the top 500 US Companies, using past 60 days of data. This is a real world problem that is constantly researched by Quantitative Researchers and Hedge Funds all over the world, because just having 0.51 accuracy can theoretically make infinite amount of money before the masses knows about the alpha. Which means, this demonstration will 100% give terrible results, as the market is very efficient, and all predictions has been priced in and thus will never come true. Still, it's a good fit for an LSTM/RNN because stock prices are sequential, so today's price depends on the days before it, although the returns itself are totally random (random walk theory). We'll use the MA50 (Moving Average of the closing price of the last 50 days) as a second input feature so the model can see the longer trend, not just the raw price.

## 2. Case Description

**Problem:** Given the last 60 trading days of data, predict the S&P 500 closing price on the next trading day.

**Approach:** We built two versions and compared them with a simple baseline.

- **Version 1 (price level):** the model takes the Close and the MA50 (50-day moving average) and predicts the next Close directly.
- **Version 2 (log return):** the model takes the daily log return and the gap between price and MA50 (Close / MA50 - 1), predicts the next day's log return, then converts it back to a price using the previous day's real close.
- **Baseline (naive):** tomorrow's price = today's price.

**Model:** 2 stacked LSTM layers (64 and 32 units), dropout 0.2 after each, and a Dense(1) output. Adam optimizer, MSE loss, batch size 32, up to 60 epochs with early stopping (patience 8).

## 3. Data Description

| Item | Detail |
|---|---|
| Source | Yahoo Finance, ticker is ^GSPC, downloaded with the yfinance library |
| Period | 2010-01-01 until the latest available date when the notebook was run |
| Frequency | Daily (trading days only) |
| Raw column used | Close (adjusted) |
| Window size | 60 days |

**Features**

| Feature | Formula | Used in |
|---|---|---|
| Close | closing price | V1 |
| MA50 | mean of the last 50 closes | V1 |
| ret | log(Close_t) - log(Close_t-1) | V2 |
| ma_gap | Close / MA50 - 1 | V2 |

The first 49 rows are dropped because MA50 needs 50 days of history.

**Train / test split:** the first 80% of the rows are training data and the last 20% are test data. The split is by time and the data is not shuffled. The last 10% of the training data is used as validation for early stopping.

## 4. Performance Analysis

Metrics are computed on the test set, in index points for RMSE and MAE.

| Model | RMSE | MAE | MAPE (%) | Direction acc. (%) |
|---|---|---|---|---|
| V1 LSTM (price level) | 1094.07 | 924.64 | 14.08 | 44.95 |
| V2 LSTM (log return) | 57.62 | 39.72 | 0.66 | 52.20 |
| Naive (tomorrow = today) | 58.18 | 39.93 | 0.66 | N/A |

**Analysis**

1. **V1 failed.** The scaler only saw training prices, and in the test period the index went far above that range (from about 5000 to over 7800). The model could not predict values outside what it learned, so the prediction flattened out below the real price. The direction accuracy of 44.95% is even worse than a coin flip.
2. **V2 fixed the scale problem.** Returns stay in a similar range no matter if the index is at 3000 or 7800, so the model works on the whole test period. Its RMSE went from 1094 down to 57.62.
3. **V2 is only about as good as the naive baseline.** RMSE is 57.62 vs 58.18 and MAPE is the same (0.66%). The difference is too small to count as real improvement. The plot looks very accurate, but this is because the prediction is anchored to yesterday's close and a daily change is tiny compared to the price level. Basically the model learned to predict "about the same as today".
4. **Why:** daily stock returns are mostly noise and the price is close to a random walk, so it is very hard to predict the next day from past price and MA50 only.
5. **Conclusion:** LSTM is good for sequential data, but definitely not to predict stock prices, especially on an efficient index such as the S&P500. It's shown by how terrible it performed (even on V2) where its predictive power is just on par with the naive baseline.

## 5. Coding

### Files

```
.
├── sp500_lstm.ipynb   # full notebook (V1, V2, comparison)
└── README.md
```
