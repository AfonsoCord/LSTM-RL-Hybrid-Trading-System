# RL Pair Trading Thesis

A hybrid LSTM and reinforcement learning system for statistical arbitrage pair trading on S&P 500 stocks, trained walk forward on data from 2007 to 2025. That period was chosen deliberately to expose the models to several distinct market regimes, including the 2007-09 financial crisis, the 2020 covid crash and recovery, and the more recent rate hiking cycle.

## Workflow

1. **Universe and sector filtering.** Start from the historical S&P 500 constituents and group them by GICS sector, since pair trading candidates are restricted to stocks within the same sector to keep the economic rationale behind the spread meaningful.
2. **Pair selection via cointegration and stationarity.** Within each sector, test candidate pairs for cointegration and stationarity of the resulting spread across the full 2007-2025 window, so the pairs selected are the ones that held a stable long run relationship across every regime in the data, not just a lucky sub period.
3. **Half life estimation.** For each cointegrated pair, fit an Ornstein-Uhlenbeck process to the spread to estimate its half life, the expected time for the spread to revert halfway back to its mean. This follows the mean reversion framework used in Avellaneda and Lee's pairs trading work, but with one key difference: instead of a fixed 30 day trading window as in their original setup, the trading window here is set dynamically to 4 times each pair's estimated half life, so every pair trades on a horizon calibrated to its own mean reversion speed rather than a one size fits all window.
4. **LSTM spread classification with Bayesian optimization.** A Bayesian hyperparameter search is run to train 32 LSTM models, covering every combination of 4 temporal train/validation/test splits, 4 spread formulations, and a weighted versus unweighted variant of each, so the best configuration is chosen per split and spread type rather than assumed upfront.
5. **Feature handoff to the RL agent.** The predictions and internal representations from the best LSTM per configuration are used as input features for a reinforcement learning agent, which learns the entry, exit, and position sizing decisions on top of the LSTM's spread signal.
6. **Walk forward RL training.** A MaskablePPO agent is trained continually across expanding window yearly folds, so the policy is always evaluated on data that is strictly after the years it was trained on.

## Technologies

Python, PyTorch, Gymnasium, Stable-Baselines3 (MaskablePPO), Optuna, statsmodels, pandas, NumPy, yfinance.

## Contents

* `precompute_features.py` builds per-pair feature files from raw price data, including cointegration tests, half life estimation, and LSTM feature extraction.
* `pair_trading_env_teste3.py` the `gymnasium.Env` implementing the pair trading environment used by the RL agent.
* `treinar_modelo_longo.py` walk forward continual training of the MaskablePPO agent across expanding yearly folds.
* `optuna_masked_ppo_teste3.py` Optuna hyperparameter search over the RL agent, with pruning and Pareto trial selection.
* `LSTM*.ipynb` LSTM training and evaluation notebooks for the spread classification stage.
* `ReinforcementLearning*.ipynb`, `ReforcoSimples.ipynb`, `simpleDoubleDown.ipynb`, `dynamicstoplosses.ipynb` reinforcement learning experiments and variants.
* `avaliar_pareto_test.py`, `analisar_*.py`, `plot_*.py` ad hoc evaluation and analysis scripts, run directly rather than through a test runner.

## Setup

Raw price data, precomputed features, trained models, and large intermediate artifacts are not included in this repository. An Alpha Vantage API key is required for parts of the data pipeline, set through an environment variable:

```
ALPHAVANTAGE_API_KEY=your_key_here
```

See `.env.example`.
