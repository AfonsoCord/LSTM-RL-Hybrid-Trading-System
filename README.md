# LSTM-RL-Hybrid-Trading-System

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

Folders are organized by stage of the pipeline, in the order the workflow above runs.

* `data_preparation/` `tratamentodados.ipynb` collects and treats the raw price data for the full 2007-2025 universe.
* `pair_selection/` `PositionSizingHRP.ipynb` and `benchmarkmodels.ipynb` cover cointegration and OU based half life estimation and benchmark classic trading rules against the selected pairs; `teste.ipynb` is exploratory scratch work on cointegration testing.
* `lstm/` `LSTM.ipynb`, `LSTMTreino.ipynb`, `LSTMTreinoWeights.ipynb`, `LSTMTreinofinal.ipynb` train and evaluate the spread classification LSTMs.
* `reinforcement_learning/` `ReinforcementLearning.ipynb`, `ReinforcementLearningFinal.ipynb`, `ReforcoSimples.ipynb`, `simpleDoubleDown.ipynb`, `dynamicstoplosses.ipynb` are the RL agent experiments and variants.
* `core/` the production pipeline: `precompute_features.py` builds per-pair feature files from raw price data, including cointegration tests, half life estimation, and LSTM feature extraction; `pair_trading_env_teste3.py` is the `gymnasium.Env` implementing the pair trading environment; `treinar_modelo_longo.py` runs walk forward continual training of the MaskablePPO agent; `optuna_masked_ppo_teste3.py` is the Optuna hyperparameter search over the RL agent, with pruning and Pareto trial selection.
* `analysis/` evaluation and plotting scripts run directly against the trained models and precomputed features, including `avaliar_pareto_test.py`, `analisar_*.py`, `plot_*.py`, and `extract_rl_*.py`.
* `scripts/` small one off utilities used during data preparation, such as half life patching and beta recalculation.
* `assets/` sector reference data and analysis plots.

Every notebook's first cell changes the working directory to the repository root if it is not already there, so relative data paths (`data/`, `Spreads/`, `TodosComputedFeatures/`, `models/`, etc.) keep working regardless of which subfolder the notebook lives in.

## Setup

Raw price data, precomputed features, trained models, and large intermediate artifacts are not included in this repository. An Alpha Vantage API key is required for parts of the data pipeline, set through an environment variable:

```
ALPHAVANTAGE_API_KEY=your_key_here
```

See `.env.example`.
