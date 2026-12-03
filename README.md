# LSTM-RL-Hybrid-Trading-System

Code for the MSc dissertation *An Automated Approach for Capital Reinforcement in Pair Trading* (University of Coimbra, 2026). It combines an LSTM classifier and a Maskable PPO agent to trade pairs of S&P 500 stocks, deciding when to enter, when to add capital to a position, when to cut it back and when to exit. The data covers 2007 to 2025 so that the models see several market regimes, including the 2007-09 financial crisis, the 2020 covid crash and recovery, and the rate hiking cycle that followed.

## The thesis in one minute

[![Watch the video: the thesis in one minute](assets/thesis-video-thumb.png)](assets/thesis-video.mp4)

*Click the image to watch the video (78 s, narrated).*

## The problem

Pair trading buys one stock and shorts another whose prices usually move together, betting that a temporary gap between them will close. It worked well for decades: Gatev et al. (2006) report average returns of about 11% a year between 1962 and 2002. Since then, as most trading became algorithmic, those returns have fallen. Do and Faff (2010) found a 57% drop from 1989 to 2002 compared with 1962 to 1988, and a further 33% drop from 2003 to 2009.

Classic pair trading rests on two assumptions that modern markets often break:

* **The spread always comes back to its mean.** In practice spreads drift, volatility spikes, and pairs stop being related at all. A strategy built on fixed z-score thresholds keeps trading as if nothing changed, and losses pile up.
* **Every trade deserves the same amount of capital.** Fixed position sizing puts as much money into a weak signal as into a strong one, and has no way to add capital when a trade is going well or to pull back when it is not.

Both assumptions feed into three decisions that every pair trading system has to make, and that a static rule makes badly:

1. **When to enter and exit.** Fixed thresholds such as "enter at ±2σ, exit at 0" assume the spread reverts within a predictable time. When it does not, the position sits open until a stop loss or a deadline closes it at a loss.
2. **When to add capital.** Reinforcing a position while the spread keeps diverging multiplies the loss. Not reinforcing when the spread is clearly turning back leaves profit on the table. A static rule that always reinforces at ±3σ cannot tell the two cases apart.
3. **How much to invest.** Too much capital in unstable periods and too little in good ones both make the strategy fragile.

The thesis asks whether a system that learns these decisions from data, instead of following fixed rules, can survive and profit across bull, bear and crisis markets while keeping pair trading's market neutrality.

## How each step answers the problem

Each step below starts with the problem it addresses and then explains the choice made.

1. **Sector filtering.** *Problem:* with about 500 stocks there are close to 125,000 possible pairs each month, and most of them would be statistical coincidences with no economic link. *Choice:* only pairs from the same GICS sector are tested. This cuts the search space and keeps pairs whose prices are driven by the same business factors. The universe at each date uses the stocks that were in the index at that time (696 distinct stocks over the period), so companies that later left the index are not dropped, which avoids survivorship bias.

2. **Rolling pair selection with cointegration and the Hurst exponent.** *Problem:* a relationship that held in the past can break at any time, and a pair that looks related may not actually revert to its mean. *Choice:* pairs are re-tested every month on a rolling 12-month formation window, so a broken relationship is caught within a month instead of at the end of a long holding period. Every pair must pass the Engle-Granger cointegration test (p < 0.05). Two of the four datasets also require a Hurst exponent below 0.5, which confirms mean-reverting behaviour; this filter removes about 37-39% of cointegrated pairs, showing that being cointegrated is not enough. The filter matters most during crises: in March and April 2020 the number of cointegrated pairs grew about four times, not because companies became more related but because the whole market was moving together.

3. **Two spread formulations.** *Problem:* the way the spread is defined changes its statistical behaviour, and there is no single right answer. *Choice:* both are tested in parallel. The price spread `P_A - βP_B` is the one used by Gatev et al. (2006), which keeps results comparable with the literature. The log spread `ln P_A - β ln P_B` approximates relative returns and keeps variance more stable when the two stocks trade at very different prices. Combined with the Hurst filter, this gives four datasets.

4. **Half life and a trading window per pair.** *Problem:* a fixed holding window (six months in Gatev et al.) ignores that some pairs revert in days and others in months. A window that is too long exposes the position to market risk; one that is too short closes trades before they converge. *Choice:* the spread is modelled as an Ornstein-Uhlenbeck process, which gives each pair's half life, the expected time for the spread to close half of its gap to the mean. Each pair trades for 4 × its half life, capped at 252 trading days. This follows Avellaneda and Lee (2010), and four half lives cover about 94% of a reversion cycle.

5. **Revalidation instead of a hard deadline.** *Problem:* closing every position when the window ends would liquidate trades that are still healthy simply because time ran out. *Choice:* when the window ends with a position open, the pair is re-tested over the formation window plus the trading window. If it is still cointegrated and stationary, the half life is recalculated and the position continues. If not, it is closed. Training on this extended horizon also means the agent sees pairs that break during the trade, so it learns how to react to them instead of only seeing well-behaved spreads.

6. **Benchmark with fixed rules.** *Problem:* without a baseline it is impossible to tell whether the learning components add anything. *Choice:* a modified distance method enters only after the spread crosses back through ±2σ (to avoid entering on a false breakout), reinforces once at ±3σ, exits at the mean, and stops out at ±4σ. A second version keeps the same rules but sizes positions using the LSTM's confidence, so the effect of the LSTM signal can be separated from the effect of the RL agent.

7. **LSTM as an interval classifier.** *Problem:* predicting the exact next value of the spread is very hard and not what the trading decision needs. What matters is which zone the spread is heading into. *Choice:* the LSTM predicts which of ten z-score intervals the spread will fall into on the next day. The interval edges match the benchmark's entry (±2σ), reinforcement (±3σ) and stop loss (±4σ) levels, so each prediction maps directly onto a trading decision, and the output probabilities also give a measure of confidence. The z-score uses a 20-day rolling mean and standard deviation lagged by one day, so it only uses past information and puts all pairs on the same scale.

8. **Weighted and unweighted LSTMs, tuned with Bayesian search.** *Problem:* z-scores are roughly Gaussian, so the two central classes hold about 55% of the samples while each extreme class holds about 1.2-1.5%. A plain classifier learns to predict the centre and misses the extremes, which is exactly where trades happen. *Choice:* every configuration is trained twice, once with the natural class distribution and once with inverse-frequency class weights in the loss. Models are selected by macro F1, which counts every class equally. Hyperparameters are searched with Optuna's TPE sampler and a median pruner, which is far cheaper than grid search for a ten-dimensional space. Four spread datasets × four time splits × two weightings gives 32 LSTMs.

9. **Splitting the problem between the LSTM and the RL agent.** *Problem:* asking one model to both read the market and decide how to trade tends to do both badly (Gao et al., 2023), and good predictions alone do not guarantee profitable trading (Fischer and Krauss, 2018). *Choice:* the LSTM only reads the spread; a Maskable PPO agent takes its outputs, along with spread statistics, the ATR of each stock, the VIX, the sector and the state of the current position (21 features in total), and decides what to do. Only the top probability and its class from each LSTM are passed on, since the other probabilities are mostly near zero and would add noise. The LSTM outputs are computed once in advance; because the LSTM only sees past data, this gives the same values as calling it live and makes RL training much faster.

10. **Eight actions with masking.** *Problem:* the agent must handle entering, reinforcing, reducing and exiting, but many actions are invalid in a given state (closing a position that does not exist, reinforcing in the opposite direction). Punishing invalid actions through the reward makes training unstable. *Choice:* the agent picks from eight actions (hold, close, open long, open short, reinforce long, reinforce short, descale long, descale short), and Maskable PPO hides the invalid ones at each step, so the agent never wastes training on them.

11. **A reward that punishes losses twice as hard.** *Problem:* the goal is good risk-adjusted return, and the Sortino ratio measures that, but it can only be computed at the end of a trading window, which gives the agent too little feedback. *Choice:* the reward at each step is the change in portfolio value, with losses multiplied by 2 to mimic the Sortino ratio's focus on downside risk, and clipped to ±0.01 so that earnings jumps do not destabilise learning. No rewards were added for entering, holding, reinforcing or staying out, and no penalty for high VIX, because each of these would push the agent towards a fixed behaviour instead of letting it learn from the features. The only penalty is a small one (-0.005) for a position that is forced closed because the pair failed revalidation.

12. **Walk-forward training on four time splits.** *Problem:* financial models easily look good by learning from the future, and a single split can make a lucky period look like skill. *Choice:* both the LSTM and the agent are trained walk forward: each fold trains on one year and validates on the next, and the agent carries its policy from one fold to the next. The final test set (30% of pairs) is never touched during training. It is built in four ways: random, random within each month, chronological, and chronological within bull and bear regimes identified with the Pagan-Sossounov algorithm. The chronological split is the closest to live trading; the random ones show whether the model benefits from having seen future regimes.

## Results in short

* With fixed position sizing, the rule-based benchmark lost money in every configuration (Sortino between -0.057 and -0.094). The RL agent was profitable in all 16 configurations (Sortino between 1.67 and 2.71).
* Most of the gain comes from exits. Under the benchmark, 43-65% of trades were forced closed at the end of the window or by the stop loss; under the RL agent, only 1-3%. The agent also raised the win rate from 48-50% to 69-76% and made the average win larger than the average loss.
* Scaling position size by LSTM confidence cut drawdown and VaR by about a third for the benchmark. For the RL agent it lowered tail risk too, but cost more in returns than it saved, because the agent already uses the LSTM confidence as an input.
* The Hurst filter helped every strategy, though less for the RL agent, which compensates by trading fewer of the weaker pairs.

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
