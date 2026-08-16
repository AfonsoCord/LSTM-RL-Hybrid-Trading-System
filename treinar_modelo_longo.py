import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import numpy as np
import torch
import json
import os
import sys
import time
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import KVWriter
from pair_trading_env_teste3 import PairTradingEnvTeste3, load_datasets_from_precomputed, compute_norm_stats, SEQ_LEN


class _MetricCapture(KVWriter):
    """Captura métricas train/ do logger SB3 antes do dump limpar name_to_value."""
    def __init__(self):
        self.last: dict = {}

    def write(self, key_values: dict, _key_excluded: dict, _step: int = 0) -> None:
        for k, v in key_values.items():
            if k.startswith("train/"):
                self.last[k] = v

    def close(self) -> None:
        pass


class _Tee:
    """Escreve simultaneamente para stdout e para um ficheiro de log."""
    def __init__(self, path: str):
        self._file = open(path, "w", encoding="utf-8", buffering=1)
        self._stdout = sys.stdout
        sys.stdout = self

    def write(self, data):
        self._stdout.write(data)
        self._file.write(data)

    def flush(self):
        self._stdout.flush()
        self._file.flush()

    def close(self):
        sys.stdout = self._stdout
        self._file.close()


# ── Configuração ───────────────────────────────────────────────────────────────

# opções: "SpreadsTreinoUpdated", "SpreadsWithoutHurstUpdated", "LogSpreadsTreinoUpdated", "LogSpreadsWithoutHurstTreinoUpdated"
SPREAD_TYPE      = "LogSpreadsTreinoUpdated"
TESTE_ID         = "Teste3"
FEATURES_DIR     = os.path.join("TodosComputedFeatures", TESTE_ID)
RESULTS_DIR      = os.path.join("resultadosRLfinalComDescend", f"{TESTE_ID}_{SPREAD_TYPE}_run9")
TRAIN_TIMESTEPS  = 5_000_000
N_ENVS           = 8
EVAL_FREQ        = 500_000   # avaliar todos os pares val cada 500k steps
PATIENCE         = 200         # early stopping: 5 avaliações sem melhoria = 2.5M steps
RISK_FREE_RATE_DAILY = 0.0  # estratégia market-neutral: benchmark é 0, não taxa livre de risco

# Hiperparâmetros fixos — SB3 defaults + ajustes literatura para episódios curtos
# Referências: Raffin et al. (2021) JMLR; Schulman et al. (2017); Andrychowicz et al. (2021) ICLR
HPARAMS = dict(
    learning_rate     = 3e-4,   # SB3 default, robusto para a maioria dos ambientes
    n_steps           = 2048,    # ~68 episódios de 30 steps por env por rollout
    batch_size        = 256,    # minibatch maior que default para ambientes ruidosos
    n_epochs          = 10,     # SB3 default
    gamma             = 0.997,  # episódios longos (dataset inteiro, MAX_HOLDING=252); Nie et al. (2021) recomendam γ∈[0.995,0.999]
    gae_lambda        = 0.95,   # SB3 default
    clip_range        = 0.1,    # SB3 default — conservador, evita updates destrutivos
    ent_coef          = 0.005,  # valor inicial; decai via schedule (ver ENT_COEF_*)
    vf_coef           = 0.5,    # SB3 default
    max_grad_norm     = 0.5,    # SB3 default
    normalize_advantage = True, # sempre benéfico com recompensas financeiras ruidosas
)
NET_ARCH = dict(pi=[64, 64], vf=[64, 64])  # proporcional a 18 features

# Entropy schedule: decay linear de ENT_COEF_INITIAL → ENT_COEF_FINAL ao longo do treino.
# Calibrado para que o custo de entropia (ent_coef × ln(6)) seja subordinado ao reward típico
# (~0.001/step com MTM). Andrychowicz et al. (2021) ICLR; Huang et al. (2022) NeurIPS FinRL.
ENT_COEF_INITIAL = 0.008  # subordinado ao reward típico — exploração sem dominar o sinal
ENT_COEF_FINAL   = 0.001   # 0.001 × ln(6) ≈ 0.0018 ≈ 1.8× reward/step — permite convergência

# Walk-forward: budget total fixo dividido pelo nº real de folds
# → todos os testes treinam o mesmo nº total de steps (17M), justo independentemente dos folds
WF_TOTAL_BUDGET = 17_000_000   # 17 folds × 1M = budget de referência (Teste1/Teste2)
WF_TIMESTEPS    = 1_000_000    # substituído dinamicamente após contar os folds
# ── Métricas ───────────────────────────────────────────────────────────────────

def calcular_sortino(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - RISK_FREE_RATE_DAILY
    # Definição padrão (Sortino, 1994): denominador sobre TODOS os períodos
    downside_std = np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2))
    if downside_std < 1e-8:
        return float(np.mean(excess) * np.sqrt(252)) if np.mean(excess) > 0 else 0.0
    return float(np.mean(excess) / downside_std * np.sqrt(252))


def calcular_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - RISK_FREE_RATE_DAILY
    std = np.std(excess)
    if std < 1e-8:
        return 0.0
    return float(np.mean(excess) / std * np.sqrt(252))


def calcular_max_drawdown(equity_curve: np.ndarray) -> float:
    if len(equity_curve) < 2:
        return 0.0
    rolling_max = np.maximum.accumulate(equity_curve)
    drawdowns = (equity_curve - rolling_max) / np.where(rolling_max > 0, rolling_max, 1.0)
    return float(np.min(drawdowns))


def calcular_roi_cagr(roi_list: list, steps_list: list):
    """ROI médio e CAGR a partir da ROI média e duração média dos episódios.

    Não se faz média de CAGR por episódio (instável: episódios com poucos steps
    e qualquer ROI positivo dão CAGR astronómico). Em vez disso computa-se um
    único CAGR sobre a ROI média e a duração média.
    """
    if not roi_list:
        return 0.0, 0.0
    avg_roi  = float(np.mean(roi_list))
    valid_s  = [s for s in steps_list if s > 0]
    if not valid_s:
        return avg_roi, 0.0
    avg_years = float(np.mean(valid_s)) / 252.0
    if avg_years > 1e-4 and (1.0 + avg_roi) > 0:
        avg_cagr = (1.0 + avg_roi) ** (1.0 / avg_years) - 1.0
    elif avg_years > 1e-4:
        avg_cagr = -1.0
    else:
        avg_cagr = 0.0
    return avg_roi, avg_cagr


def calcular_var_cvar(returns: np.ndarray, confidence: float = 0.95):
    """VaR e CVaR históricos ao nível confidence, sobre retornos por-trade."""
    if len(returns) < 2:
        return 0.0, 0.0
    threshold = np.percentile(returns, (1 - confidence) * 100)
    var = float(-threshold)
    tail = returns[returns <= threshold]
    cvar = float(-np.mean(tail)) if len(tail) > 0 else var
    return var, cvar


# ── Callback leve para folds WF (só entropy schedule) ─────────────────────────

class EntropyScheduleCallback(BaseCallback):
    def __init__(self, total_timesteps: int):
        super().__init__(verbose=0)
        self._total_timesteps = total_timesteps

    def _on_step(self) -> bool:
        progress = min(self.num_timesteps / self._total_timesteps, 1.0)
        self.model.ent_coef = ENT_COEF_INITIAL + (ENT_COEF_FINAL - ENT_COEF_INITIAL) * progress
        return True


# ── Callback de avaliação ──────────────────────────────────────────────────────

class EvalCallback(BaseCallback):
    """Avalia no conjunto completo de val e guarda o melhor checkpoint."""

    def __init__(self, datasets_val: dict, eval_freq: int = EVAL_FREQ,
                 best_model_path: str = None, patience: int = PATIENCE,
                 metric_capture: "_MetricCapture" = None,
                 total_timesteps: int = None,
                 norm_stats: dict = None):
        super().__init__(verbose=0)
        self.datasets_val    = datasets_val
        self.keys_val        = list(datasets_val.keys())
        self.eval_freq       = eval_freq
        self.best_model_path = best_model_path
        self.patience        = patience
        self.metric_capture  = metric_capture
        self.norm_stats      = norm_stats
        self._total_timesteps = total_timesteps or TRAIN_TIMESTEPS
        self._steps_since_eval        = 0
        self._best_sortino            = -np.inf
        self._evals_without_improvement = 0
        self._n_resets                = 0
        self._should_stop             = False

    def _on_training_start(self) -> None:
        if self.metric_capture is not None:
            self.model.logger.output_formats.append(self.metric_capture)

    def _on_step(self) -> bool:
        # Entropy schedule: decay linear ao longo do treino
        progress = min(self.num_timesteps / self._total_timesteps, 1.0)
        self.model.ent_coef = ENT_COEF_INITIAL + (ENT_COEF_FINAL - ENT_COEF_INITIAL) * progress

        self._steps_since_eval += self.training_env.num_envs
        if self._steps_since_eval >= self.eval_freq:
            self._steps_since_eval = 0
            self._avaliar()
            if self._should_stop:
                return False
        return True

    def _avaliar(self):
        t0 = time.time()
        all_mdd = []
        all_trade_rets = []  # retornos por-trade: pnl / initial_balance
        wins = losses = 0
        holding_steps_list, trades_per_ep = [], []
        pnl_list, forced_list = [], []
        action_counts = np.zeros(8, dtype=np.int64)
        roi_list, steps_list = [], []

        for key in self.keys_val:
            env = PairTradingEnvTeste3(datasets={key: self.datasets_val[key]}, norm_stats=self.norm_stats)
            env = ActionMasker(env, lambda e: e.action_masks())
            obs, _ = env.reset()
            done = False
            inner = env.unwrapped
            initial_bal = inner.initial_balance
            equity_curve = [inner.balance]

            while not done:
                masks = env.action_masks()
                action, _ = self.model.predict(obs, action_masks=masks, deterministic=True)
                action = int(action)
                action_counts[action] += 1
                obs, _, done, truncated, _ = env.step(action)
                step_idx = min(inner.current_step, inner.end_step)
                p1, p2 = inner._preco(step_idx)
                equity_curve.append(inner.balance + inner.compute_unrealized(p1, p2))
                if truncated:
                    break
            env.close()

            equity = np.array(equity_curve, dtype=np.float64)
            if len(equity) > 1 and np.all(np.isfinite(equity)):
                all_mdd.append(calcular_max_drawdown(equity))
                roi_list.append((equity[-1] - initial_bal) / max(initial_bal, 1.0))
                steps_list.append(len(equity) - 1)

            for trade in inner.trade_history:
                if trade["pnl"] > 0:
                    wins += 1
                else:
                    losses += 1
                holding_steps_list.append(trade["holding_steps"])
                pnl_list.append(trade["pnl"])
                forced_list.append(trade.get("forcado", False))
                # retorno por-trade normalizado; Sortino/Sharpe sobre trades, não steps
                all_trade_rets.append(trade["pnl"] / max(initial_bal, 1.0))
            trades_per_ep.append(len(inner.trade_history))

        if not all_trade_rets:
            return

        trade_ret_arr = np.array(all_trade_rets, dtype=np.float64)
        trade_ret_arr = trade_ret_arr[np.isfinite(trade_ret_arr)]  # remove NaN/Inf de pares sem dados
        # Anualizacao baseada na frequencia real de trades observada:
        # n_trades_por_ano = n_trades_total / (total_steps / 252)
        # 252/avg_hold sobrestima quando o agente nao negocia continuamente.
        total_episode_steps = sum(steps_list) if steps_list else 252
        n_trades_per_yr = len(trade_ret_arr) / max(total_episode_steps / 252.0, 1e-8)
        excess          = trade_ret_arr  # RF = 0
        ds              = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
        sortino = (float(np.mean(excess) / ds * np.sqrt(n_trades_per_yr))
                   if ds > 1e-8 else
                   (float(np.mean(excess) * np.sqrt(n_trades_per_yr)) if np.mean(excess) > 0 else 0.0))
        std    = float(np.std(excess))
        sharpe = float(np.mean(excess) / std * np.sqrt(n_trades_per_yr)) if std > 1e-8 else 0.0
        mdd          = abs(float(np.min(all_mdd))) if all_mdd else 0.0  # pior episódio, não mediana
        win_rate   = wins / max(wins + losses, 1)
        avg_hold   = float(np.mean(holding_steps_list)) if holding_steps_list else 0.0
        avg_trades = float(np.mean(trades_per_ep))
        total_act  = max(action_counts.sum(), 1)
        act_pct    = action_counts / total_act
        elapsed    = time.time() - t0

        wins_pnl   = [p for p in pnl_list if p > 0]
        losses_pnl = [p for p in pnl_list if p <= 0]
        avg_win    = float(np.mean(wins_pnl))  if wins_pnl  else 0.0
        avg_loss   = float(np.mean(losses_pnl)) if losses_pnl else 0.0
        pct_forced = sum(forced_list) / max(len(forced_list), 1)

        avg_roi, avg_cagr = calcular_roi_cagr(roi_list, steps_list)
        calmar = avg_cagr / mdd if mdd > 1e-8 else (float("inf") if avg_cagr > 0 else 0.0)
        var_95, cvar_95 = calcular_var_cvar(trade_ret_arr)

        step = self.num_timesteps
        self.logger.record("eval/sortino",           sortino)
        self.logger.record("eval/sharpe",            sharpe)
        self.logger.record("eval/mdd",               mdd)
        self.logger.record("eval/win_rate",          win_rate)
        self.logger.record("eval/avg_holding_steps", avg_hold)
        self.logger.record("eval/avg_trades_per_ep", avg_trades)
        self.logger.record("eval/avg_win_pnl",       avg_win)
        self.logger.record("eval/avg_loss_pnl",      avg_loss)
        self.logger.record("eval/pct_forced_close",  pct_forced)
        self.logger.record("eval/roi",               avg_roi)
        self.logger.record("eval/cagr",              avg_cagr)
        self.logger.record("eval/calmar",            calmar)
        self.logger.record("eval/var_95",            var_95)
        self.logger.record("eval/cvar_95",           cvar_95)
        for i, name in enumerate(["wait", "close", "s1l2", "s2l1", "ds1l2", "ds2l1", "desc_s1l2", "desc_s2l1"]):
            self.logger.record(f"eval/action_{name}", float(act_pct[i]))
        self.logger.dump(step)

        total_trades = wins + losses
        print(
            f"\n  [step {step:>8d}] Sortino={sortino:+.3f} Sharpe={sharpe:+.3f} "
            f"MDD={mdd:.4%} WR={win_rate:.1%} "
            f"AvgHold={avg_hold:.1f}steps Trades/ep={avg_trades:.2f} TotalTrades={total_trades}  "
            f"({elapsed/60:.1f}min avaliação)"
        )
        print(
            f"               ROI={avg_roi:+.4%} CAGR={avg_cagr:+.4%} Calmar={calmar:+.3f} "
            f"VaR95={var_95:.4%} CVaR95={cvar_95:.4%}  [VaR/CVaR per-trade]"
        )
        print(
            f"               PnL: avg_win={avg_win:+.2f}$ avg_loss={avg_loss:+.2f}$ "
            f"forced={pct_forced:.1%}"
        )
        print(
            f"               Acções: wait={act_pct[0]:.1%} close={act_pct[1]:.1%} "
            f"s1l2={act_pct[2]:.1%} s2l1={act_pct[3]:.1%} "
            f"ds1l2={act_pct[4]:.1%} ds2l1={act_pct[5]:.1%} "
            f"desc_s1l2={act_pct[6]:.1%} desc_s2l1={act_pct[7]:.1%}"
        )
        m = self.metric_capture.last if self.metric_capture else {}
        pg_loss  = m.get("train/policy_gradient_loss", float("nan"))
        val_loss = m.get("train/value_loss",           float("nan"))
        entropy  = m.get("train/entropy_loss",         float("nan"))
        print(f"               PPO: pg_loss={pg_loss:.4f} val_loss={val_loss:.4f} entropy={entropy:.4f}")

        # Guardar melhor modelo e early stopping com reset-to-best
        if sortino > self._best_sortino:
            self._best_sortino = sortino
            self._evals_without_improvement = 0
            if self.best_model_path is not None:
                self.model.save(self.best_model_path)
                print(f"               >>> Melhor modelo guardado (Sortino={sortino:+.3f})")
        else:
            self._evals_without_improvement += 1

            # Reset-to-best na 2ª avaliação sem melhoria (máximo 1 reset)
            if (self._evals_without_improvement == 2
                    and self._n_resets < 1
                    and self.best_model_path is not None
                    and os.path.exists(f"{self.best_model_path}.zip")):
                temp = MaskablePPO.load(self.best_model_path, device=self.model.device)
                self.model.policy.load_state_dict(temp.policy.state_dict())
                del temp
                opt = self.model.policy.optimizer
                opt.state.clear()
                for pg in opt.param_groups:
                    pg["lr"] *= 0.5
                new_lr = opt.param_groups[0]["lr"]
                self._evals_without_improvement = 0
                self._n_resets += 1
                print(f"               >>> Reset-to-best, novo LR={new_lr:.2e}")

            elif self._evals_without_improvement >= self.patience:
                print(
                    f"               >>> Early stopping após {self.patience} avaliações "
                    f"sem melhoria (melhor Sortino={self._best_sortino:+.3f})"
                )
                self._should_stop = True


# ── Ambiente ───────────────────────────────────────────────────────────────────

def _make_env(datasets, norm_stats=None):
    def _init():
        env = PairTradingEnvTeste3(datasets=datasets, random_start=False, norm_stats=norm_stats)
        env = ActionMasker(env, lambda e: e.action_masks())
        return env
    return _init


def _make_vec_env(datasets, n_envs, norm_stats=None):
    return DummyVecEnv([_make_env(datasets, norm_stats=norm_stats) for _ in range(n_envs)])


def _avaliar_conjunto(model, datasets, label="test", norm_stats=None):
    """Avalia o modelo num conjunto completo de dados."""
    keys = list(datasets.keys())
    all_trade_rets, all_mdd = [], []
    holding_steps_list, trades_per_ep = [], []
    pnl_list, forced_list = [], []
    wins = losses = 0
    action_counts = np.zeros(8, dtype=np.int64)
    roi_list, steps_list = [], []
    all_trades = []
    t0 = time.time()

    for key in keys:
        env = PairTradingEnvTeste3(datasets={key: datasets[key]}, norm_stats=norm_stats)
        env = ActionMasker(env, lambda e: e.action_masks())
        obs, _ = env.reset()
        done = False
        inner = env.unwrapped
        initial_bal = inner.initial_balance
        equity_curve = [inner.balance]

        try:
            while not done:
                masks = env.action_masks()
                action, _ = model.predict(obs, action_masks=masks, deterministic=True)
                action = int(action)
                action_counts[action] += 1
                obs, _, done, truncated, _ = env.step(action)
                step_idx = min(inner.current_step, inner.end_step)
                p1, p2 = inner._preco(step_idx)
                equity_curve.append(inner.balance + inner.compute_unrealized(p1, p2))
                if truncated:
                    break
        except Exception:
            pass
        env.close()

        equity = np.array(equity_curve, dtype=np.float64)
        if len(equity) > 1 and np.all(np.isfinite(equity)):
            all_mdd.append(calcular_max_drawdown(equity))
            roi_list.append((equity[-1] - initial_bal) / max(initial_bal, 1.0))
            steps_list.append(len(equity) - 1)

        for trade in inner.trade_history:
            ret = trade["pnl"] / max(initial_bal, 1.0)
            all_trade_rets.append(ret)
            holding_steps_list.append(trade["holding_steps"])
            pnl_list.append(trade["pnl"])
            forced_list.append(trade.get("forcado", False))
            if trade["pnl"] > 0:
                wins += 1
            else:
                losses += 1
            data_ent = trade.get("data_entrada", "")
            all_trades.append({
                "par":                    trade.get("par", key),
                "spread_type":            trade.get("spread_type", ""),
                "tipo":                   trade.get("tipo", ""),
                "posicao":                int(trade.get("posicao", 0)),
                "data_entrada":           data_ent,
                "data_saida":             trade.get("data_saida", ""),
                "ano":                    data_ent[:4] if len(data_ent) >= 4 else "",
                "pnl":                    round(float(trade["pnl"]), 4),
                "ret_pct":                round(float(trade["pnl"]) / max(initial_bal, 1.0), 6),
                "holding_steps":          int(trade["holding_steps"]),
                "forcado":                bool(trade.get("forcado", False)),
                # z-score
                "z_entrada":              round(float(trade.get("entrada_z_score", 0.0)), 4),
                "z_saida":                round(float(trade.get("saida_z_score",   0.0)), 4),
                # preços
                "preco_entrada_ticker1":  round(float(trade.get("preco_entrada_ticker1", 0.0)), 4),
                "preco_entrada_ticker2":  round(float(trade.get("preco_entrada_ticker2", 0.0)), 4),
                "preco_saida_ticker1":    round(float(trade.get("preco_saida_ticker1",   0.0)), 4),
                "preco_saida_ticker2":    round(float(trade.get("preco_saida_ticker2",   0.0)), 4),
                # LSTM confidence na entrada
                "conf_uw_entrada":        round(float(trade.get("entrada_conf_uw", 0.0)), 4),
                "conf_w_entrada":         round(float(trade.get("entrada_conf_w",  0.0)), 4),
                # volatilidade do spread na entrada
                "spread_vol_entrada":     round(float(trade.get("entrada_spread_vol", 0.0)), 4),
            })
        trades_per_ep.append(len(inner.trade_history))

    if not all_trade_rets:
        print(f"  {label}: sem dados")
        return {"sortino": 0.0, "mdd": 0.0, "roi": 0.0, "cagr": 0.0,
                "calmar": 0.0, "var_95": 0.0, "cvar_95": 0.0}

    trade_ret_arr   = np.array(all_trade_rets, dtype=np.float64)
    trade_ret_arr   = trade_ret_arr[np.isfinite(trade_ret_arr)]  # remove NaN/Inf de pares sem dados
    total_episode_steps = sum(steps_list) if steps_list else 252
    n_trades_per_yr = len(trade_ret_arr) / max(total_episode_steps / 252.0, 1e-8)
    excess          = trade_ret_arr
    ds              = float(np.sqrt(np.mean(np.minimum(excess, 0.0) ** 2)))
    sortino = (float(np.mean(excess) / ds * np.sqrt(n_trades_per_yr))
               if ds > 1e-8 else
               (float(np.mean(excess) * np.sqrt(n_trades_per_yr)) if np.mean(excess) > 0 else 0.0))
    std    = float(np.std(excess))
    sharpe = float(np.mean(excess) / std * np.sqrt(n_trades_per_yr)) if std > 1e-8 else 0.0
    mdd         = abs(float(np.min(all_mdd))) if all_mdd else 0.0
    win_rate    = wins / max(wins + losses, 1)
    avg_hold    = float(np.mean(holding_steps_list)) if holding_steps_list else 0.0
    avg_trades  = float(np.mean(trades_per_ep))
    total_trades = wins + losses
    total_act   = max(action_counts.sum(), 1)
    act_pct     = action_counts / total_act
    wins_pnl    = [p for p in pnl_list if p > 0]
    losses_pnl  = [p for p in pnl_list if p <= 0]
    avg_win     = float(np.mean(wins_pnl))  if wins_pnl  else 0.0
    avg_loss    = float(np.mean(losses_pnl)) if losses_pnl else 0.0
    pct_forced  = sum(forced_list) / max(len(forced_list), 1)
    elapsed     = time.time() - t0

    avg_roi, avg_cagr = calcular_roi_cagr(roi_list, steps_list)
    calmar = avg_cagr / mdd if mdd > 1e-8 else (float("inf") if avg_cagr > 0 else 0.0)
    var_95, cvar_95 = calcular_var_cvar(trade_ret_arr)

    print(
        f"\n  [{label}] Sortino={sortino:+.3f} Sharpe={sharpe:+.3f} "
        f"MDD={mdd:.4%} WR={win_rate:.1%} "
        f"AvgHold={avg_hold:.1f}steps Trades/ep={avg_trades:.2f} TotalTrades={total_trades}  "
        f"({elapsed/60:.1f}min avaliação)"
    )
    print(
        f"               ROI={avg_roi:+.4%} CAGR={avg_cagr:+.4%} Calmar={calmar:+.3f} "
        f"VaR95={var_95:.4%} CVaR95={cvar_95:.4%}  [VaR/CVaR per-trade]"
    )
    print(
        f"               PnL: avg_win={avg_win:+.2f}$ avg_loss={avg_loss:+.2f}$ "
        f"forced={pct_forced:.1%}"
    )
    print(
        f"               Acções: wait={act_pct[0]:.1%} close={act_pct[1]:.1%} "
        f"s1l2={act_pct[2]:.1%} s2l1={act_pct[3]:.1%} "
        f"ds1l2={act_pct[4]:.1%} ds2l1={act_pct[5]:.1%} "
        f"desc_s1l2={act_pct[6]:.1%} desc_s2l1={act_pct[7]:.1%}"
    )
    return {"sortino": sortino, "sharpe": sharpe, "mdd": mdd, "roi": avg_roi,
            "cagr": avg_cagr, "calmar": calmar, "var_95": var_95, "cvar_95": cvar_95,
            "wr": win_rate, "total_trades": total_trades, "avg_hold": avg_hold,
            "pct_forced": pct_forced, "avg_win": avg_win, "avg_loss": avg_loss,
            "trades": all_trades}


# ── Walk-forward helpers ───────────────────────────────────────────────────────

def _criar_folds_expanding(datasets_pool):
    """Sliding-data / continual-learning: fold i treina nos pares do ano A,
    valida nos pares do ano A+1. O modelo persiste entre folds (1 modelo total)."""
    from collections import defaultdict
    por_ano = defaultdict(dict)
    for k, v in datasets_pool.items():
        dates = (v.get("meta") or {}).get("dates") or []
        ano   = dates[SEQ_LEN][:4] if len(dates) > SEQ_LEN else "0000"
        por_ano[ano][k] = v

    anos = sorted(por_ano.keys())
    folds = []
    for i, ano in enumerate(anos[:-1]):   # último ano não tem val
        train = por_ano[ano]
        val   = por_ano[anos[i + 1]]
        if not train or not val:
            continue
        label = f"train={ano} ({len(train)} pares) val={anos[i+1]} ({len(val)} pares)"
        folds.append((dict(train), dict(val), label))
    return folds


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse
    _parser = argparse.ArgumentParser()
    _parser.add_argument("--spread-type",   default=SPREAD_TYPE)
    _parser.add_argument("--run-id",        default=None)
    _parser.add_argument("--teste-id",      default=TESTE_ID)
    _parser.add_argument("--results-base",  default="resultadosRLfinalComDescend")
    _args = _parser.parse_args()
    SPREAD_TYPE = _args.spread_type
    TESTE_ID    = _args.teste_id
    FEATURES_DIR = os.path.join("TodosComputedFeatures", TESTE_ID)
    RESULTS_DIR = os.path.join(
        _args.results_base,
        f"{TESTE_ID}_{SPREAD_TYPE}_run{_args.run_id}" if _args.run_id else f"{TESTE_ID}_{SPREAD_TYPE}_wf",
    )

    os.makedirs(RESULTS_DIR, exist_ok=True)
    _tee = _Tee(os.path.join(RESULTS_DIR, "treino.log"))

    from pair_trading_env_teste3 import TRANSACTION_COST_PCT, REWARD_CLIP, DOWNSIDE_SCALE, HOLDING_PENALTY, FORCED_CLOSE_PENALTY, WAIT_PENALTY, OPENING_REWARD
    print(f"Walk-Forward (1 modelo, continual learning) | Spread: {SPREAD_TYPE} | Teste: {TESTE_ID}")
    print(f"WF: treina no ano i, valida no ano i+1 — {WF_TIMESTEPS/1e3:.0f}K steps/fold, mesmo modelo")
    print(f"N_ENVS: {N_ENVS} | Hiperparâmetros: {HPARAMS}")
    print(f"Env: transaction_cost={TRANSACTION_COST_PCT} reward_clip={REWARD_CLIP} downside_scale={DOWNSIDE_SCALE} holding_penalty={HOLDING_PENALTY} forced_close_penalty={FORCED_CLOSE_PENALTY} wait_penalty={WAIT_PENALTY} opening_reward={OPENING_REWARD}")
    print(f"Results: {RESULTS_DIR}\n")

    datasets_train = load_datasets_from_precomputed(split="train", spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_val   = load_datasets_from_precomputed(split="val",   spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_test  = load_datasets_from_precomputed(split="test",  spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_pool  = {**datasets_train, **datasets_val}

    # Estatísticas de normalização calculadas APENAS no split de treino global,
    # reutilizadas em todos os folds (treino e val) e no test set — evita leakage
    # das estatísticas de val/test para as features observadas pelo agente.
    norm_stats = compute_norm_stats(datasets_train)

    print(f"Pool (train+val): {len(datasets_pool)} pares | Test: {len(datasets_test)} pares")

    folds = _criar_folds_expanding(datasets_pool)
    WF_TIMESTEPS = max(1, WF_TOTAL_BUDGET // len(folds))
    print(f"Folds criados: {len(folds)} | Budget: {WF_TOTAL_BUDGET/1e6:.0f}M → {WF_TIMESTEPS/1e3:.0f}K steps/fold")
    for i, (_, _, lbl) in enumerate(folds):
        print(f"  {'[FINAL] ' if i == len(folds)-1 else '        '}Fold {i+1:2d}: {lbl}")

    total_wf_steps = len(folds) * WF_TIMESTEPS
    print(f"Total timesteps WF: {total_wf_steps/1e6:.1f}M ({len(folds)} folds × {WF_TIMESTEPS/1e3:.0f}K)\n")

    wf_results = []
    wf_model   = None
    wf_vec_env = None
    t_total    = time.time()

    for fold_idx, (ds_train_f, ds_val_f, fold_label) in enumerate(folds):
        is_last = (fold_idx == len(folds) - 1)

        print(f"\n{'='*70}")
        print(f"{'[MODELO FINAL] ' if is_last else ''}FOLD {fold_idx+1}/{len(folds)} — {fold_label}")

        new_env = _make_vec_env(ds_train_f, n_envs=N_ENVS, norm_stats=norm_stats)

        if wf_model is None:
            wf_model = MaskablePPO(
                policy="MlpPolicy",
                env=new_env,
                policy_kwargs={"net_arch": NET_ARCH},
                verbose=0,
                device="cuda" if torch.cuda.is_available() else "cpu",
                **HPARAMS,
            )
        else:
            wf_vec_env.close()
            wf_model.set_env(new_env)

        wf_vec_env = new_env

        t_fold = time.time()
        try:
            wf_model.learn(
                total_timesteps=WF_TIMESTEPS,
                reset_num_timesteps=False,
                callback=EntropyScheduleCallback(total_wf_steps),
                tb_log_name=None,
            )
        except KeyboardInterrupt:
            print("\nInterrompido pelo utilizador.")

        elapsed_f = (time.time() - t_fold) / 3600
        print(f"  Tempo de treino fold {fold_idx+1}: {elapsed_f*60:.1f}min ({elapsed_f:.2f}h)")

        # Detectar NaN nos pesos — se corrompidos, saltar avaliação deste fold
        _nan_in_weights = any(
            torch.isnan(p).any().item()
            for p in wf_model.policy.parameters()
        )
        if _nan_in_weights:
            print(f"  [AVISO] Pesos NaN detectados no fold {fold_idx+1} — avaliação saltada.")
            m_f = {"sortino": 0.0, "sharpe": 0.0, "mdd": 0.0, "roi": 0.0,
                   "cagr": 0.0, "calmar": 0.0, "var_95": 0.0, "cvar_95": 0.0,
                   "wr": 0.0, "total_trades": 0, "avg_hold": 0.0,
                   "pct_forced": 0.0, "avg_win": 0.0, "avg_loss": 0.0, "trades": []}
        else:
            m_f = _avaliar_conjunto(wf_model, ds_val_f, label=f"  Fold {fold_idx+1:3d}/{len(folds)}", norm_stats=norm_stats)
            trades_path = os.path.join(RESULTS_DIR, f"trades_fold_{fold_idx+1}.json")
            with open(trades_path, "w") as _f:
                json.dump(m_f.get("trades", []), _f)

        wf_results.append({
            "fold":             fold_idx + 1,
            "label":            fold_label,
            "is_final":         is_last,
            "n_train":          len(ds_train_f),
            "n_val":            len(ds_val_f),
            "total_trades_val": m_f["total_trades"],
            "sortino_val":      m_f["sortino"],
            "sharpe_val":       m_f["sharpe"],
            "mdd_val":          m_f["mdd"],
            "roi_val":          m_f["roi"],
            "cagr_val":         m_f["cagr"],
            "calmar_val":       m_f["calmar"],
            "var_95_val":       m_f["var_95"],
            "cvar_95_val":      m_f["cvar_95"],
            "elapsed_hours":    elapsed_f,
        })

        if is_last:
            wf_model.save(os.path.join(RESULTS_DIR, "final_model"))

    if wf_vec_env is not None:
        wf_vec_env.close()
    final_model = wf_model

    total_elapsed_h = (time.time() - t_total) / 3600

    # ── Resumo walk-forward ────────────────────────────────────────────────────
    N_MIN_TRADES_AGG = 50  # folds com menos trades são excluídos do aggregate (métricas instáveis)

    wf_sortinos = [r["sortino_val"] for r in wf_results]
    wf_sharpes  = [r["sharpe_val"]  for r in wf_results]
    wf_mdds     = [r["mdd_val"]     for r in wf_results]
    wf_cagrs    = [r["cagr_val"]    for r in wf_results]
    wf_calmars  = [r["calmar_val"]  for r in wf_results]
    wf_vars     = [r["var_95_val"]  for r in wf_results]
    wf_cvars    = [r["cvar_95_val"] for r in wf_results]

    valid = [r for r in wf_results if r["total_trades_val"] >= N_MIN_TRADES_AGG]
    v_sortinos = [r["sortino_val"] for r in valid]
    v_sharpes  = [r["sharpe_val"]  for r in valid]
    v_mdds     = [r["mdd_val"]     for r in valid]
    v_cagrs    = [r["cagr_val"]    for r in valid]
    v_calmars  = [r["calmar_val"]  for r in valid]
    v_vars     = [r["var_95_val"]  for r in valid]
    v_cvars    = [r["cvar_95_val"] for r in valid]

    print(f"\n{'='*70}")
    print(f"WALK-FORWARD SUMMARY ({len(wf_results)} folds, {len(valid)} com ≥{N_MIN_TRADES_AGG} trades)")
    for r in wf_results:
        flag = "" if r["total_trades_val"] >= N_MIN_TRADES_AGG else "  ⚠ excluído do aggregate"
        print(f"  Fold {r['fold']:2d}: Sortino={r['sortino_val']:+.4f} MDD={r['mdd_val']:.4%} "
              f"CAGR={r['cagr_val']:+.4%} Calmar={r['calmar_val']:+.3f} "
              f"VaR95={r['var_95_val']:.4%} CVaR95={r['cvar_95_val']:.4%} "
              f"Trades={r['total_trades_val']}  "
              f"tempo={r['elapsed_hours']*60:.1f}min  {r['label']}{flag}")

    if v_sortinos:
        print(f"  Aggregate ({len(valid)} folds) — "
              f"Sortino: {np.mean(v_sortinos):+.4f} ± {np.std(v_sortinos):.4f} "
              f"| Sharpe: {np.mean(v_sharpes):+.4f} "
              f"| MDD: {np.mean(v_mdds):.4%} ± {np.std(v_mdds):.4%} "
              f"| CAGR: {np.mean(v_cagrs):+.4%} | Calmar: {np.mean(v_calmars):+.3f}")
    else:
        print(f"  [AVISO] Nenhum fold com ≥{N_MIN_TRADES_AGG} trades — aggregate não calculado.")

    # ── Avaliação final no test set ────────────────────────────────────────────
    print("\n=== Avaliação Final no Test Set (modelo do último fold) ===")
    m_test = _avaliar_conjunto(final_model, datasets_test, label="Test", norm_stats=norm_stats)
    trades_test_path = os.path.join(RESULTS_DIR, "trades_test.json")
    with open(trades_test_path, "w") as _f:
        json.dump(m_test.get("trades", []), _f)
    print(f"  Trades guardadas em: {trades_test_path}")

    resultados = {
        "spread_type":   SPREAD_TYPE,
        "teste_id":      TESTE_ID,
        "wf_n_folds":    len(folds),
        "wf_timesteps":  WF_TIMESTEPS,
        "hparams":       HPARAMS,
        "net_arch":      NET_ARCH,
        "walk_forward": {
            "folds": wf_results,
            "n_min_trades_agg": N_MIN_TRADES_AGG,
            "n_valid_folds":    len(valid),
            "aggregate": {
                "sortino_val_mean": float(np.mean(wf_sortinos)),
                "sortino_val_std":  float(np.std(wf_sortinos)),
                "sharpe_val_mean":  float(np.mean(wf_sharpes)),
                "sharpe_val_std":   float(np.std(wf_sharpes)),
                "mdd_val_mean":     float(np.mean(wf_mdds)),
                "mdd_val_std":      float(np.std(wf_mdds)),
                "cagr_val_mean":    float(np.mean(wf_cagrs)),
                "calmar_val_mean":  float(np.mean(wf_calmars)),
                "var_95_val_mean":  float(np.mean(wf_vars)),
                "cvar_95_val_mean": float(np.mean(wf_cvars)),
            },
            "aggregate_filtered": {
                "sortino_val_mean": float(np.mean(v_sortinos)) if v_sortinos else 0.0,
                "sortino_val_std":  float(np.std(v_sortinos))  if v_sortinos else 0.0,
                "sharpe_val_mean":  float(np.mean(v_sharpes))  if v_sharpes  else 0.0,
                "mdd_val_mean":     float(np.mean(v_mdds))     if v_mdds     else 0.0,
                "cagr_val_mean":    float(np.mean(v_cagrs))    if v_cagrs    else 0.0,
                "calmar_val_mean":  float(np.mean(v_calmars))  if v_calmars  else 0.0,
            },
        },
        "final_model": {
            "sortino_test":      m_test["sortino"],
            "sharpe_test":       m_test["sharpe"],
            "mdd_test":          m_test["mdd"],
            "roi_test":          m_test["roi"],
            "cagr_test":         m_test["cagr"],
            "calmar_test":       m_test["calmar"],
            "var_95_test":       m_test["var_95"],
            "cvar_95_test":      m_test["cvar_95"],
            "wr_test":           m_test["wr"],
            "total_trades_test": m_test["total_trades"],
            "avg_hold_test":     m_test["avg_hold"],
            "pct_forced_test":   m_test["pct_forced"],
            "avg_win_test":      m_test["avg_win"],
            "avg_loss_test":     m_test["avg_loss"],
        },
        "total_elapsed_hours": total_elapsed_h,
    }
    out_path = os.path.join(RESULTS_DIR, "resultados.json")
    with open(out_path, "w") as f:
        json.dump(resultados, f, indent=2)

    print(f"\nResultados guardados em: {out_path}")
    print(f"Modelo final: {os.path.join(RESULTS_DIR, 'final_model')}.zip")
    print(f"Total: {total_elapsed_h:.1f}h")
    _tee.close()
