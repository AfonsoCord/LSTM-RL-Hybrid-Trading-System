import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import numpy as np
import optuna
import torch
import json
import os
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import SubprocVecEnv, DummyVecEnv
from stable_baselines3.common.callbacks import BaseCallback
from pair_trading_env_teste3 import PairTradingEnvTeste3, load_datasets_from_precomputed, compute_norm_stats

SPREAD_TYPE   = "LogSpreadsTreinoUpdated"  # opções: "SpreadsTreinoUpdated", "SpreadsWithoutHurstUpdated", "LogSpreadsTreinoUpdated", "LogSpreadsWithoutHurstTreinoUpdated" (ou None para todos)
TESTE_ID      = "Teste2"
RESULTS_DIR   = os.path.join("resultadosRL", f"{TESTE_ID}_{SPREAD_TYPE}")
FEATURES_DIR  = os.path.join("TodosComputedFeatures", TESTE_ID)

OPTUNA_DB  = f"sqlite:///{RESULTS_DIR}/optuna.db"
STUDY_NAME = f"{TESTE_ID}_{SPREAD_TYPE}_pareto"
N_TRIALS = 50
N_ENVS = 4
TRAIN_TIMESTEPS = 1_500_000
EVAL_EPISODES = 500
RISK_FREE_RATE_DAILY = 0.02 / 252

IS_WINDOWS = os.name == "nt"

NET_ARCH_MAP = {
    "small":  dict(pi=[64, 64],   vf=[64, 64]),
    "medium": dict(pi=[128, 128], vf=[128, 128]),
    "large":  dict(pi=[256, 256], vf=[256, 256]),
}


def calcular_sortino(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return 0.0
    excess = returns - RISK_FREE_RATE_DAILY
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


class PairTradingEvalCallback(BaseCallback):
    """Avalia no val set durante o treino e reporta métricas ao Optuna para pruning."""

    def __init__(self, datasets_val: dict, trial: optuna.Trial,
                 eval_freq: int = 100_000,
                 best_model_path: str = None, patience: int = 5,
                 norm_stats: dict = None):
        super().__init__(verbose=0)
        self.datasets_val = datasets_val
        self.keys_val = list(datasets_val.keys())
        self.trial = trial
        self.eval_freq = eval_freq
        self.best_model_path = best_model_path
        self.patience = patience
        self.norm_stats = norm_stats
        self._steps_since_eval = 0
        self._should_prune = False
        self._best_sortino = -np.inf
        self._evals_without_improvement = 0
        self._n_resets = 0

    def _on_step(self) -> bool:
        self._steps_since_eval += self.training_env.num_envs
        if self._steps_since_eval >= self.eval_freq:
            self._steps_since_eval = 0
            self._avaliar()
            if self._should_prune:
                return False
        return True

    def _avaliar(self):
        all_returns, all_mdd = [], []
        wins = losses = 0
        holding_steps_list, trades_per_ep = [], []
        action_counts = np.zeros(5, dtype=np.int64)

        for key in self.keys_val:
            env = PairTradingEnvTeste3(datasets={key: self.datasets_val[key]}, norm_stats=self.norm_stats)
            env = ActionMasker(env, _get_action_mask)
            obs, _ = env.reset()
            done = False
            inner = env.unwrapped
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
            if len(equity) > 1:
                ret = np.diff(equity) / np.where(equity[:-1] > 0, equity[:-1], 1.0)
                all_returns.append(ret)
                all_mdd.append(calcular_max_drawdown(equity))

            for trade in inner.trade_history:
                if trade["pnl"] > 0:
                    wins += 1
                else:
                    losses += 1
                holding_steps_list.append(trade["holding_steps"])
            trades_per_ep.append(len(inner.trade_history))

        if not all_returns:
            return

        all_ret = np.concatenate(all_returns)
        sortino  = calcular_sortino(all_ret)
        sharpe   = calcular_sharpe(all_ret)
        mdd      = abs(float(np.median(all_mdd)))
        win_rate = wins / max(wins + losses, 1)
        avg_hold = float(np.mean(holding_steps_list)) if holding_steps_list else 0.0
        avg_trades = float(np.mean(trades_per_ep))
        total_actions = max(action_counts.sum(), 1)
        action_pct = action_counts / total_actions

        step = self.num_timesteps
        self.logger.record("eval/sortino",          sortino)
        self.logger.record("eval/sharpe",           sharpe)
        self.logger.record("eval/mdd",              mdd)
        self.logger.record("eval/win_rate",         win_rate)
        self.logger.record("eval/avg_holding_steps", avg_hold)
        self.logger.record("eval/avg_trades_per_ep", avg_trades)
        for i, name in enumerate(["close", "s1l2", "s2l1", "ds1l2", "ds2l1"]):
            self.logger.record(f"eval/action_{name}", float(action_pct[i]))
        self.logger.dump(step)

        print(
            f"  [step {step:>7d}] Sortino={sortino:+.3f} Sharpe={sharpe:+.3f} "
            f"MDD={mdd:.2%} WR={win_rate:.1%} "
            f"AvgHold={avg_hold:.1f}steps Trades/ep={avg_trades:.1f}"
        )
        print(
            f"             Acções: close={action_pct[0]:.1%} "
            f"s1l2={action_pct[1]:.1%} s2l1={action_pct[2]:.1%} "
            f"ds1l2={action_pct[3]:.1%} ds2l1={action_pct[4]:.1%}"
        )

        # Guardar melhor modelo e controlar early stopping + reset-to-best
        if sortino > self._best_sortino:
            self._best_sortino = sortino
            self._evals_without_improvement = 0
            if self.best_model_path is not None:
                self.model.save(self.best_model_path)
                print(f"             >>> Novo melhor modelo guardado (Sortino={sortino:+.3f})")
        else:
            self._evals_without_improvement += 1

            # Reset-to-best: recarrega pesos do melhor checkpoint e reduz LR
            if (self._evals_without_improvement == 2
                    and self._n_resets < 1
                    and self.best_model_path is not None
                    and os.path.exists(f"{self.best_model_path}.zip")):
                temp = MaskablePPO.load(
                    self.best_model_path,
                    device=self.model.device,
                )
                self.model.policy.load_state_dict(temp.policy.state_dict())
                del temp
                # Limpar momentum acumulado e reduzir LR a metade
                opt = self.model.policy.optimizer
                opt.state.clear()
                for pg in opt.param_groups:
                    pg["lr"] *= 0.5
                new_lr = opt.param_groups[0]["lr"]
                self._evals_without_improvement = 0
                self._n_resets += 1
                print(
                    f"             >>> Reset-to-best (Sortino={self._best_sortino:+.3f}), "
                    f"novo LR={new_lr:.2e}"
                )

            elif self._evals_without_improvement >= self.patience:
                print(
                    f"             >>> Early stopping: {self.patience} avaliações "
                    f"sem melhoria (melhor={self._best_sortino:+.3f})"
                )
                self._should_prune = True

        # Pruning pelo Optuna — suportado em single-objective
        if not self._should_prune:
            self.trial.report(sortino, step=step)
            if self.trial.should_prune():
                self._should_prune = True


def _get_action_mask(env):
    return env.action_masks()


def _make_env(datasets: dict, seed: int = 0, random_start: bool = False, norm_stats: dict = None):
    def _init():
        env = PairTradingEnvTeste3(datasets=datasets, random_start=random_start, norm_stats=norm_stats)
        env = ActionMasker(env, _get_action_mask)
        return env
    return _init


def _make_vec_env(datasets: dict, n_envs: int, random_start: bool = False, norm_stats: dict = None):
    if n_envs == 1 or IS_WINDOWS:
        return DummyVecEnv([_make_env(datasets, seed=i, random_start=random_start, norm_stats=norm_stats) for i in range(n_envs)])
    return SubprocVecEnv(
        [_make_env(datasets, seed=i, random_start=random_start, norm_stats=norm_stats) for i in range(n_envs)],
        start_method="spawn",
    )


def _avaliar_modelo(model, datasets_eval: dict, n_episodes: int, norm_stats: dict = None) -> tuple:
    all_returns = []
    all_mdd = []

    keys = list(datasets_eval.keys())

    for _ in range(n_episodes):
        key = keys[np.random.randint(len(keys))]
        env = PairTradingEnvTeste3(datasets={key: datasets_eval[key]}, norm_stats=norm_stats)
        env = ActionMasker(env, _get_action_mask)
        obs, _ = env.reset()
        done = False
        inner = env.unwrapped
        equity_curve = [inner.balance]

        while not done:
            masks = env.action_masks()
            action, _ = model.predict(obs, action_masks=masks, deterministic=True)
            obs, _, done, truncated, _ = env.step(int(action))
            # Equity = balance realizado + P&L não realizado das posições abertas
            step_idx = min(inner.current_step, inner.end_step)
            p1, p2 = inner._preco(step_idx)
            equity_curve.append(inner.balance + inner.compute_unrealized(p1, p2))
            if truncated:
                break

        env.close()

        equity = np.array(equity_curve, dtype=np.float64)
        if len(equity) > 1:
            daily_returns = np.diff(equity) / np.where(equity[:-1] > 0, equity[:-1], 1.0)
            all_returns.append(daily_returns)
            all_mdd.append(calcular_max_drawdown(equity))

    if not all_returns:
        return 0.0, 0.0

    sortino = calcular_sortino(np.concatenate(all_returns))
    neg_mdd = -abs(float(np.median(all_mdd)))
    return sortino, neg_mdd


def objective(trial: optuna.Trial, datasets_train: dict, datasets_val: dict, norm_stats: dict = None) -> tuple:
    learning_rate      = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    n_steps            = trial.suggest_categorical("n_steps", [512, 1024, 2048])
    batch_size         = trial.suggest_categorical("batch_size", [64, 128, 256])
    n_epochs           = trial.suggest_int("n_epochs", 3, 20)
    gamma              = trial.suggest_float("gamma", 0.95, 0.999)
    gae_lambda         = trial.suggest_float("gae_lambda", 0.8, 0.99)
    clip_range         = trial.suggest_float("clip_range", 0.1, 0.4)
    ent_coef           = trial.suggest_float("ent_coef", 1e-4, 0.05, log=True)
    vf_coef            = trial.suggest_float("vf_coef", 0.3, 1.0)
    max_grad_norm      = trial.suggest_float("max_grad_norm", 0.3, 1.0)
    net_arch_key       = trial.suggest_categorical("net_arch", ["small", "medium", "large"])
    normalize_advantage = trial.suggest_categorical("normalize_advantage", [True, False])

    if batch_size > n_steps:
        raise optuna.exceptions.TrialPruned()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    best_model_path = os.path.join(RESULTS_DIR, f"best_model_trial_{trial.number}")
    vec_env = _make_vec_env(datasets_train, n_envs=N_ENVS, random_start=False, norm_stats=norm_stats)
    tb_log = os.path.join(RESULTS_DIR, "tensorboard")

    model = MaskablePPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=learning_rate,
        n_steps=n_steps,
        batch_size=batch_size,
        n_epochs=n_epochs,
        gamma=gamma,
        gae_lambda=gae_lambda,
        clip_range=clip_range,
        ent_coef=ent_coef,
        vf_coef=vf_coef,
        max_grad_norm=max_grad_norm,
        policy_kwargs={"net_arch": NET_ARCH_MAP[net_arch_key]},
        normalize_advantage=normalize_advantage,
        verbose=0,
        tensorboard_log=tb_log,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    callback = PairTradingEvalCallback(
        datasets_val=datasets_val,
        trial=trial,
        eval_freq=100_000,
        best_model_path=best_model_path,
        patience=5,
        norm_stats=norm_stats,
    )

    model.learn(total_timesteps=TRAIN_TIMESTEPS, callback=callback)
    vec_env.close()

    if callback._should_prune:
        raise optuna.exceptions.TrialPruned()

    # Avaliar o melhor checkpoint (não o modelo final)
    if os.path.exists(f"{best_model_path}.zip") and callback._best_sortino > -np.inf:
        best_model = MaskablePPO.load(best_model_path, device="cuda" if torch.cuda.is_available() else "cpu")
        print(f"  A usar melhor checkpoint (Sortino val={callback._best_sortino:+.3f}) para avaliação final.")
    else:
        best_model = model

    sortino, neg_mdd = _avaliar_modelo(best_model, datasets_val, n_episodes=EVAL_EPISODES, norm_stats=norm_stats)

    trial.set_user_attr("sortino_val", sortino)
    trial.set_user_attr("max_drawdown_val", -neg_mdd)
    trial.set_user_attr("best_checkpoint_sortino", float(callback._best_sortino))

    return sortino


def correr_estudo(n_trials: int = N_TRIALS, n_jobs: int = 1):
    os.makedirs(RESULTS_DIR, exist_ok=True)

    datasets_train = load_datasets_from_precomputed(split="train", spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_val   = load_datasets_from_precomputed(split="val",   spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_test  = load_datasets_from_precomputed(split="test",  spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)

    if not datasets_train or not datasets_val or not datasets_test:
        raise RuntimeError("Datasets vazios. Corre primeiro: python precompute_features.py")

    print(
        f"Datasets — train: {len(datasets_train)} pares | "
        f"val: {len(datasets_val)} pares | "
        f"test: {len(datasets_test)} pares"
    )

    # Estatísticas de normalização calculadas APENAS no split de treino, reutilizadas
    # em val e test — evita leakage das estatísticas de val/test para o agente.
    norm_stats = compute_norm_stats(datasets_train)

    sampler = optuna.samplers.TPESampler(seed=42)
    # Prune trials claramente maus após 2 reports (>=200k steps)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=STUDY_NAME,
        storage=OPTUNA_DB,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    try:
        study.optimize(
            lambda trial: objective(trial, datasets_train, datasets_val, norm_stats),
            n_trials=n_trials,
            n_jobs=n_jobs,
            show_progress_bar=True,
        )
    except KeyboardInterrupt:
        print("\nInterrompido pelo utilizador. A analisar trials já completos...")

    # Top 5 trials por Sortino(val)
    completed = [t for t in study.trials if t.state.name == "COMPLETE"]
    if not completed:
        print("Nenhum trial completo. A terminar.")
        return study

    top_trials = sorted(completed, key=lambda t: t.values[0], reverse=True)[:5]

    print(f"\n=== Top 5 Trials — Val ({len(completed)} completos) ===")
    for t in top_trials:
        mdd_val = t.user_attrs.get("max_drawdown_val", float("nan"))
        print(
            f"  Trial {t.number:>3d} "
            f"| Sortino(val): {t.values[0]:+.4f} "
            f"| MDD(val): {mdd_val:.2%} "
            f"| lr={t.params.get('learning_rate', '?'):.2e} "
            f"| arch={t.params.get('net_arch', '?')}"
        )

    print(f"\n=== Avaliação no Test Set (Top 5) ===")
    pareto_entries = []
    for t in top_trials:
        params = t.params
        mdd_val = t.user_attrs.get("max_drawdown_val", float("nan"))
        vec_env = _make_vec_env(datasets_train, n_envs=N_ENVS, random_start=False, norm_stats=norm_stats)
        model = MaskablePPO(
            policy="MlpPolicy", env=vec_env,
            learning_rate=params["learning_rate"], n_steps=params["n_steps"],
            batch_size=params["batch_size"], n_epochs=params["n_epochs"],
            gamma=params["gamma"], gae_lambda=params["gae_lambda"],
            clip_range=params["clip_range"], ent_coef=params["ent_coef"],
            vf_coef=params["vf_coef"], max_grad_norm=params["max_grad_norm"],
            policy_kwargs={"net_arch": NET_ARCH_MAP[params["net_arch"]]},
            verbose=0, device="cuda" if torch.cuda.is_available() else "cpu",
        )
        model.learn(total_timesteps=TRAIN_TIMESTEPS)
        vec_env.close()
        sortino_test, neg_mdd_test = _avaliar_modelo(model, datasets_test, n_episodes=EVAL_EPISODES, norm_stats=norm_stats)
        print(
            f"  Trial {t.number:>3d} "
            f"| Sortino val={t.values[0]:+.4f} → test={sortino_test:+.4f} "
            f"| MDD val={mdd_val:.2%} → test={-neg_mdd_test:.2%}"
        )
        pareto_entries.append({
            "trial": t.number,
            "sortino_val": t.values[0],
            "max_drawdown_val": mdd_val,
            "sortino_test": sortino_test,
            "max_drawdown_test": -neg_mdd_test,
            "params": params,
        })

    output_path = os.path.join(RESULTS_DIR, "pareto.json")
    with open(output_path, "w") as f:
        json.dump(pareto_entries, f, indent=2)
    print(f"\nFronteira de Pareto guardada em: {output_path}")
    return study


def selecionar_trial_pareto(pareto_path: str = os.path.join(RESULTS_DIR, "pareto.json"),
                             criterio: str = "equilibrio") -> dict:
    with open(pareto_path) as f:
        pareto = json.load(f)

    # Selecção feita com base nos scores de validação, não de teste
    if criterio in ("sortino", "equilibrio"):
        melhor = max(pareto, key=lambda t: t["sortino_val"])
    elif criterio == "drawdown":
        melhor = min(pareto, key=lambda t: t["max_drawdown_val"])
    else:
        raise ValueError(f"Critério inválido: {criterio}. Use 'sortino', 'drawdown' ou 'equilibrio'.")

    print(
        f"Trial selecionado (critério={criterio}): trial {melhor['trial']} "
        f"| Sortino val={melhor['sortino_val']:.4f}  test={melhor.get('sortino_test', float('nan')):.4f} "
        f"| MDD val={melhor['max_drawdown_val']:.2%}  test={melhor.get('max_drawdown_test', float('nan')):.2%}"
    )
    return melhor


def treinar_modelo_final(pareto_path: str = os.path.join(RESULTS_DIR, "pareto.json"),
                         criterio: str = "equilibrio",
                         output_model_path: str = os.path.join(RESULTS_DIR, "modelo_final.zip"),
                         total_timesteps: int = 1_000_000):
    melhor = selecionar_trial_pareto(pareto_path, criterio=criterio)
    params = melhor["params"]

    # Treino final usa train + val (70%) — hiperparâmetros já seleccionados, test nunca visto
    datasets_train = load_datasets_from_precomputed(split="train", spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_val   = load_datasets_from_precomputed(split="val",   spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_test  = load_datasets_from_precomputed(split="test",  spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_train_val = {**datasets_train, **datasets_val}

    # Estatísticas de normalização calculadas apenas no split de treino (nunca em
    # val/test), mesmo quando o treino final junta train+val para aprender.
    norm_stats = compute_norm_stats(datasets_train)

    vec_env = _make_vec_env(datasets_train_val, n_envs=N_ENVS, random_start=False, norm_stats=norm_stats)

    model = MaskablePPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=params["learning_rate"],
        n_steps=params["n_steps"],
        batch_size=params["batch_size"],
        n_epochs=params["n_epochs"],
        gamma=params["gamma"],
        gae_lambda=params["gae_lambda"],
        clip_range=params["clip_range"],
        ent_coef=params["ent_coef"],
        vf_coef=params["vf_coef"],
        max_grad_norm=params["max_grad_norm"],
        policy_kwargs={"net_arch": NET_ARCH_MAP[params["net_arch"]]},
        verbose=1,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    model.learn(total_timesteps=total_timesteps)
    vec_env.close()

    os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
    model.save(output_model_path)
    print(f"Modelo final guardado em: {output_model_path}")

    sortino_test, neg_mdd_test = _avaliar_modelo(model, datasets_test, n_episodes=EVAL_EPISODES, norm_stats=norm_stats)
    print(f"Performance final no test set — Sortino: {sortino_test:+.4f} | MDD: {-neg_mdd_test:.2%}")
    return model


if __name__ == "__main__":
    study = correr_estudo(n_trials=N_TRIALS)