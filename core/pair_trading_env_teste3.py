import gymnasium as gym
import numpy as np
import random
import pandas as pd
import matplotlib.pyplot as plt
import os
import json

N_CLASSES_LSTM = 10
N_STATIC_SPREAD_FEATURES = 4
N_LSTM_FEATURES = 4  # conf_uw, dir_uw, conf_w, dir_w (comprimido de 20 probs brutas)
N_PAIR_STAT_FEATURES = 1  # só sector_idx_norm; pair_z_mean e pair_z_std removidos
Z_LAG_WINDOW   = 4       # número de z_scores históricos adicionados ao obs
N_DYNAMIC_FEATURES = 4 + Z_LAG_WINDOW + 1  # position, unrealized, holding, delta + lags + remaining_steps
N_FEATURES_TOTAL = (
    N_STATIC_SPREAD_FEATURES + N_LSTM_FEATURES + N_PAIR_STAT_FEATURES + N_DYNAMIC_FEATURES
)

SEQ_LEN = 30
TRANSACTION_COST_PCT = 0.001
#REWARD_CLIP          = 0.10    # esparso: clip sobre PnL total do trade
REWARD_CLIP          = 0.030    # esparso: clip sobre PnL total do trade
DOWNSIDE_SCALE       = 2     # penaliza perdas 2× mais que ganhos (alinha reward com Sortino)
GAMMA_SHAPING        = 0.97   # deve coincidir com o γ do treino (Ng et al., 1999)
#HOLDING_PENALTY      = 0.0001  # λ: penalidade crescente por step em posição (Spooner et al., 2018)
HOLDING_PENALTY      = 0  # λ: penalidade crescente por step em posição (Spooner et al., 2018)
FORCED_CLOSE_PENALTY = 0.005   # penalidade fixa por fecho forçado; escala com reward típico (~0.003)
WAIT_PENALTY         = 0    # penalidade por wait explícito quando flat (missed-entry incentive)
OPENING_REWARD       = 0.0     # bónus direto por abrir posição (compensa TC implícito, quebra inércia)
MAX_HOLDING_STEPS = 252
CONVERGENCE_SCALE = 0
FEATURES_DIR = os.path.join("TodosComputedFeatures", "Teste3")

FEATURE_NAMES = (
    ["z_score", "spread_vol", "rolling_mean_20", "rolling_std_20"]
    + ["conf_uw", "dir_uw", "conf_w", "dir_w"]
    + ["sector_idx_norm"]
    + ["position_norm", "unrealized_norm", "holding_norm", "z_score_delta"]
    + [f"z_lag_{i}" for i in range(1, Z_LAG_WINDOW + 1)]
    + ["remaining_steps_norm"]
)

assert len(FEATURE_NAMES) == N_FEATURES_TOTAL


def load_datasets_from_precomputed(split: str = "train",
                                    features_dir: str = FEATURES_DIR,
                                    spread_type: str = None) -> dict:
    split_dir = os.path.join(features_dir, split)
    if not os.path.exists(split_dir):
        raise FileNotFoundError(
            f"Diretório de features não encontrado: {split_dir}\n"
            f"Corre primeiro precompute_features.py"
        )

    datasets = {}
    prefix = f"{spread_type}__" if spread_type is not None else ""
    npy_files = [f for f in os.listdir(split_dir)
                 if f.endswith(".npy") and f.startswith(prefix)]

    for npy_file in npy_files:
        key = npy_file[:-4]
        meta_path = os.path.join(split_dir, f"{key}.json")
        npy_path  = os.path.join(split_dir, npy_file)

        if not os.path.exists(meta_path):
            continue

        with open(meta_path) as f:
            meta = json.load(f)

        npy_data = np.load(npy_path).astype(np.float32)
        datasets[key] = {"npy_data": npy_data, "meta": meta}

    label = f"{split}, spread_type={spread_type}" if spread_type else split
    print(f"Datasets carregados ({label}): {len(datasets)} pares (pré-carregados em memória)")
    return datasets


def compute_norm_stats(datasets: dict) -> dict:
    """Média/desvio-padrão por par para as colunas spread_vol, rolling_mean_20 e
    rolling_std_20 (cols 1-3), calculados APENAS a partir do conjunto passado (deve
    ser sempre o split de treino). O resultado deve ser reutilizado, sem recalcular,
    ao normalizar validação e teste do mesmo par, para evitar leakage das estatísticas
    do próprio período avaliado."""
    stats = {}
    for key, entry in datasets.items():
        static = np.nan_to_num(
            np.delete(entry["npy_data"], [24, 25], axis=1),
            nan=0.0, posinf=0.0, neginf=0.0,
        )
        mu = static[:, [1, 2, 3]].mean(axis=0)
        sigma = static[:, [1, 2, 3]].std(axis=0)
        stats[key] = (mu.astype(np.float32), sigma.astype(np.float32))
    return stats


class PairTradingEnvTeste3(gym.Env):
    def __init__(self, datasets: dict, random_start: bool = False, norm_stats: dict = None):
        super().__init__()
        self.datasets = datasets
        self.dataset_keys = list(datasets.keys())
        random.shuffle(self.dataset_keys)
        self._pair_idx = 0
        self.random_start = random_start
        # Estatísticas de normalização calculadas no split de treino, para reutilizar
        # em validação/teste sem leakage. Se None, ou se faltar a chave do par (ex.
        # universo de pares diferente entre splits), cai no cálculo local antigo.
        self.norm_stats = norm_stats

        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(N_FEATURES_TOTAL,), dtype=np.float32
        )
        self.action_space = gym.spaces.Discrete(8)

        self.static_features = None
        self.prices1 = None
        self.prices2 = None
        self.z_scores_full = None
        self.ticker1 = None
        self.ticker2 = None
        self.spread_type = None

        self.current_step = SEQ_LEN
        self.start_step = SEQ_LEN
        self.end_step = 0
        self.position = 0
        self.entry_price_long = 0.0
        self.entry_price_short = 0.0
        self.entry_price_double_long = 0.0
        self.entry_price_double_short = 0.0
        self.balance = 10000.0
        self.initial_balance = 10000.0
        self.total_profit = 0.0
        self.holding_steps = 0
        self.num_contracts_ticker1 = 0.0
        self.num_contracts_ticker2 = 0.0
        self.num_contracts_double_ticker1 = 0.0
        self.num_contracts_double_ticker2 = 0.0
        self.allocated_capital = 0.0
        self.hedge_ratio = 1.0  # β = P1_0/P2_0; actualizado no reset()
        self.trade_history = []
        self._trade_aberto = None
        self._dates = None
        self._block_boundaries = set()

    def _get_obs(self, step: int) -> np.ndarray:
        spread_features = self.static_features[step, :4]
        unweighted_probs = self.static_features[step, 4:14]
        weighted_probs   = self.static_features[step, 14:24]
        sector           = self.static_features[step, 24:25]

        conf_uw = np.float32(np.max(unweighted_probs))
        dir_uw  = np.float32(np.argmax(unweighted_probs) / 9.0)
        conf_w  = np.float32(np.max(weighted_probs))
        dir_w   = np.float32(np.argmax(weighted_probs) / 9.0)

        price1 = self.prices1[step]
        price2 = self.prices2[step]
        unrealized = self.compute_unrealized(price1, price2)
        pos_norm  = np.float32(self.position / 2.0)
        unr_norm  = np.float32(np.clip(unrealized / self.initial_balance, -1.0, 1.0))
        hold_norm = np.float32(min(self.holding_steps / MAX_HOLDING_STEPS, 1.0))
        prev_step = max(step - 1, SEQ_LEN)
        z_delta   = np.float32(
            np.clip(self.z_scores_full[step] - self.z_scores_full[prev_step], -5.0, 5.0)
        )
        z_lags = [
            np.float32(np.clip(
                self.z_scores_full[max(step - lag, SEQ_LEN)], -5.0, 5.0
            ))
            for lag in range(1, Z_LAG_WINDOW + 1)
        ]
        episode_len    = max(self.end_step - self.start_step, 1)
        remaining_norm = np.float32(max(self.end_step - step, 0) / episode_len)
        obs = np.concatenate([
            spread_features, [conf_uw, dir_uw, conf_w, dir_w], sector,
            [pos_norm, unr_norm, hold_norm, z_delta], z_lags, [remaining_norm]
        ])
        return np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)

    def _obs_para_dict(self, obs: np.ndarray) -> dict:
        return {name: float(obs[i]) for i, name in enumerate(FEATURE_NAMES)}

    def _data_step(self, step: int) -> str:
        try:
            return self._dates[step]
        except Exception:
            return str(step)

    def _registar_abertura(self, action: int, price1: float, price2: float, obs: np.ndarray):
        tipo = {2: "SHORT1_LONG2", 3: "SHORT2_LONG1",
                4: "DOUBLE_SHORT1_LONG2", 5: "DOUBLE_SHORT2_LONG1",
                6: "DESCALE_SHORT1_LONG2", 7: "DESCALE_SHORT2_LONG1"}.get(action, "UNKNOWN")
        self._trade_aberto = {
            "par": f"{self.ticker1}_{self.ticker2}",
            "spread_type": self.spread_type,
            "tipo": tipo,
            "posicao": self.position,
            "data_entrada": self._data_step(self.current_step),
            "step_entrada": self.current_step,
            "preco_entrada_ticker1": price1,
            "preco_entrada_ticker2": price2,
            **{f"entrada_{k}": v for k, v in self._obs_para_dict(obs).items()},
        }

    def _registar_fecho(self, price1: float, price2: float, pnl: float,
                        obs: np.ndarray, forcado: bool = False):
        if self._trade_aberto is None:
            return
        self.trade_history.append({
            **self._trade_aberto,
            "data_saida": self._data_step(self.current_step),
            "step_saida": self.current_step,
            "preco_saida_ticker1": price1,
            "preco_saida_ticker2": price2,
            "pnl": pnl,
            "holding_steps": self.holding_steps,
            "forcado": forcado,
            **{f"saida_{k}": v for k, v in self._obs_para_dict(obs).items()},
        })
        self._trade_aberto = None

    def reset(self, seed=None, options=None, start_index=None):  # options: gymnasium API, não usado
        try:
            super().reset(seed=seed)
        except Exception:
            if seed is not None:
                np.random.seed(seed)

        key = self.dataset_keys[self._pair_idx % len(self.dataset_keys)]
        self._pair_idx += 1
        entry = self.datasets[key]
        meta = entry["meta"]

        static = entry["npy_data"].copy()
        self.static_features = np.nan_to_num(
            np.delete(static, [24, 25], axis=1),
            nan=0.0, posinf=0.0, neginf=0.0,
        )

        # Normalizar atr, rolling_mean_20, rolling_std_20 (cols 1-3). z_score (col 0)
        # tem semântica absoluta (entry/exit levels) — não se normaliza. LSTM probs
        # (4-23) e sector (24) já estão em [0,1].
        # Usa sempre média/std do split de TREINO (norm_stats), nunca do próprio
        # split avaliado, para não vazar estatísticas de validação/teste para as
        # features observadas pelo agente.
        if self.norm_stats is not None and key in self.norm_stats:
            _mu_vec, _sigma_vec = self.norm_stats[key]
        else:
            _mu_vec = self.static_features[:, [1, 2, 3]].mean(axis=0)
            _sigma_vec = self.static_features[:, [1, 2, 3]].std(axis=0)
        for _i, _col in enumerate((1, 2, 3)):
            _mu, _sigma = _mu_vec[_i], _sigma_vec[_i]
            if _sigma > 1e-8:
                self.static_features[:, _col] = (self.static_features[:, _col] - _mu) / _sigma
            else:
                self.static_features[:, _col] -= _mu

        self.ticker1 = meta["ticker1"]
        self.ticker2 = meta["ticker2"]
        self.spread_type = meta["spread_type"]
        self._dates = meta["dates"]
        _hr = float(meta.get("hedge_ratio", 1.0))
        self.hedge_ratio = _hr if np.isfinite(_hr) and _hr > 0 else 1.0
        self._block_boundaries = set(meta.get("block_boundaries", []))

        col1 = f"Close_{self.ticker1}"
        col2 = f"Close_{self.ticker2}"
        self.prices1 = np.nan_to_num(np.array(meta["prices"][col1], dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0)
        self.prices2 = np.nan_to_num(np.array(meta["prices"][col2], dtype=np.float32), nan=1.0, posinf=1.0, neginf=1.0)
        self.z_scores_full = self.static_features[:, 0]
        self.end_step = len(self.static_features) - 1

        if start_index is not None:
            self.start_step = max(SEQ_LEN, int(start_index))
        elif self.random_start:
            self.start_step = np.random.randint(SEQ_LEN, max(SEQ_LEN + 1, self.end_step))
        else:
            self.start_step = SEQ_LEN

        self.current_step = self.start_step
        self.position = 0
        self.entry_price_long = 0.0
        self.entry_price_short = 0.0
        self.entry_price_double_long = 0.0
        self.entry_price_double_short = 0.0
        self.num_contracts_ticker1 = 0.0
        self.num_contracts_ticker2 = 0.0
        self.num_contracts_double_ticker1 = 0.0
        self.num_contracts_double_ticker2 = 0.0
        self.allocated_capital = 0.0
        self.balance = float(self.initial_balance)
        self.total_profit = 0.0
        self.holding_steps = 0
        self.trade_history = []
        self._trade_aberto = None

        return self._get_obs(self.current_step), {"step": self.current_step}

    def _preco(self, step: int):
        return float(self.prices1[step]), float(self.prices2[step])

    def _contracts(self, price1: float, price2: float):
        conf_uw    = float(np.max(self.static_features[self.current_step, 4:14]))
        conf_w     = float(np.max(self.static_features[self.current_step, 14:24]))
        confidence = (conf_uw + conf_w) / 2.0
        allocation = min(self.initial_balance * confidence, max(self.balance, 0.0))
        beta   = max(self.hedge_ratio, 0.01)
        alloc1 = allocation * beta / (1 + beta)
        alloc2 = allocation / (1 + beta)
        return alloc1 / price1, alloc2 / price2, alloc1 + alloc2

    def _transaction_cost(self, price1: float, price2: float, n1: float, n2: float) -> float:
        return TRANSACTION_COST_PCT * (n1 * price1 + n2 * price2)

    def step(self, action):
        # Espaço de ações (6):
        #   0=wait  1=close  2=s1l2(SHORT1_LONG2)  3=s2l1(SHORT2_LONG1)  4=ds1l2  5=ds2l1
        # A máscara garante que só acções com efeito real são permitidas (exceto wait).
        price1, price2 = self._preco(self.current_step)
        obs_atual = self._get_obs(self.current_step)
        prev_position = self.position
        prev_holding_steps = self.holding_steps
        equity_prev = self.balance + self.compute_unrealized(price1, price2)

        if action == 2 and self.position == 0:  # s1l2: SHORT1_LONG2 — quando flat
            self.position = -1
            self.entry_price_long = price2
            self.entry_price_short = price1
            self.num_contracts_ticker1, self.num_contracts_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
            self.holding_steps = 0
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 2 and self.position == 2:  # reversão: fecha +2 e abre -1
            pnl = (self.num_contracts_double_ticker1 * (price1 - self.entry_price_double_long)
                   + self.num_contracts_double_ticker2 * (self.entry_price_double_short - price2)
                   + self.num_contracts_ticker1 * (price1 - self.entry_price_long)
                   + self.num_contracts_ticker2 * (self.entry_price_short - price2))
            n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
            n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
            net_pnl = pnl - self._transaction_cost(price1, price2, n1, n2)
            self.balance += net_pnl
            self.total_profit += net_pnl
            self._registar_fecho(price1, price2, net_pnl, obs_atual)
            self._reset_posicao()
            self.position = -1
            self.entry_price_long = price2
            self.entry_price_short = price1
            self.num_contracts_ticker1, self.num_contracts_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
            self.holding_steps = 0
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 3 and self.position == 0:  # s2l1: SHORT2_LONG1 — quando flat
            self.position = 1
            self.entry_price_long = price1
            self.entry_price_short = price2
            self.num_contracts_ticker1, self.num_contracts_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
            self.holding_steps = 0
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 3 and self.position == -2:  # reversão: fecha -2 e abre +1
            pnl = (self.num_contracts_double_ticker1 * (self.entry_price_double_short - price1)
                   + self.num_contracts_double_ticker2 * (price2 - self.entry_price_double_long)
                   + self.num_contracts_ticker1 * (self.entry_price_short - price1)
                   + self.num_contracts_ticker2 * (price2 - self.entry_price_long))
            n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
            n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
            net_pnl = pnl - self._transaction_cost(price1, price2, n1, n2)
            self.balance += net_pnl
            self.total_profit += net_pnl
            self._registar_fecho(price1, price2, net_pnl, obs_atual)
            self._reset_posicao()
            self.position = 1
            self.entry_price_long = price1
            self.entry_price_short = price2
            self.num_contracts_ticker1, self.num_contracts_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
            self.holding_steps = 0
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 4:  # ds1l2: double SHORT1_LONG2 — só quando position==-1 (máscara garante)
            self.position = -2
            self.entry_price_double_long = price2
            self.entry_price_double_short = price1
            self.num_contracts_double_ticker1, self.num_contracts_double_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_double_ticker1, self.num_contracts_double_ticker2)
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 5:  # ds2l1: double SHORT2_LONG1 — só quando position==1 (máscara garante)
            self.position = 2
            self.entry_price_double_long = price1
            self.entry_price_double_short = price2
            self.num_contracts_double_ticker1, self.num_contracts_double_ticker2, alloc = self._contracts(price1, price2)
            self.allocated_capital += alloc
            self.balance -= self._transaction_cost(
                price1, price2, self.num_contracts_double_ticker1, self.num_contracts_double_ticker2)
            self._registar_abertura(action, price1, price2, obs_atual)

        elif action == 6 and self.position == -2:  # descale: fecha só a 2ª perna, mantém -1
            pnl = (self.num_contracts_double_ticker1 * (self.entry_price_double_short - price1)
                   + self.num_contracts_double_ticker2 * (price2 - self.entry_price_double_long))
            net_pnl = pnl - self._transaction_cost(
                price1, price2, self.num_contracts_double_ticker1, self.num_contracts_double_ticker2)
            self.balance += net_pnl
            self.total_profit += net_pnl
            self._registar_fecho(price1, price2, net_pnl, obs_atual)
            self.position = -1
            self.entry_price_double_long = 0.0
            self.entry_price_double_short = 0.0
            self.num_contracts_double_ticker1 = 0.0
            self.num_contracts_double_ticker2 = 0.0
            self._trade_aberto = {
                "par": f"{self.ticker1}_{self.ticker2}",
                "spread_type": self.spread_type,
                "tipo": "SHORT1_LONG2",
                "posicao": self.position,
                "data_entrada": self._data_step(self.current_step),
                "step_entrada": self.current_step,
                "preco_entrada_ticker1": self.entry_price_short,
                "preco_entrada_ticker2": self.entry_price_long,
                **{f"entrada_{k}": v for k, v in self._obs_para_dict(obs_atual).items()},
            }

        elif action == 7 and self.position == 2:  # descale: fecha só a 2ª perna, mantém +1
            pnl = (self.num_contracts_double_ticker1 * (price1 - self.entry_price_double_long)
                   + self.num_contracts_double_ticker2 * (self.entry_price_double_short - price2))
            net_pnl = pnl - self._transaction_cost(
                price1, price2, self.num_contracts_double_ticker1, self.num_contracts_double_ticker2)
            self.balance += net_pnl
            self.total_profit += net_pnl
            self._registar_fecho(price1, price2, net_pnl, obs_atual)
            self.position = 1
            self.entry_price_double_long = 0.0
            self.entry_price_double_short = 0.0
            self.num_contracts_double_ticker1 = 0.0
            self.num_contracts_double_ticker2 = 0.0
            self._trade_aberto = {
                "par": f"{self.ticker1}_{self.ticker2}",
                "spread_type": self.spread_type,
                "tipo": "SHORT2_LONG1",
                "posicao": self.position,
                "data_entrada": self._data_step(self.current_step),
                "step_entrada": self.current_step,
                "preco_entrada_ticker1": self.entry_price_long,
                "preco_entrada_ticker2": self.entry_price_short,
                **{f"entrada_{k}": v for k, v in self._obs_para_dict(obs_atual).items()},
            }

        elif action == 1:  # close — position != 0 garantido pela máscara
            if self.position == -1:
                pnl = (self.num_contracts_ticker1 * (self.entry_price_short - price1)
                       + self.num_contracts_ticker2 * (price2 - self.entry_price_long))
                net_pnl = pnl - self._transaction_cost(
                    price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
                self.balance += net_pnl
                self.total_profit += net_pnl
                self._registar_fecho(price1, price2, net_pnl, obs_atual)
                self._reset_posicao()
            elif self.position == 1:
                pnl = (self.num_contracts_ticker1 * (price1 - self.entry_price_long)
                       + self.num_contracts_ticker2 * (self.entry_price_short - price2))
                net_pnl = pnl - self._transaction_cost(
                    price1, price2, self.num_contracts_ticker1, self.num_contracts_ticker2)
                self.balance += net_pnl
                self.total_profit += net_pnl
                self._registar_fecho(price1, price2, net_pnl, obs_atual)
                self._reset_posicao()
            elif self.position == 2:
                pnl = (self.num_contracts_double_ticker1 * (price1 - self.entry_price_double_long)
                       + self.num_contracts_double_ticker2 * (self.entry_price_double_short - price2)
                       + self.num_contracts_ticker1 * (price1 - self.entry_price_long)
                       + self.num_contracts_ticker2 * (self.entry_price_short - price2))
                n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
                n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
                net_pnl = pnl - self._transaction_cost(price1, price2, n1, n2)
                self.balance += net_pnl
                self.total_profit += net_pnl
                self._registar_fecho(price1, price2, net_pnl, obs_atual)
                self._reset_posicao()
            elif self.position == -2:
                pnl = (self.num_contracts_double_ticker1 * (self.entry_price_double_short - price1)
                       + self.num_contracts_double_ticker2 * (price2 - self.entry_price_double_long)
                       + self.num_contracts_ticker1 * (self.entry_price_short - price1)
                       + self.num_contracts_ticker2 * (price2 - self.entry_price_long))
                n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
                n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
                net_pnl = pnl - self._transaction_cost(price1, price2, n1, n2)
                self.balance += net_pnl
                self.total_profit += net_pnl
                self._registar_fecho(price1, price2, net_pnl, obs_atual)
                self._reset_posicao()
        # action == 0 (wait): no-op explícito

        if self.position != 0:
            self.holding_steps += 1

        self.current_step += 1
        # Episode ends at block boundary only if flat — open position rides into next block
        at_boundary = (self.current_step in self._block_boundaries and self.position == 0)
        crossing_boundary = (self.current_step in self._block_boundaries and self.position != 0)
        done = at_boundary or self.current_step >= self.end_step
        truncated = False

        if crossing_boundary:
            step_cross = min(self.current_step, self.end_step)
            p1_cross, p2_cross = self._preco(step_cross)
            unrealized = self.compute_unrealized(p1_cross, p2_cross)
            equity_cross = self.balance + unrealized

            if not np.isfinite(equity_cross):
                # Dados inválidos no próximo bloco — força fecho para evitar NaN no equity curve
                net_pnl = unrealized if np.isfinite(unrealized) else 0.0
                n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
                n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
                net_pnl -= self._transaction_cost(p1_cross, p2_cross, n1, n2)
                self.balance += net_pnl
                self.total_profit += net_pnl
                self._registar_fecho(p1_cross, p2_cross, net_pnl,
                                     self._get_obs(step_cross), forcado=True)
                self._reset_posicao()
            else:
                z_now = float(self.z_scores_full[step_cross])
                pos_label = {1: "LONG1", -1: "SHORT1", 2: "DLONG1", -2: "DSHORT1"}.get(self.position, str(self.position))
                print(f"  [+HL] {self.ticker1}/{self.ticker2} ({self.spread_type}) | "
                      f"pos={pos_label} holding={self.holding_steps}steps | "
                      f"z={z_now:.2f} | unrealized={unrealized:+.2f}$ | step={self.current_step}")

        if done and self.position != 0:
            p1f, p2f = self._preco(self.end_step)
            obs_final = self._get_obs(self.end_step)
            pnl = self.compute_unrealized(p1f, p2f)
            n1 = self.num_contracts_ticker1 + self.num_contracts_double_ticker1
            n2 = self.num_contracts_ticker2 + self.num_contracts_double_ticker2
            net_pnl = pnl - self._transaction_cost(p1f, p2f, n1, n2)
            self.balance += net_pnl
            self.total_profit += net_pnl
            self._registar_fecho(p1f, p2f, net_pnl, obs_final, forcado=True)
            self._reset_posicao()

        obs_idx = min(self.current_step, self.end_step)

        # Mark-to-market: incremento de equity por step normalizado pelo capital inicial
        # Σ r_t = (equity_T − equity_0) / initial_balance = retorno total do episódio
        # (Moody & Saffell, 2001, IEEE Trans. Neural Networks; Zhang et al., 2020, J. Financial Data Science)
        p1_next, p2_next = self._preco(obs_idx)
        equity_curr = self.balance + self.compute_unrealized(p1_next, p2_next)
        delta = (equity_curr - equity_prev) / self.initial_balance
        raw = delta * (DOWNSIDE_SCALE if delta < 0 else 1.0)
        reward = float(np.clip(raw if np.isfinite(raw) else 0.0, -REWARD_CLIP, REWARD_CLIP))

        # Penalidade crescente por holding (Spooner et al., 2018): incentiva saída atempada
        hold_penalty = (-HOLDING_PENALTY * prev_holding_steps / MAX_HOLDING_STEPS
                        if prev_position != 0 else 0.0)

        # Penalidade fixa por fecho forçado no fim do episódio (posição aberta quando o tempo acaba)
        forced_penalty = -FORCED_CLOSE_PENALTY if (done and prev_position != 0) else 0.0

        # Penalidade por wait quando flat: desincentiva missed-entry
        wait_penalty = -WAIT_PENALTY if (action == 0 and prev_position == 0) else 0.0

        # Bónus por abertura de posição: equilibra sinal (entrar > esperar, sair com perda penalizado 2×)
        opening_reward = OPENING_REWARD if (prev_position == 0 and action in (2, 3)) else 0.0

        return self._get_obs(obs_idx), reward + hold_penalty + forced_penalty + wait_penalty + opening_reward, bool(done), bool(truncated), {
            "step": self.current_step,
            "total_profit": self.total_profit,
            "balance": self.balance,
            "position": self.position,
            "holding_steps": self.holding_steps,
        }

    def _reset_posicao(self):
        self.position = 0
        self.entry_price_long = 0.0
        self.entry_price_short = 0.0
        self.entry_price_double_long = 0.0
        self.entry_price_double_short = 0.0
        self.num_contracts_ticker1 = 0.0
        self.num_contracts_ticker2 = 0.0
        self.num_contracts_double_ticker1 = 0.0
        self.num_contracts_double_ticker2 = 0.0
        self.allocated_capital = 0.0
        self.holding_steps = 0

    def compute_unrealized(self, price1: float, price2: float) -> float:
        u = 0.0
        if self.position == -1:
            u = (self.num_contracts_ticker1 * (self.entry_price_short - price1)
                 + self.num_contracts_ticker2 * (price2 - self.entry_price_long))
        elif self.position == 1:
            u = (self.num_contracts_ticker1 * (price1 - self.entry_price_long)
                 + self.num_contracts_ticker2 * (self.entry_price_short - price2))
        elif self.position == 2:
            u = (self.num_contracts_double_ticker1 * (price1 - self.entry_price_double_long)
                 + self.num_contracts_double_ticker2 * (self.entry_price_double_short - price2)
                 + self.num_contracts_ticker1 * (price1 - self.entry_price_long)
                 + self.num_contracts_ticker2 * (self.entry_price_short - price2))
        elif self.position == -2:
            u = (self.num_contracts_double_ticker1 * (self.entry_price_double_short - price1)
                 + self.num_contracts_double_ticker2 * (price2 - self.entry_price_double_long)
                 + self.num_contracts_ticker1 * (self.entry_price_short - price1)
                 + self.num_contracts_ticker2 * (price2 - self.entry_price_long))
        return float(u)

    def get_trade_history_df(self) -> pd.DataFrame:
        if not self.trade_history:
            return pd.DataFrame()
        return pd.DataFrame(self.trade_history)

    def action_masks(self) -> np.ndarray:
        # 0=wait 1=close 2=s1l2 3=s2l1 4=ds1l2 5=ds2l1 6=descale_s1l2 7=descale_s2l1
        if self.position == 0:
            return np.array([True, False, True,  True,  False, False, False, False], dtype=np.bool_)
        elif self.position == -1:
            return np.array([True, True,  False, False, True,  False, False, False], dtype=np.bool_)
        elif self.position == 1:
            return np.array([True, True,  False, False, False, True,  False, False], dtype=np.bool_)
        elif self.position == -2:
            return np.array([True, True,  False, True,  False, False, True,  False], dtype=np.bool_)
        elif self.position == 2:
            return np.array([True, True,  True,  False, False, False, False, True ], dtype=np.bool_)
        return np.array([True, False, True,  True,  False, False, False, False], dtype=np.bool_)

    def render(self, mode="human", window=100, show_plot=True, figsize=(10, 4)):  # noqa: mode é gymnasium API
        plt.close("all")
        print(f"Step: {self.current_step}/{self.end_step} | Pos: {self.position} "
              f"| Balance: {self.balance:.2f} | PnL: {self.total_profit:.2f} "
              f"| {self.spread_type} | {self.ticker1}/{self.ticker2}")
        if not show_plot:
            return
        end_idx = min(self.current_step, self.end_step)
        start_idx = max(0, end_idx - window + 1)
        plt.figure(figsize=figsize)
        plt.plot(self.prices1[start_idx:end_idx + 1], label=self.ticker1, color="tab:blue")
        plt.plot(self.prices2[start_idx:end_idx + 1], label=self.ticker2,
                 color="tab:orange", alpha=0.9)
        plt.title(f"{self.ticker1}/{self.ticker2} [{self.spread_type}] | Balance {self.balance:.2f}")
        plt.xlabel("Step")
        plt.ylabel("Price")
        plt.legend(loc="best")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()

    def close(self):
        try:
            plt.close("all")
        except Exception:
            pass
        try:
            super().close()
        except Exception:
            pass