import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import numpy as np
import optuna
import torch
import json
import os
import sys
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from stable_baselines3.common.vec_env import DummyVecEnv

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "core"))
from pair_trading_env_teste3 import PairTradingEnvTeste3, load_datasets_from_precomputed
from optuna_masked_ppo_teste3 import (
    SPREAD_TYPE, TESTE_ID, RESULTS_DIR, FEATURES_DIR,
    OPTUNA_DB, STUDY_NAME, N_ENVS, TRAIN_TIMESTEPS, EVAL_EPISODES,
    NET_ARCH_MAP, IS_WINDOWS,
    _get_action_mask, _make_env, _make_vec_env, _avaliar_modelo,
)


def avaliar_pareto_no_test():
    print(f"A carregar estudo: {STUDY_NAME}")

    datasets_train = load_datasets_from_precomputed(split="train", spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)
    datasets_test  = load_datasets_from_precomputed(split="test",  spread_type=SPREAD_TYPE, features_dir=FEATURES_DIR)

    study = optuna.load_study(study_name=STUDY_NAME, storage=OPTUNA_DB)
    pareto = study.best_trials

    print(f"\n=== Fronteira de Pareto — Val ({len(pareto)} trials) ===")
    for t in pareto:
        print(
            f"  Trial {t.number:>3d} "
            f"| Sortino(val): {t.values[0]:+.4f} "
            f"| MDD(val): {-t.values[1]:.2%} "
            f"| lr={t.params.get('learning_rate', '?'):.2e} "
            f"| arch={t.params.get('net_arch', '?')}"
        )

    print(f"\n=== A avaliar {len(pareto)} trials no Test Set ===")
    pareto_entries = []

    for t in pareto:
        params = t.params
        print(f"\n  Re-treino Trial {t.number} (arch={params['net_arch']}, lr={params['learning_rate']:.2e})...")

        vec_env = _make_vec_env(datasets_train, n_envs=N_ENVS, random_start=True)
        model = MaskablePPO(
            policy="MlpPolicy", env=vec_env,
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
            verbose=0,
            device="cuda" if torch.cuda.is_available() else "cpu",
        )
        model.learn(total_timesteps=TRAIN_TIMESTEPS)
        vec_env.close()

        sortino_test, neg_mdd_test = _avaliar_modelo(model, datasets_test, n_episodes=EVAL_EPISODES)

        print(
            f"  Trial {t.number:>3d} "
            f"| Sortino val={t.values[0]:+.4f} → test={sortino_test:+.4f} "
            f"| MDD val={-t.values[1]:.2%} → test={-neg_mdd_test:.2%}"
        )

        pareto_entries.append({
            "trial": t.number,
            "sortino_val": t.values[0],
            "max_drawdown_val": -t.values[1],
            "sortino_test": sortino_test,
            "max_drawdown_test": -neg_mdd_test,
            "params": params,
        })

    os.makedirs(RESULTS_DIR, exist_ok=True)
    output_path = os.path.join(RESULTS_DIR, "pareto.json")
    with open(output_path, "w") as f:
        json.dump(pareto_entries, f, indent=2)

    print(f"\n=== Resumo Final ===")
    for e in sorted(pareto_entries, key=lambda x: x["sortino_test"], reverse=True):
        print(
            f"  Trial {e['trial']:>3d} "
            f"| Sortino val={e['sortino_val']:+.4f} test={e['sortino_test']:+.4f} "
            f"| MDD val={e['max_drawdown_val']:.2%} test={e['max_drawdown_test']:.2%}"
        )

    print(f"\nFronteira de Pareto guardada em: {output_path}")


if __name__ == "__main__":
    avaliar_pareto_no_test()
