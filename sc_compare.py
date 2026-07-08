import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sc_environment import SupplyChainEnvironment
from sc_rl_env import SCGymEnv
from sc_baselines import (base_stock_policy, sS_policy,
                           eoq_policy, constant_policy,
                           demand_tracking_policy)
from stable_baselines3 import PPO, A2C

OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\model_scores"
OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\figs"
OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\models"

def evaluate_model(model, n_episodes=5):
    scores = []
    for ep in range(n_episodes):
        env    = SCGymEnv()
        obs, _ = env.reset(seed=ep)
        done   = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
        scores.append(env.get_metrics())
    return {
        "service_level" : round(np.mean(
            [s["service_level"]   for s in scores]), 4),
        "fill_rate_mean": round(np.mean(
            [s["fill_rate_mean"]  for s in scores]), 4),
        "total_cost"    : round(np.mean(
            [s["total_cost"]      for s in scores]), 2),
        "holding_cost"  : round(np.mean(
            [s["holding_cost"]    for s in scores]), 2),
        "backlog_cost"  : round(np.mean(
            [s["backlog_cost"]    for s in scores]), 2),
        "bullwhip_ratio": round(np.mean(
            [s["bullwhip_ratio"]  for s in scores]), 4)
    }

if __name__ == "__main__":
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)

    print("=" * 70)
    print("PHASE 4 — COMPLETE BENCHMARK RESULTS")
    print("=" * 70)

    env = SupplyChainEnvironment()
    cfg = env.config
    dm  = cfg["demand_mean"]
    results = []

    # ── Classical baselines ──────────────────────────────────────
    print("\n[1] Classical Baselines")
    classics = {
        "Constant Order"  : lambda: constant_policy(env, [dm+5,dm+4,dm+3,dm+2]),
        "Demand Tracking" : lambda: demand_tracking_policy(env),
        "Base Stock"      : lambda: base_stock_policy(env, np.array([dm*8,dm*6,dm*4,dm*3])),
        "(s,S) Policy"    : lambda: sS_policy(env,
                             np.array([dm*2,dm*2,dm*1,dm*1]),
                             np.array([dm*8,dm*6,dm*4,dm*3])),
        "EOQ"             : lambda: eoq_policy(env, dm),
    }
    for name, fn in classics.items():
        m = fn()
        print(f"  {name:20s} | SL={m['service_level']:.1%} | "
              f"Cost={m['total_cost']:>12,.0f} | "
              f"BWE={m['bullwhip_ratio']:.4f}")
        results.append({"method": name, **m})

    # ── RL agents ────────────────────────────────────────────────
    print("\n[2] RL Agents")
    rl_models = {
        "PPO"            : os.path.join(OUT_MODELS, "PPO_sc"),
        "A2C"            : os.path.join(OUT_MODELS, "A2C_sc"),
        "Curriculum PPO" : os.path.join(OUT_MODELS, "curriculum_ppo"),
    }
    dummy_env = SCGymEnv()
    for name, path in rl_models.items():
        try:
            if "A2C" in name:
                model = A2C.load(path, env=dummy_env)
            else:
                model = PPO.load(path, env=dummy_env)
            m = evaluate_model(model, n_episodes=5)
            print(f"  {name:20s} | SL={m['service_level']:.1%} | "
                  f"Cost={m['total_cost']:>12,.0f} | "
                  f"BWE={m['bullwhip_ratio']:.4f}")
            results.append({"method": name, **m})
        except Exception as e:
            print(f"  {name:20s} | SKIP: {e}")

    # ── Build final table ────────────────────────────────────────
    df = pd.DataFrame(results).sort_values(
        "service_level", ascending=False).reset_index(drop=True)
    df["rank"] = range(1, len(df)+1)

    print("\n" + "=" * 70)
    print("FINAL RANKING")
    print("=" * 70)
    print(df[["rank","method","service_level","fill_rate_mean",
              "total_cost","bullwhip_ratio"]].to_string(index=False))

    df.to_csv(os.path.join(OUT_SCORES,
              "phase4_final_results.csv"), index=False)

    # ── Plot 1: Service level comparison ────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = ["#1D9E75" if "PPO" in m or "A2C" in m or
               "Curriculum" in m else "#888780"
               for m in df["method"]]

    axes[0].barh(df["method"], df["service_level"],
                  color=colors, edgecolor="white")
    axes[0].set_xlabel("Service Level")
    axes[0].set_title("Service Level — All Methods")
    axes[0].axvline(x=0.95, color="red", linestyle="--",
                     alpha=0.5, label="95% target")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3, axis="x")

    axes[1].barh(df["method"], df["total_cost"]/1000,
                  color=colors, edgecolor="white")
    axes[1].set_xlabel("Total Cost (K)")
    axes[1].set_title("Total Cost — All Methods (lower is better)")
    axes[1].grid(True, alpha=0.3, axis="x")

    plt.suptitle("Phase 4 — Complete Method Comparison", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIGS, "phase4_comparison.png"),
                dpi=150)
    plt.close()
    print(f"\nSaved: results/figs/phase4_comparison.png")

    # ── Plot 2: Bullwhip effect ──────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 5))
    bwe_colors = ["#E24B4A" if v > 2 else "#1D9E75"
                   for v in df["bullwhip_ratio"]]
    ax.barh(df["method"], df["bullwhip_ratio"],
             color=bwe_colors, edgecolor="white")
    ax.axvline(x=1.0, color="black", linestyle="--",
                alpha=0.5, label="BWE=1 (ideal)")
    ax.axvline(x=2.0, color="red", linestyle="--",
                alpha=0.5, label="BWE=2 (threshold)")
    ax.set_xlabel("Bullwhip Effect Ratio")
    ax.set_title("Bullwhip Effect — All Methods (lower is better)")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIGS, "bullwhip_comparison.png"),
                dpi=150)
    plt.close()
    print(f"Saved: results/figs/bullwhip_comparison.png")

    print("\n" + "=" * 70)
    print("Phase 4 complete!")
    print(f"Methods compared : {len(df)}")
    print(f"Best method      : {df.iloc[0]['method']}")
    print(f"Best SL          : {df.iloc[0]['service_level']:.1%}")
    print(f"Best cost        : {df.iloc[0]['total_cost']:,.0f}")
    print("=" * 70)