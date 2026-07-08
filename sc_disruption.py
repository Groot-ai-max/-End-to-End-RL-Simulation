import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, A2C
from sc_environment import SupplyChainEnvironment
from sc_rl_env import SCGymEnv

# ── Disruption Scenarios ─────────────────────────────────────────
DISRUPTION_SCENARIOS = {
    "demand_spike": {
        "description": "Sudden 3x demand surge at day 100-120",
        "start"      : 100,
        "duration"   : 20,
        "severity"   : 3.0,
        "type"       : "demand"
    },
    "supplier_delay": {
        "description": "Supplier lead time doubles at day 150-180",
        "start"      : 150,
        "duration"   : 30,
        "severity"   : 2.0,
        "type"       : "lead_time"
    },
    "demand_drop": {
        "description": "Demand drops 70% at day 200-220",
        "start"      : 200,
        "duration"   : 20,
        "severity"   : 0.3,
        "type"       : "demand"
    },
    "warehouse_stockout": {
        "description": "Warehouse inventory forced to zero at day 80",
        "start"      : 80,
        "duration"   : 5,
        "severity"   : 0.0,
        "type"       : "stockout"
    }
}


class DisruptionEnv(SupplyChainEnvironment):
    """
    Supply chain environment with injected disruptions.
    Tests agent resilience and recovery speed.
    """
    def __init__(self, scenario_name, config=None):
        self.scenario      = DISRUPTION_SCENARIOS[scenario_name]
        self.scenario_name = scenario_name
        self.base_lead_times = None
        super().__init__(config)

    def reset(self, seed=None):
        obs = super().reset(seed=seed)
        self.base_lead_times = list(self.config["lead_time"])
        return obs

    def step(self, actions):
        t        = self.t
        scenario = self.scenario
        start    = scenario["start"]
        end      = start + scenario["duration"]
        active   = start <= t < end

        # Apply disruption
        if active:
            if scenario["type"] == "demand":
                # Modify demand sequence
                orig = self.demand_seq[t]
                self.demand_seq[t] = orig * scenario["severity"]

            elif scenario["type"] == "lead_time":
                # Double lead times
                for e in range(self.n):
                    self.config["lead_time"][e] = int(
                        self.base_lead_times[e] * scenario["severity"])

            elif scenario["type"] == "stockout":
                # Force warehouse to zero
                self.inventory[1] = 0

        else:
            # Restore lead times after disruption
            if scenario["type"] == "lead_time" and self.base_lead_times:
                self.config["lead_time"] = list(self.base_lead_times)

        result = super().step(actions)

        # Track disruption period
        if len(self.history) > 0:
            self.history[-1]["disruption_active"] = active

        return result


class DisruptionGymEnv(SCGymEnv):
    """Gymnasium wrapper for disruption environment"""
    def __init__(self, scenario_name, config=None):
        import gymnasium as gym
        from gymnasium import spaces
        gym.Env.__init__(self)
        self.sc_env  = DisruptionEnv(scenario_name, config)
        self.discrete = False
        self.n        = self.sc_env.n

        self.observation_space = spaces.Box(
            low=-5.0, high=5.0,
            shape=(self.sc_env.obs_dim,), dtype=np.float32)
        max_orders = np.array(
            self.sc_env.config["max_order"], dtype=np.float32)
        self.action_space = spaces.Box(
            low=np.zeros(self.n, dtype=np.float32),
            high=max_orders, dtype=np.float32)


def evaluate_under_disruption(model, scenario_name,
                                n_episodes=3, seed=0):
    """Evaluate a trained model under disruption scenario"""
    results     = []
    fill_rates  = []

    for ep in range(n_episodes):
        env  = DisruptionEnv(scenario_name)
        obs  = env.reset(seed=seed + ep)
        done = False

        while not done:
            if model is not None:
                gym_obs = obs.astype(np.float32)
                action, _ = model.predict(gym_obs,
                                           deterministic=True)
            else:
                # Constant baseline
                action = np.array([20, 18, 16, 15], dtype=float)

            obs, _, done, _ = env.step(action)

        m = env.get_metrics()
        results.append(m)
        fill_rates.append([h["fill_rate"] for h in env.history])

    return {
        "service_level" : round(np.mean(
            [r["service_level"]   for r in results]), 4),
        "fill_rate_mean": round(np.mean(
            [r["fill_rate_mean"]  for r in results]), 4),
        "total_cost"    : round(np.mean(
            [r["total_cost"]      for r in results]), 2),
        "bullwhip_ratio": round(np.mean(
            [r["bullwhip_ratio"]  for r in results]), 4),
        "fill_rate_series": np.mean(fill_rates, axis=0)
    }


def compute_recovery_time(fill_rates, scenario,
                           threshold=0.8):
    """
    Compute how many days it takes to recover
    to threshold fill rate after disruption ends.
    """
    end_day = scenario["start"] + scenario["duration"]
    for i in range(end_day, len(fill_rates)):
        if fill_rates[i] >= threshold:
            return i - end_day
    return len(fill_rates) - end_day


def plot_disruption_comparison(results_dict, scenario_name,
                                scenario, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    colors  = {"Constant": "gray", "A2C": "steelblue",
                "PPO": "teal"}
    start   = scenario["start"]
    end     = start + scenario["duration"]

    for method, res in results_dict.items():
        fr = res["fill_rate_series"]
        axes[0].plot(fr, label=method,
                     color=colors.get(method, "purple"),
                     linewidth=1.5, alpha=0.8)

    axes[0].axvspan(start, end, alpha=0.15,
                    color="red", label="Disruption")
    axes[0].axhline(y=0.8, color="red", linestyle="--",
                    alpha=0.5, label="80% threshold")
    axes[0].set_title(f"Fill Rate — {scenario_name}")
    axes[0].set_xlabel("Day")
    axes[0].set_ylabel("Fill Rate")
    axes[0].legend(fontsize=8)
    axes[0].grid(True, alpha=0.3)
    axes[0].set_ylim(0, 1.1)

    # Bar chart comparison
    methods = list(results_dict.keys())
    sl_vals = [results_dict[m]["service_level"] for m in methods]
    cost_vals = [results_dict[m]["total_cost"] / 1000 for m in methods]

    x   = np.arange(len(methods))
    w   = 0.35
    ax2 = axes[1]
    b1  = ax2.bar(x - w/2, sl_vals, w,
                   label="Service Level",
                   color="steelblue", alpha=0.8)
    ax3 = ax2.twinx()
    b2  = ax3.bar(x + w/2, cost_vals, w,
                   label="Cost (K)",
                   color="coral", alpha=0.8)

    ax2.set_xticks(x)
    ax2.set_xticklabels(methods)
    ax2.set_ylabel("Service Level")
    ax3.set_ylabel("Total Cost (K)")
    ax2.set_title("Performance Comparison")
    ax2.set_ylim(0, 1.1)
    ax2.legend(loc="upper left", fontsize=8)
    ax3.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3, axis="y")

    plt.suptitle(
        f"Disruption Analysis: {scenario['description']}",
        fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\figs"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\models"

    print("=" * 65)
    print("Phase 4 — Disruption Resilience Analysis")
    print("=" * 65)

    # Load best RL model (A2C)
    try:
        a2c_model = A2C.load(
            os.path.join(OUT_MODELS, "A2C_sc"),
            env=SCGymEnv())
        print("Loaded A2C model")
    except:
        print("Training A2C first...")
        from sc_rl_agents import train_agent
        env       = SCGymEnv()
        a2c_model, _, _ = train_agent(
            "A2C", env, total_timesteps=50000,
            save_path=os.path.join(OUT_MODELS, "A2C_sc"),
            verbose=0)

    all_results = []

    for scenario_name, scenario in DISRUPTION_SCENARIOS.items():
        print(f"\n{'─'*55}")
        print(f"Scenario: {scenario_name}")
        print(f"  {scenario['description']}")

        results_dict = {}

        # Constant baseline
        print("  Testing Constant policy...")
        res = evaluate_under_disruption(
            None, scenario_name, n_episodes=3)
        results_dict["Constant"] = res
        rt  = compute_recovery_time(
            res["fill_rate_series"], scenario)
        print(f"  Constant: SL={res['service_level']:.1%} | "
              f"Recovery={rt} days")

        # A2C
        print("  Testing A2C...")
        res_a2c = evaluate_under_disruption(
            a2c_model, scenario_name, n_episodes=3)
        results_dict["A2C"] = res_a2c
        rt_a2c = compute_recovery_time(
            res_a2c["fill_rate_series"], scenario)
        print(f"  A2C:      SL={res_a2c['service_level']:.1%} | "
              f"Recovery={rt_a2c} days")

        # Plot
        plot_disruption_comparison(
            results_dict, scenario_name, scenario,
            os.path.join(OUT_FIGS,
                         f"disruption_{scenario_name}.png"))

        all_results.append({
            "scenario"            : scenario_name,
            "constant_sl"         : results_dict["Constant"]["service_level"],
            "a2c_sl"              : results_dict["A2C"]["service_level"],
            "constant_cost"       : results_dict["Constant"]["total_cost"],
            "a2c_cost"            : results_dict["A2C"]["total_cost"],
            "constant_recovery"   : compute_recovery_time(
                results_dict["Constant"]["fill_rate_series"], scenario),
            "a2c_recovery"        : rt_a2c,
            "a2c_improvement_sl"  : round(
                res_a2c["service_level"] -
                results_dict["Constant"]["service_level"], 4)
        })

    # Save
    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(OUT_SCORES,
              "disruption_results.csv"), index=False)

    print("\n" + "=" * 65)
    print("DISRUPTION RESILIENCE SUMMARY")
    print("=" * 65)
    print(df[["scenario","constant_sl","a2c_sl",
              "constant_recovery","a2c_recovery",
              "a2c_improvement_sl"]].to_string(index=False))
    print("\nSaved to results/model_scores/disruption_results.csv")
    print("Day 8 complete!")