import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from sc_rl_env import SCGymEnv
from sc_disruption import DisruptionGymEnv

class CurriculumCallback(BaseCallback):
    def __init__(self, check_freq=5000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards    = []
        self.stages     = []

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            mean_r = np.mean([ep["r"] for ep in
                               self.model.ep_info_buffer
                               if "r" in ep] or [0])
            self.rewards.append(mean_r)
            if self.verbose:
                print(f"    Step {self.n_calls:6d} | "
                      f"Reward: {mean_r:.3f}")
        return True

def train_curriculum_ppo(total_timesteps_per_stage=50000,
                          save_path=None, verbose=1):
    """
    Curriculum learning — progressive difficulty:
    Stage 1: Normal environment (easy)
    Stage 2: Demand variability (medium)
    Stage 3: Disruptions (hard)
    Stage 4: All combined (expert)
    """
    all_rewards = []
    stage_boundaries = []

    # Stage 1 — Normal
    print("\n  Stage 1: Normal environment...")
    env1   = SCGymEnv()
    model  = PPO(
        "MlpPolicy", env1,
        learning_rate = 3e-4,
        n_steps       = 512,
        batch_size    = 64,
        n_epochs      = 10,
        gamma         = 0.99,
        ent_coef      = 0.01,
        verbose       = 0,
        policy_kwargs = dict(net_arch=[256, 256])
    )
    cb1 = CurriculumCallback(check_freq=5000, verbose=verbose)
    model.learn(total_timesteps=total_timesteps_per_stage,
                callback=cb1)
    all_rewards.extend(cb1.rewards)
    stage_boundaries.append(len(all_rewards))
    print(f"    Stage 1 done | "
          f"Final reward: {cb1.rewards[-1]:.3f}" if cb1.rewards else "")

    # Stage 2 — High demand variability
    print("\n  Stage 2: High demand variability...")
    config2 = SCGymEnv().sc_env.config.copy()
    config2["demand_std"] = 8  # Higher noise
    env2   = SCGymEnv(config2)
    model.set_env(env2)
    cb2 = CurriculumCallback(check_freq=5000, verbose=verbose)
    model.learn(total_timesteps=total_timesteps_per_stage,
                callback=cb2, reset_num_timesteps=False)
    all_rewards.extend(cb2.rewards)
    stage_boundaries.append(len(all_rewards))
    print(f"    Stage 2 done | "
          f"Final reward: {cb2.rewards[-1]:.3f}" if cb2.rewards else "")

    # Stage 3 — Demand spikes
    print("\n  Stage 3: Demand spike disruptions...")
    env3 = DisruptionGymEnv("demand_spike")
    model.set_env(env3)
    cb3 = CurriculumCallback(check_freq=5000, verbose=verbose)
    model.learn(total_timesteps=total_timesteps_per_stage,
                callback=cb3, reset_num_timesteps=False)
    all_rewards.extend(cb3.rewards)
    stage_boundaries.append(len(all_rewards))
    print(f"    Stage 3 done | "
          f"Final reward: {cb3.rewards[-1]:.3f}" if cb3.rewards else "")

    # Stage 4 — Mixed disruptions
    print("\n  Stage 4: Mixed disruptions (expert)...")
    env4 = DisruptionGymEnv("supplier_delay")
    model.set_env(env4)
    cb4 = CurriculumCallback(check_freq=5000, verbose=verbose)
    model.learn(total_timesteps=total_timesteps_per_stage,
                callback=cb4, reset_num_timesteps=False)
    all_rewards.extend(cb4.rewards)
    stage_boundaries.append(len(all_rewards))
    print(f"    Stage 4 done | "
          f"Final reward: {cb4.rewards[-1]:.3f}" if cb4.rewards else "")

    if save_path:
        model.save(save_path)
        print(f"\n  Saved: {save_path}")

    return model, all_rewards, stage_boundaries

def evaluate_curriculum(model, n_episodes=5):
    """Evaluate on normal + all disruption scenarios"""
    from sc_disruption import evaluate_under_disruption
    results = {}

    # Normal env
    env_normal = SCGymEnv()
    scores     = []
    for ep in range(n_episodes):
        obs, _  = env_normal.reset(seed=ep)
        done    = False
        ep_r    = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env_normal.step(action)
            ep_r += r
            done  = terminated or truncated
        scores.append(env_normal.get_metrics())
    results["Normal"] = {
        "service_level" : round(np.mean(
            [s["service_level"] for s in scores]), 4),
        "fill_rate_mean": round(np.mean(
            [s["fill_rate_mean"] for s in scores]), 4),
        "total_cost"    : round(np.mean(
            [s["total_cost"] for s in scores]), 2),
        "bullwhip_ratio": round(np.mean(
            [s["bullwhip_ratio"] for s in scores]), 4)
    }

    # Disruption scenarios
    for scenario in ["demand_spike","supplier_delay",
                      "demand_drop","warehouse_stockout"]:
        res = evaluate_under_disruption(
            model, scenario, n_episodes=3)
        results[scenario] = res

    return results

def plot_curriculum_curve(rewards, boundaries, save_path):
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(rewards, color="steelblue", linewidth=2)

    colors = ["green","orange","red","purple"]
    labels = ["Stage 1: Normal","Stage 2: High Variance",
               "Stage 3: Demand Spike","Stage 4: Supply Delay"]
    prev   = 0
    for i, (b, c, l) in enumerate(
            zip(boundaries, colors, labels)):
        ax.axvspan(prev, b, alpha=0.08, color=c, label=l)
        ax.axvline(x=b, color=c, linestyle="--",
                    alpha=0.5, linewidth=1)
        prev = b

    ax.set_xlabel("Training Checkpoint")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("Curriculum Learning — Progressive Training")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == "__main__":
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\figs"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\models"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)
    os.makedirs(OUT_MODELS, exist_ok=True)

    print("=" * 65)
    print("Phase 4 — Curriculum Learning PPO")
    print("=" * 65)
    print("  4 stages: Normal → High Variance → "
          "Disruption → Mixed")

    t0 = time.time()
    model, rewards, boundaries = train_curriculum_ppo(
        total_timesteps_per_stage = 50000,
        save_path = os.path.join(OUT_MODELS, "curriculum_ppo"),
        verbose   = 1
    )
    total_time = round(time.time() - t0, 2)

    plot_curriculum_curve(
        rewards, boundaries,
        os.path.join(OUT_FIGS, "curriculum_training.png"))

    print("\nEvaluating Curriculum PPO...")
    eval_results = evaluate_curriculum(model, n_episodes=5)

    rows = []
    for scenario, res in eval_results.items():
        print(f"  {scenario:25s} | "
              f"SL={res['service_level']:.1%} | "
              f"Cost={res['total_cost']:,.0f} | "
              f"BWE={res['bullwhip_ratio']:.3f}")
        rows.append({"scenario": scenario,
                      "method"  : "Curriculum PPO", **res})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_SCORES,
              "curriculum_results.csv"), index=False)

    print(f"\nTotal training time: {total_time}s")
    print("Saved to results/model_scores/curriculum_results.csv")
    print("Day 9 complete!")