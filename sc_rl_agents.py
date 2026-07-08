import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO, A2C, DDPG
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.noise import NormalActionNoise
from sc_rl_env import SCGymEnv

# ── Training callback ────────────────────────────────────────────
class SCCallback(BaseCallback):
    def __init__(self, check_freq=2000, verbose=0):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards    = []
        self.sl_history = []

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            mean_r = np.mean([ep["r"] for ep in
                               self.model.ep_info_buffer
                               if "r" in ep] or [0])
            self.rewards.append(mean_r)
            if self.verbose:
                print(f"  Step {self.n_calls:6d} | "
                      f"Mean reward: {mean_r:.3f}")
        return True

# ── Train agent ──────────────────────────────────────────────────
def train_agent(algo_name, env, total_timesteps=50000,
                save_path=None, verbose=1):
    callback = SCCallback(check_freq=5000, verbose=verbose)

    if algo_name == "PPO":
        model = PPO(
            "MlpPolicy", env,
            learning_rate  = 3e-4,
            n_steps        = 512,
            batch_size     = 64,
            n_epochs       = 10,
            gamma          = 0.99,
            gae_lambda     = 0.95,
            ent_coef       = 0.01,
            clip_range     = 0.2,
            verbose        = 0,
            policy_kwargs  = dict(net_arch=[256, 256])
        )
    elif algo_name == "A2C":
        model = A2C(
            "MlpPolicy", env,
            learning_rate = 7e-4,
            n_steps       = 5,
            gamma         = 0.99,
            gae_lambda    = 1.0,
            ent_coef      = 0.01,
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256])
        )
    elif algo_name == "DDPG":
        n_actions    = env.action_space.shape[0]
        action_noise = NormalActionNoise(
            mean  = np.zeros(n_actions),
            sigma = 0.1 * np.ones(n_actions)
        )
        model = DDPG(
            "MlpPolicy", env,
            learning_rate = 1e-3,
            buffer_size   = 10000,
            batch_size    = 64,
            gamma         = 0.99,
            action_noise  = action_noise,
            verbose       = 0,
            policy_kwargs = dict(net_arch=[256, 256])
        )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps,
                callback=callback)
    elapsed = round(time.time() - t0, 2)

    if save_path:
        model.save(save_path)
        print(f"  Saved: {save_path}")

    return model, callback.rewards, elapsed

# ── Evaluate agent ───────────────────────────────────────────────
def evaluate_agent(model, env_config=None, n_episodes=5, seed=0):
    results = []
    for ep in range(n_episodes):
        env      = SCGymEnv(env_config)
        obs, _   = env.reset(seed=seed + ep)
        done     = False
        ep_reward = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, info = env.step(action)
            ep_reward += reward
            done       = terminated or truncated
        m = env.get_metrics()
        m["episode_reward"] = round(ep_reward, 2)
        results.append(m)

    avg = {
        "service_level" : round(np.mean([r["service_level"]
                                          for r in results]), 4),
        "fill_rate_mean": round(np.mean([r["fill_rate_mean"]
                                          for r in results]), 4),
        "total_cost"    : round(np.mean([r["total_cost"]
                                          for r in results]), 2),
        "bullwhip_ratio": round(np.mean([r["bullwhip_ratio"]
                                          for r in results]), 4),
        "episode_reward": round(np.mean([r["episode_reward"]
                                          for r in results]), 2)
    }
    return avg

# ── Plot training curves ─────────────────────────────────────────
def plot_training_curves(all_rewards, save_path):
    fig, ax = plt.subplots(figsize=(10, 5))
    colors  = {"PPO": "steelblue", "A2C": "teal", "DDPG": "coral"}
    for name, rewards in all_rewards.items():
        ax.plot(rewards, label=name,
                color=colors.get(name, "gray"), linewidth=2)
    ax.set_xlabel("Checkpoint (x5000 steps)")
    ax.set_ylabel("Mean Episode Reward")
    ax.set_title("RL Agent Training Curves")
    ax.legend()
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
    print("Phase 4 — RL Agent Training")
    print("=" * 65)

    TIMESTEPS  = 50000
    all_rewards = {}
    results     = []

    for algo in ["PPO", "A2C", "DDPG"]:
        print(f"\nTraining {algo}...")
        env   = SCGymEnv()
        model, rewards, elapsed = train_agent(
            algo, env,
            total_timesteps = TIMESTEPS,
            save_path       = os.path.join(OUT_MODELS, f"{algo}_sc"),
            verbose         = 1
        )
        all_rewards[algo] = rewards

        print(f"  Evaluating {algo}...")
        eval_res = evaluate_agent(model, n_episodes=5)
        eval_res["method"]    = algo
        eval_res["train_time"] = elapsed
        results.append(eval_res)

        print(f"  Service level  : {eval_res['service_level']:.1%}")
        print(f"  Fill rate      : {eval_res['fill_rate_mean']:.3f}")
        print(f"  Total cost     : {eval_res['total_cost']:,.0f}")
        print(f"  Bullwhip ratio : {eval_res['bullwhip_ratio']:.4f}")
        print(f"  Train time     : {elapsed}s")

    # Plot training curves
    plot_training_curves(
        all_rewards,
        os.path.join(OUT_FIGS, "rl_training_curves.png")
    )

    # Save results
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_SCORES, "rl_results.csv"), index=False)

    print("\n" + "=" * 65)
    print("RL AGENT RESULTS SUMMARY")
    print("=" * 65)
    print(df[["method","service_level","fill_rate_mean",
              "total_cost","bullwhip_ratio","train_time"]
             ].to_string(index=False))
    print("\nSaved to results/model_scores/rl_results.csv")
    print("Day 5 complete!")