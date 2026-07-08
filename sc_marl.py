import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from sc_environment import SupplyChainEnvironment


# ── Single Echelon Environment ───────────────────────────────────
class SingleEchelonEnv(gym.Env):
    """
    Environment for one echelon agent in MARL setting.
    Each agent controls ordering for its own echelon.
    Agents share the same supply chain environment.
    """
    def __init__(self, echelon_id, shared_env, obs_dim=20):
        super().__init__()
        self.echelon_id  = echelon_id
        self.shared_env  = shared_env
        self.obs_dim     = obs_dim
        max_order        = shared_env.config["max_order"][echelon_id]

        self.observation_space = spaces.Box(
            low=-5.0, high=5.0,
            shape=(obs_dim,), dtype=np.float32)
        self.action_space = spaces.Box(
            low=0.0, high=float(max_order),
            shape=(1,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        obs = self.shared_env.reset(seed=seed)
        return obs, {}

    def step(self, action):
        # Build full action vector — other echelons use default
        full_action = self.shared_env.config["demand_mean"] * np.ones(
            self.shared_env.n)
        full_action[self.echelon_id] = float(action[0])
        obs, reward, done, info = self.shared_env.step(full_action)
        return obs, reward, done, False, info


# ── MARL Coordinator ─────────────────────────────────────────────
class MARLCoordinator:
    """
    Trains one PPO agent per echelon.
    Agents are trained independently but share environment.
    """
    def __init__(self, env_config=None):
        self.env_config  = env_config
        self.sc_env      = SupplyChainEnvironment(env_config)
        self.n_echelons  = self.sc_env.n
        self.agents      = {}
        self.rewards_hist = {e: [] for e in range(self.n_echelons)}

    def train(self, total_timesteps=50000, verbose=1):
        print(f"  Training {self.n_echelons} agents independently...")

        for e in range(self.n_echelons):
            name = self.sc_env.names[e]
            print(f"\n  Agent {e} — {name}")

            env   = SingleEchelonEnv(e, self.sc_env)
            model = PPO(
                "MlpPolicy", env,
                learning_rate = 3e-4,
                n_steps       = 256,
                batch_size    = 64,
                n_epochs      = 10,
                gamma         = 0.99,
                ent_coef      = 0.01,
                verbose       = 0,
                policy_kwargs = dict(net_arch=[128, 128])
            )

            class EchelonCallback(BaseCallback):
                def __init__(self, eid, rewards_hist, freq=5000):
                    super().__init__()
                    self.eid          = eid
                    self.rewards_hist = rewards_hist
                    self.freq         = freq

                def _on_step(self):
                    if self.n_calls % self.freq == 0:
                        mean_r = np.mean([
                            ep["r"] for ep in
                            self.model.ep_info_buffer
                            if "r" in ep] or [0])
                        self.rewards_hist[self.eid].append(mean_r)
                        print(f"    Step {self.n_calls:6d} | "
                              f"Reward: {mean_r:.3f}")
                    return True

            cb = EchelonCallback(e, self.rewards_hist)
            t0 = time.time()
            model.learn(total_timesteps=total_timesteps,
                        callback=cb)
            elapsed = round(time.time() - t0, 2)
            print(f"    Done in {elapsed}s")
            self.agents[e] = model

    def evaluate(self, n_episodes=5, seed=0):
        results = []
        for ep in range(n_episodes):
            sc  = SupplyChainEnvironment(self.env_config)
            obs = sc.reset(seed=seed + ep)
            done = False

            while not done:
                # Each agent decides its own echelon's order
                actions = np.zeros(self.n_echelons)
                for e, model in self.agents.items():
                    a, _ = model.predict(
                        obs.astype(np.float32),
                        deterministic=True)
                    actions[e] = float(a[0])

                obs, _, done, _ = sc.step(actions)

            m = sc.get_metrics()
            results.append(m)

        return {
            "service_level" : round(np.mean(
                [r["service_level"]   for r in results]), 4),
            "fill_rate_mean": round(np.mean(
                [r["fill_rate_mean"]  for r in results]), 4),
            "total_cost"    : round(np.mean(
                [r["total_cost"]      for r in results]), 2),
            "bullwhip_ratio": round(np.mean(
                [r["bullwhip_ratio"]  for r in results]), 4),
        }

    def save_agents(self, folder):
        os.makedirs(folder, exist_ok=True)
        for e, model in self.agents.items():
            path = os.path.join(folder, f"marl_agent_{e}")
            model.save(path)
            print(f"  Saved agent {e}: {path}")

    def plot_rewards(self, save_path):
        fig, axes = plt.subplots(
            1, self.n_echelons, figsize=(14, 4))
        colors = ["steelblue","teal","coral","purple"]
        for e in range(self.n_echelons):
            r = self.rewards_hist[e]
            if r:
                axes[e].plot(r, color=colors[e], linewidth=2)
            axes[e].set_title(f"Agent {e} — {self.sc_env.names[e]}")
            axes[e].set_xlabel("Checkpoint")
            axes[e].set_ylabel("Mean Reward")
            axes[e].grid(True, alpha=0.3)
        plt.suptitle("MARL — Per-Echelon Training Curves",
                     fontsize=13)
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
    print("Phase 4 — Multi-Agent RL (MARL)")
    print("=" * 65)
    print(f"  One PPO agent per echelon")
    print(f"  Agents trained independently")
    print(f"  Evaluated with coordinated execution")

    # Train MARL
    marl = MARLCoordinator()
    marl.train(total_timesteps=50000, verbose=1)

    # Evaluate
    print("\nEvaluating MARL (coordinated)...")
    eval_res = marl.evaluate(n_episodes=5)
    print(f"  Service level  : {eval_res['service_level']:.1%}")
    print(f"  Fill rate      : {eval_res['fill_rate_mean']:.3f}")
    print(f"  Total cost     : {eval_res['total_cost']:,.0f}")
    print(f"  Bullwhip ratio : {eval_res['bullwhip_ratio']:.4f}")

    # Save agents
    marl.save_agents(os.path.join(OUT_MODELS, "marl_agents"))

    # Plot
    marl.plot_rewards(os.path.join(OUT_FIGS, "marl_training.png"))

    # Save results
    result = {"method": "MARL", **eval_res}
    pd.DataFrame([result]).to_csv(
        os.path.join(OUT_SCORES, "marl_results.csv"), index=False)

    print("\n" + "=" * 65)
    print("MARL RESULTS")
    print("=" * 65)
    for k, v in eval_res.items():
        print(f"  {k:20s}: {v}")
    print("\nSaved to results/model_scores/marl_results.csv")
    print("Day 7 complete!")