import torch
import torch.nn as nn
import numpy as np
import os
from stable_baselines3 import PPO
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sc_rl_env import SCGymEnv

# ── Transformer Feature Extractor ────────────────────────────────
class TransformerExtractor(BaseFeaturesExtractor):
    """
    Attention-based feature extractor for supply chain state.
    Encodes echelon-wise features using self-attention.
    """
    def __init__(self, observation_space, features_dim=128,
                 n_heads=4, n_layers=2):
        super().__init__(observation_space, features_dim)
        obs_dim    = observation_space.shape[0]
        self.n_ech = 4   # number of echelons

        # Per-echelon feature size
        self.ech_feat = 3  # inv, backlog, pipeline per echelon
        self.glob_feat = obs_dim - self.n_ech * self.ech_feat

        # Project each echelon to embedding dim
        self.ech_embed = nn.Linear(self.ech_feat, 32)

        # Self-attention over echelons
        encoder_layer  = nn.TransformerEncoderLayer(
            d_model    = 32,
            nhead      = n_heads if 32 % n_heads == 0 else 4,
            dim_feedforward = 64,
            dropout    = 0.1,
            batch_first= True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=n_layers)

        # Global context encoder
        self.global_enc = nn.Sequential(
            nn.Linear(self.glob_feat, 32),
            nn.ReLU(),
            nn.Linear(32, 32)
        )

        # Final projection
        self.final = nn.Sequential(
            nn.Linear(32 * self.n_ech + 32, features_dim),
            nn.ReLU()
        )

    def forward(self, obs):
        B = obs.shape[0]
        n = self.n_ech
        f = self.ech_feat

        # Split echelon features
        ech_feats  = obs[:, :n*f].reshape(B, n, f)
        glob_feats = obs[:, n*f:]

        if glob_feats.shape[1] != self.glob_feat:
            pad = torch.zeros(
                B, self.glob_feat - glob_feats.shape[1],
                device=obs.device)
            glob_feats = torch.cat([glob_feats, pad], dim=1)

        # Encode echelons
        ech_emb   = self.ech_embed(ech_feats)
        ech_attn  = self.transformer(ech_emb)
        ech_flat  = ech_attn.reshape(B, -1)

        # Encode global
        glob_enc  = self.global_enc(glob_feats)

        # Combine
        combined  = torch.cat([ech_flat, glob_enc], dim=1)
        return self.final(combined)


def train_transformer_ppo(total_timesteps=100000,
                           save_path=None, verbose=1):
    import time
    from stable_baselines3.common.callbacks import BaseCallback

    class TCallback(BaseCallback):
        def __init__(self, freq=5000, verbose=0):
            super().__init__(verbose)
            self.freq    = freq
            self.rewards = []

        def _on_step(self):
            if self.n_calls % self.freq == 0:
                mean_r = np.mean([ep["r"] for ep in
                                   self.model.ep_info_buffer
                                   if "r" in ep] or [0])
                self.rewards.append(mean_r)
                if self.verbose:
                    print(f"  Step {self.n_calls:6d} | "
                          f"Mean reward: {mean_r:.3f}")
            return True

    env      = SCGymEnv()
    callback = TCallback(freq=5000, verbose=verbose)

    model = PPO(
        "MlpPolicy", env,
        learning_rate = 3e-4,
        n_steps       = 512,
        batch_size    = 64,
        n_epochs      = 10,
        gamma         = 0.99,
        ent_coef      = 0.01,
        clip_range    = 0.2,
        verbose       = 0,
        policy_kwargs = dict(
            features_extractor_class  = TransformerExtractor,
            features_extractor_kwargs = dict(
                features_dim = 128,
                n_heads      = 4,
                n_layers     = 2
            ),
            net_arch = [256, 256]
        )
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps, callback=callback)
    elapsed = round(time.time() - t0, 2)

    if save_path:
        model.save(save_path)
        print(f"  Saved: {save_path}")

    return model, callback.rewards, elapsed


def evaluate_transformer(model, n_episodes=5):
    results = []
    for ep in range(n_episodes):
        env      = SCGymEnv()
        obs, _   = env.reset(seed=ep)
        done     = False
        ep_r     = 0
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, r, terminated, truncated, info = env.step(action)
            ep_r += r
            done  = terminated or truncated
        m = env.get_metrics()
        m["episode_reward"] = round(ep_r, 2)
        results.append(m)

    return {
        "service_level" : round(np.mean(
            [r["service_level"]  for r in results]), 4),
        "fill_rate_mean": round(np.mean(
            [r["fill_rate_mean"] for r in results]), 4),
        "total_cost"    : round(np.mean(
            [r["total_cost"]     for r in results]), 2),
        "bullwhip_ratio": round(np.mean(
            [r["bullwhip_ratio"] for r in results]), 4),
        "episode_reward": round(np.mean(
            [r["episode_reward"] for r in results]), 2)
    }


if __name__ == "__main__":
    import pandas as pd
    import matplotlib.pyplot as plt

    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\figs"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results\models"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)
    os.makedirs(OUT_MODELS, exist_ok=True)

    print("=" * 65)
    print("Phase 4 — Transformer PPO Policy")
    print("=" * 65)

    # Test extractor
    import gymnasium as gym
    env        = SCGymEnv()
    obs_space  = env.observation_space
    extractor  = TransformerExtractor(obs_space,
                                       features_dim=128)
    test_obs   = torch.FloatTensor(env.reset()[0]).unsqueeze(0)
    out        = extractor(test_obs)
    print(f"\nTransformer extractor:")
    print(f"  Input  : {test_obs.shape}")
    print(f"  Output : {out.shape}")
    print(f"  Params : {sum(p.numel() for p in extractor.parameters()):,}")

    # Train
    print(f"\nTraining Transformer PPO (100k steps)...")
    model, rewards, elapsed = train_transformer_ppo(
        total_timesteps = 100000,
        save_path       = os.path.join(OUT_MODELS, "TransformerPPO_sc"),
        verbose         = 1
    )

    # Evaluate
    print("\nEvaluating Transformer PPO...")
    eval_res = evaluate_transformer(model, n_episodes=5)
    print(f"  Service level  : {eval_res['service_level']:.1%}")
    print(f"  Fill rate      : {eval_res['fill_rate_mean']:.3f}")
    print(f"  Total cost     : {eval_res['total_cost']:,.0f}")
    print(f"  Bullwhip ratio : {eval_res['bullwhip_ratio']:.4f}")
    print(f"  Train time     : {elapsed}s")

    # Plot
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, color="purple", linewidth=2)
    plt.xlabel("Checkpoint (x5000 steps)")
    plt.ylabel("Mean Reward")
    plt.title("Transformer PPO Training Curve")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_FIGS,
                "transformer_ppo_curve.png"), dpi=150)
    plt.close()
    print(f"Saved: results/figs/transformer_ppo_curve.png")

    # Save
    result = {"method": "Transformer PPO", **eval_res,
               "train_time": elapsed}
    pd.DataFrame([result]).to_csv(
        os.path.join(OUT_SCORES, "transformer_results.csv"),
        index=False)
    print("Saved to results/model_scores/transformer_results.csv")
    print("Day 6 complete!")