import numpy as np
import gymnasium as gym
from gymnasium import spaces
from sc_environment import SupplyChainEnvironment

class SCGymEnv(gym.Env):
    """
    Gymnasium wrapper for SupplyChainEnvironment.
    Supports both single-agent and multi-agent modes.
    """
    metadata = {"render_modes": []}

    def __init__(self, config=None, discrete=False):
        super().__init__()
        self.sc_env   = SupplyChainEnvironment(config)
        self.discrete = discrete
        self.n        = self.sc_env.n

        # Observation space
        self.observation_space = spaces.Box(
            low   = -5.0,
            high  =  5.0,
            shape = (self.sc_env.obs_dim,),
            dtype = np.float32
        )

        # Action space — continuous order quantities
        max_orders = np.array(
            self.sc_env.config["max_order"], dtype=np.float32)

        if discrete:
            # Discretize: 0, 5, 10, 15, 20, 25, 30...
            self.action_space = spaces.MultiDiscrete(
                [int(m//5) + 1 for m in max_orders])
        else:
            self.action_space = spaces.Box(
                low   = np.zeros(self.n, dtype=np.float32),
                high  = max_orders,
                dtype = np.float32
            )

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        obs = self.sc_env.reset(seed=seed)
        return obs, {}

    def step(self, action):
        if self.discrete:
            action = (np.array(action) * 5).astype(float)
        obs, reward, done, info = self.sc_env.step(action)
        return obs, reward, done, False, info

    def get_metrics(self):
        return self.sc_env.get_metrics()

    def get_history(self):
        return self.sc_env.history


if __name__ == "__main__":
    import pandas as pd

    print("=" * 55)
    print("Phase 4 — Gymnasium RL Environment")
    print("=" * 55)

    env = SCGymEnv()
    obs, _ = env.reset(seed=42)

    print(f"\nObs space  : {env.observation_space}")
    print(f"Action space: {env.action_space}")
    print(f"Obs shape  : {obs.shape}")
    print(f"Obs sample : {obs[:6].round(3)}")

    # Stable Baselines3 compatibility check
    from stable_baselines3.common.env_checker import check_env
    check_env(env, warn=True)
    print("\nSB3 env check passed!")

    # Quick rollout
    obs, _ = env.reset(seed=42)
    done   = False
    total_reward = 0
    while not done:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        done = terminated or truncated

    metrics = env.get_metrics()
    print(f"\nRandom policy rollout:")
    print(f"  Total reward   : {total_reward:.2f}")
    print(f"  Service level  : {metrics['service_level']:.1%}")
    print(f"  Fill rate mean : {metrics['fill_rate_mean']:.3f}")
    print(f"  Bullwhip ratio : {metrics['bullwhip_ratio']}")
    print("\nGym environment ready!")
    print("=" * 55)