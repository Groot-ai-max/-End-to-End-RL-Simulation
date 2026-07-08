import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os


class SupplyChainEnvironment:
    """
    Multi-echelon supply chain simulation.
    Structure: Supplier(0) → Warehouse(1) → Distributor(2) → Retailer(3)
    Uses synthetic demand calibrated to config demand_mean.
    """

    def __init__(self, config=None):
        self.config = config or self._default_config()
        self.n      = self.config["n_echelons"]
        self.names  = self.config["echelon_names"]
        self.obs_dim = self.n * 3 + 8
        self.reset()

    def _default_config(self):
        return {
            "n_echelons"    : 4,
            "echelon_names" : ["Supplier","Warehouse","Distributor","Retailer"],
            "init_inventory": [200, 150, 100, 80],
            "max_inventory" : [500, 400, 300, 200],
            "lead_time"     : [2, 2, 1, 1],
            "holding_cost"  : [0.1, 0.2, 0.4, 0.8],
            "backlog_cost"  : [0.5, 1.0, 2.0, 5.0],
            "ordering_cost" : [5., 4., 3., 2.],
            "max_order"     : [100, 80, 60, 50],
            "demand_mean"   : 15,
            "demand_std"    : 4,
            "horizon"       : 365,
        }

    def _generate_demand(self, seed=None):
        """Generate synthetic demand with seasonality + noise"""
        if seed is not None:
            np.random.seed(seed)
        cfg  = self.config
        T    = cfg["horizon"]
        mu   = cfg["demand_mean"]
        std  = cfg["demand_std"]
        t    = np.arange(T)

        # Seasonal + trend + noise
        seasonal = 1.0 + 0.3 * np.sin(2 * np.pi * t / 7)   # weekly
        annual   = 1.0 + 0.2 * np.sin(2 * np.pi * t / 365) # annual
        noise    = np.random.normal(0, std, T)
        demand   = (mu * seasonal * annual + noise).clip(1, mu * 4)
        return demand.astype(float)

    def reset(self, seed=None):
        cfg = self.config
        if seed is not None:
            np.random.seed(seed)

        self.demand_seq = self._generate_demand(seed)
        self.t          = 0
        self.inventory  = np.array(cfg["init_inventory"], dtype=float)
        self.backlog    = np.zeros(self.n)
        self.pipeline   = [[] for _ in range(self.n)]

        self.total_cost         = 0.0
        self.total_holding      = 0.0
        self.total_backlog_cost = 0.0
        self.total_ordering     = 0.0
        self.units_fulfilled    = 0.0
        self.units_demanded     = 0.0
        self.history            = []

        return self._obs()

    def _obs(self):
        cfg      = self.config
        t        = self.t
        inv_norm = self.inventory / np.array(cfg["max_inventory"])
        back_norm = np.clip(self.backlog / 50.0, 0, 5)
        pipe_norm = np.array([
            sum(q for q, _ in p) for p in self.pipeline
        ]) / 100.0

        hist = self.demand_seq[max(0, t-3):t]
        if len(hist) < 3:
            hist = np.pad(hist, (3 - len(hist), 0))
        hist_norm = hist / (cfg["demand_mean"] * 2)

        fut      = self.demand_seq[t:min(t+7, len(self.demand_seq))]
        forecast = np.array([fut.mean() / cfg["demand_mean"]]) if len(fut) > 0 else np.array([1.0])

        time_f = np.array([
            np.sin(2*np.pi*t/7),
            np.cos(2*np.pi*t/7),
            np.sin(2*np.pi*t/365),
            np.cos(2*np.pi*t/365),
        ])

        obs = np.concatenate([
            inv_norm, back_norm, pipe_norm,
            hist_norm, forecast, time_f
        ]).astype(np.float32)

        if len(obs) < self.obs_dim:
            obs = np.pad(obs, (0, self.obs_dim - len(obs)))
        return obs[:self.obs_dim]

    def step(self, actions):
        cfg     = self.config
        t       = self.t
        n       = self.n
        cost    = 0.0
        actions = np.clip(
            np.array(actions, dtype=float),
            0,
            np.array(cfg["max_order"], dtype=float)
        )

        # 1. Receive arriving pipeline inventory
        for e in range(n):
            arrived          = [q for q, arr in self.pipeline[e] if arr <= t]
            self.pipeline[e] = [(q, arr) for q, arr in self.pipeline[e] if arr > t]
            self.inventory[e] = min(
                self.inventory[e] + sum(arrived),
                cfg["max_inventory"][e]
            )

        # 2. Retailer fulfills customer demand
        demand               = float(self.demand_seq[min(t, len(self.demand_seq)-1)])
        self.units_demanded += demand
        retailer             = n - 1
        total_needed         = demand + self.backlog[retailer]
        shipped              = min(self.inventory[retailer], total_needed)
        self.inventory[retailer] -= shipped
        self.backlog[retailer]    = max(0, total_needed - shipped)
        fulfilled                 = min(shipped, demand)
        self.units_fulfilled     += fulfilled

        # 3. Each echelon orders from its upstream supplier
        # Retailer orders from Distributor, Distributor from Warehouse, etc.
        for e in range(n-1, -1, -1):
            order = actions[e]
            if order <= 0:
                continue

            cost += cfg["ordering_cost"][e]
            self.total_ordering += cfg["ordering_cost"][e]

            if e == 0:
                # Supplier has infinite stock
                self.pipeline[0].append((order, t + cfg["lead_time"][0]))
            else:
                upstream  = e - 1
                available = min(order, self.inventory[upstream])
                self.inventory[upstream] -= available
                self.backlog[upstream] = max(
                    0, order - available + self.backlog[upstream])
                if available > 0:
                    self.pipeline[e].append(
                        (available, t + cfg["lead_time"][e]))

        # 4. Holding and backlog costs
        for e in range(n):
            hc    = cfg["holding_cost"][e] * max(0, self.inventory[e])
            bc    = cfg["backlog_cost"][e] * max(0, self.backlog[e])
            cost += hc + bc
            self.total_holding      += hc
            self.total_backlog_cost += bc
        self.total_cost += cost

        # 5. Reward
        fill_rate = fulfilled / max(demand, 1.0)
        reward    = fill_rate * 10.0 - cost / 200.0

        self.history.append({
            "t"        : t,
            "demand"   : demand,
            "fulfilled": fulfilled,
            "fill_rate": fill_rate,
            "cost"     : cost,
            "inventory": self.inventory.copy(),
            "backlog"  : self.backlog.copy(),
            "actions"  : actions.copy()
        })

        self.t += 1
        done    = self.t >= cfg["horizon"]
        info    = {
            "cost"     : cost,
            "fill_rate": fill_rate,
            "demand"   : demand,
            "fulfilled": fulfilled,
            "inventory": self.inventory.copy(),
            "backlog"  : self.backlog.copy()
        }
        return self._obs(), reward, done, info

    def get_metrics(self):
        if not self.history:
            return {}
        hist_df    = pd.DataFrame(self.history)
        orders_all = np.array([h["actions"] for h in self.history])
        demand_arr = hist_df["demand"].values

        bwe_list = []
        for e in range(self.n):
            var_o = np.var(orders_all[:, e])
            var_d = np.var(demand_arr)
            bwe_list.append(round(var_o / max(var_d, 1e-8), 4))

        return {
            "total_cost"    : round(self.total_cost, 2),
            "holding_cost"  : round(self.total_holding, 2),
            "backlog_cost"  : round(self.total_backlog_cost, 2),
            "ordering_cost" : round(self.total_ordering, 2),
            "service_level" : round(
                self.units_fulfilled / max(self.units_demanded, 1), 4),
            "fill_rate_mean": round(hist_df["fill_rate"].mean(), 4),
            "bullwhip_ratio": round(float(np.mean(bwe_list)), 4),
            "avg_inventory" : [round(float(np.mean(
                [h["inventory"][e] for h in self.history])), 2)
                for e in range(self.n)],
            "avg_backlog"   : [round(float(np.mean(
                [h["backlog"][e] for h in self.history])), 2)
                for e in range(self.n)]
        }


if __name__ == "__main__":
    OUT = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results"
    os.makedirs(f"{OUT}/figs",         exist_ok=True)
    os.makedirs(f"{OUT}/model_scores", exist_ok=True)

    print("=" * 60)
    print("Phase 4 — Supply Chain Environment")
    print("=" * 60)

    env   = SupplyChainEnvironment()
    state = env.reset(seed=42)
    print(f"\nState dimension  : {len(state)}")
    print(f"Action dimension : {env.n}")
    print(f"Echelons         : {env.names}")
    print(f"Horizon          : {env.config['horizon']} days")
    print(f"Demand mean      : {env.config['demand_mean']}")
    print(f"Demand sample    : {env.demand_seq[:5].round(1)}")

    # Test constant-order policy
    print("\nRunning constant-order policy...")
    env.reset(seed=42)
    done = False
    while not done:
        actions = np.array([20, 18, 16, 15], dtype=float)
        state, reward, done, info = env.step(actions)

    metrics = env.get_metrics()
    print("\nConstant-order policy metrics:")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v}")

    hist_df = pd.DataFrame(env.history)
    hist_df.to_csv(f"{OUT}/model_scores/baseline_history.csv", index=False)

    # Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0,0].plot(hist_df["demand"],    label="Demand",    color="steelblue")
    axes[0,0].plot(hist_df["fulfilled"], label="Fulfilled", color="teal", linestyle="--")
    axes[0,0].set_title("Demand vs Fulfilled")
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    axes[0,1].plot(hist_df["fill_rate"], color="green", linewidth=1)
    axes[0,1].axhline(y=metrics["fill_rate_mean"], color="red",
                       linestyle="--",
                       label=f"Mean={metrics['fill_rate_mean']:.3f}")
    axes[0,1].set_title("Fill Rate over Time")
    axes[0,1].set_ylim(0, 1.1)
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)

    inv_data = np.array([h["inventory"] for h in env.history])
    for e, name in enumerate(env.names):
        axes[1,0].plot(inv_data[:, e], label=name)
    axes[1,0].set_title("Inventory Levels per Echelon")
    axes[1,0].legend(fontsize=8)
    axes[1,0].grid(True, alpha=0.3)

    back_data = np.array([h["backlog"] for h in env.history])
    for e, name in enumerate(env.names):
        axes[1,1].plot(back_data[:, e], label=name)
    axes[1,1].set_title("Backlog per Echelon")
    axes[1,1].legend(fontsize=8)
    axes[1,1].grid(True, alpha=0.3)

    plt.suptitle(
        f"Supply Chain Environment | "
        f"Service Level = {metrics['service_level']:.1%}",
        fontsize=13)
    plt.tight_layout()
    plt.savefig(f"{OUT}/figs/environment_baseline.png", dpi=150)
    plt.close()

    print(f"\nSaved: results/figs/environment_baseline.png")
    print("Day 2 complete!")