import numpy as np
import pandas as pd
import os
from sc_environment import SupplyChainEnvironment

# ── Base Stock Policy ────────────────────────────────────────────
def base_stock_policy(env, base_stock_levels):
    """
    Order up to base stock level each period.
    order = max(0, base_stock - inventory - pipeline)
    """
    env.reset(seed=42)
    done = False
    while not done:
        inv      = env.inventory
        pipeline = np.array([sum(q for q,_ in p) for p in env.pipeline])
        position = inv + pipeline
        orders   = np.maximum(0, base_stock_levels - position)
        orders   = np.clip(orders, 0, env.config["max_order"])
        _, _, done, _ = env.step(orders)
    return env.get_metrics()

# ── (s,S) Policy ─────────────────────────────────────────────────
def sS_policy(env, s_levels, S_levels):
    """
    Order up to S when inventory falls below s.
    """
    env.reset(seed=42)
    done = False
    while not done:
        orders = np.zeros(env.n)
        for e in range(env.n):
            if env.inventory[e] <= s_levels[e]:
                orders[e] = max(0, S_levels[e] - env.inventory[e])
        orders = np.clip(orders, 0, env.config["max_order"])
        _, _, done, _ = env.step(orders)
    return env.get_metrics()

# ── EOQ Policy ───────────────────────────────────────────────────
def eoq_policy(env, demand_mean):
    """
    Economic Order Quantity policy.
    EOQ = sqrt(2 * D * K / h)
    """
    cfg    = env.config
    eoq    = np.zeros(env.n)
    for e in range(env.n):
        D      = demand_mean
        K      = cfg["ordering_cost"][e]
        h      = cfg["holding_cost"][e]
        eoq[e] = np.sqrt(2 * D * K / max(h, 1e-8))

    env.reset(seed=42)
    done = False
    t    = 0
    while not done:
        # Order EOQ quantity at fixed intervals
        orders = np.zeros(env.n)
        for e in range(env.n):
            interval = max(1, int(eoq[e] / max(demand_mean, 1)))
            if t % interval == 0:
                orders[e] = eoq[e]
        orders = np.clip(orders, 0, cfg["max_order"])
        _, _, done, _ = env.step(orders)
        t += 1
    return env.get_metrics()

# ── Constant Order Policy ────────────────────────────────────────
def constant_policy(env, order_qty):
    """Order fixed quantity every period"""
    env.reset(seed=42)
    done = False
    while not done:
        orders = np.array(order_qty, dtype=float)
        orders = np.clip(orders, 0, env.config["max_order"])
        _, _, done, _ = env.step(orders)
    return env.get_metrics()

# ── Demand Tracking Policy ───────────────────────────────────────
def demand_tracking_policy(env, lookback=7):
    """Order based on recent average demand"""
    env.reset(seed=42)
    done = False
    while not done:
        t = env.t
        if t >= lookback:
            recent_demand = env.demand_seq[t-lookback:t].mean()
        else:
            recent_demand = env.config["demand_mean"]

        # Each echelon orders recent demand + safety stock
        safety  = env.config["demand_std"] if "demand_std" in env.config else 4
        orders  = np.array([
            recent_demand + safety * (env.n - e)
            for e in range(env.n)
        ])
        orders  = np.clip(orders, 0, env.config["max_order"])
        _, _, done, _ = env.step(orders)
    return env.get_metrics()


if __name__ == "__main__":
    OUT = r"G:\RESEARCH\supply_chain_project\#4 End-to-End RL Simulation\results"
    os.makedirs(f"{OUT}/model_scores", exist_ok=True)

    print("=" * 65)
    print("Phase 4 — Classical Baseline Policies")
    print("=" * 65)

    env = SupplyChainEnvironment()
    cfg = env.config
    dm  = cfg["demand_mean"]

    results = {}

    # 1. Constant order
    print("\n[1] Constant Order Policy...")
    m = constant_policy(env, [dm+5, dm+4, dm+3, dm+2])
    results["Constant Order"] = m
    print(f"    Service level: {m['service_level']:.1%} | "
          f"Cost: {m['total_cost']:,.0f} | "
          f"Bullwhip: {m['bullwhip_ratio']:.4f}")

    # 2. Demand tracking
    print("\n[2] Demand Tracking Policy...")
    m = demand_tracking_policy(env, lookback=7)
    results["Demand Tracking"] = m
    print(f"    Service level: {m['service_level']:.1%} | "
          f"Cost: {m['total_cost']:,.0f} | "
          f"Bullwhip: {m['bullwhip_ratio']:.4f}")

    # 3. Base stock
    print("\n[3] Base Stock Policy...")
    base_levels = np.array([dm*8, dm*6, dm*4, dm*3])
    m = base_stock_policy(env, base_levels)
    results["Base Stock"] = m
    print(f"    Service level: {m['service_level']:.1%} | "
          f"Cost: {m['total_cost']:,.0f} | "
          f"Bullwhip: {m['bullwhip_ratio']:.4f}")

    # 4. (s,S) policy
    print("\n[4] (s,S) Policy...")
    s_lvl = np.array([dm*2, dm*2, dm*1, dm*1])
    S_lvl = np.array([dm*8, dm*6, dm*4, dm*3])
    m = sS_policy(env, s_lvl, S_lvl)
    results["(s,S) Policy"] = m
    print(f"    Service level: {m['service_level']:.1%} | "
          f"Cost: {m['total_cost']:,.0f} | "
          f"Bullwhip: {m['bullwhip_ratio']:.4f}")

    # 5. EOQ
    print("\n[5] EOQ Policy...")
    m = eoq_policy(env, dm)
    results["EOQ"] = m
    print(f"    Service level: {m['service_level']:.1%} | "
          f"Cost: {m['total_cost']:,.0f} | "
          f"Bullwhip: {m['bullwhip_ratio']:.4f}")

    # Summary table
    print("\n" + "=" * 65)
    print("BASELINE SUMMARY")
    print("=" * 65)
    rows = []
    for name, m in results.items():
        rows.append({
            "policy"        : name,
            "service_level" : m["service_level"],
            "fill_rate"     : m["fill_rate_mean"],
            "total_cost"    : m["total_cost"],
            "holding_cost"  : m["holding_cost"],
            "backlog_cost"  : m["backlog_cost"],
            "bullwhip_ratio": m["bullwhip_ratio"]
        })

    df = pd.DataFrame(rows).sort_values(
        "service_level", ascending=False)
    print(df.to_string(index=False))
    df.to_csv(f"{OUT}/model_scores/baseline_results.csv", index=False)
    print("\nSaved to results/model_scores/baseline_results.csv")
    print("Day 4 complete!")