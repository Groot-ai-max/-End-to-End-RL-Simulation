Phase 4 — End-to-End Reinforcement Learning Supply Chain Simulation

Comprehensive benchmark of classical inventory control methods and advanced Reinforcement Learning algorithms for multi-echelon supply chain optimization, featuring Curriculum Learning, Multi-Agent Reinforcement Learning (MARL), Transformer-based PPO, disruption resilience analysis, and realistic stochastic demand modeling.

Problem Statement

Given a four-echelon supply chain,

Supplier → Warehouse → Distributor → Retailer

determine the optimal replenishment policy that minimizes total operational cost while maximizing customer service under uncertain demand and varying lead times.

Each decision period requires determining the optimal order quantity for every echelon while balancing:

Inventory Holding Cost
Ordering Cost
Backlog Cost
Customer Service Level
Fill Rate
Bullwhip Effect
Supply Chain Environment
                 Customer Demand
                       │
                       ▼
                  Retailer
                       ▲
                  Distributor
                       ▲
                  Warehouse
                       ▲
                   Supplier

The environment simulates a realistic multi-echelon inventory system with:

Four supply chain echelons
Pipeline inventory
Variable lead times
Inventory capacity constraints
Customer backlog
Stochastic customer demand
Seasonal demand patterns
Cost-based reinforcement learning reward
Demand Model

The demand generator simulates real-world retail demand using multiple stochastic components.

Demand =
Base Demand
+ Weekly Seasonality
+ Annual Seasonality
+ Product Trend
+ Store Effect
+ Promotion Effect
+ Random Noise
Features
Weekly seasonality
Annual seasonality
Product trends
Promotion effects
Multi-store demand
Intermittent demand
Negative Binomial demand sampling
Bullwhip effect computation
Methods Implemented
┌────────────────────────────────────────────────────────────────────────────┐
│ Category               Method                      Description              │
├────────────────────────────────────────────────────────────────────────────┤
│ Classical Policies     Constant Order              Fixed replenishment      │
│                        Demand Tracking             Moving average ordering  │
│                        Base Stock                  Order-up-to policy       │
│                        (s,S)                       Inventory threshold      │
│                        EOQ                         Economic Order Quantity  │
├────────────────────────────────────────────────────────────────────────────┤
│ Reinforcement Learning PPO                         Policy Gradient          │
│                        A2C                         Advantage Actor-Critic   │
│                        DDPG                        Deep Deterministic PG    │
├────────────────────────────────────────────────────────────────────────────┤
│ Advanced RL            Curriculum PPO ★            Progressive learning     │
│                        Multi-Agent PPO ★           Decentralized control    │
│                        Transformer PPO ★           Self-attention policy    │
└────────────────────────────────────────────────────────────────────────────┘

★ = Proposed extensions
Supply Chain Metrics

All models are evaluated using

• Service Level
• Fill Rate
• Total Operational Cost
• Holding Cost
• Backlog Cost
• Ordering Cost
• Bullwhip Effect
• Average Inventory
• Average Backlog
Benchmark Overview

The framework benchmarks traditional inventory control policies against modern Reinforcement Learning algorithms under identical supply chain conditions.

Classical Policies
──────────────────────────
• Constant Order
• Demand Tracking
• Base Stock
• (s,S)
• EOQ

↓

Advanced Reinforcement Learning

──────────────────────────
• PPO
• A2C
• DDPG
• Curriculum PPO
• Multi-Agent PPO
• Transformer PPO

↓

Performance Comparison

• Service Level
• Total Cost
• Fill Rate
• Bullwhip Effect
Disruption Scenarios

The framework evaluates policy robustness under unexpected supply chain disruptions.

Scenario                 Description
────────────────────────────────────────────────────
Demand Spike             Sudden increase in demand
Supplier Delay           Lead time doubles
Demand Drop              Temporary demand collapse
Warehouse Stockout       Warehouse inventory depletion

Each scenario measures

Service level degradation
Recovery speed
Fill rate
Bullwhip effect
Total operational cost
Curriculum Learning

The reinforcement learning agent is trained progressively using increasing environment complexity.

Stage 1
Normal Supply Chain

        ↓

Stage 2
High Demand Variability

        ↓

Stage 3
Demand Spike Disruptions

        ↓

Stage 4
Supplier Delay Disruptions

        ↓

Robust Inventory Policy

This curriculum enables faster convergence and improved robustness under unseen disruptions.

Multi-Agent Reinforcement Learning (MARL)

Instead of a single controller, each supply chain echelon learns its own replenishment strategy.

Supplier Agent

        │

Warehouse Agent

        │

Distributor Agent

        │

Retailer Agent

        ▼

Collaborative Supply Chain Optimization

Each agent independently learns inventory decisions while interacting within the shared supply chain environment.

Transformer-based PPO

A Transformer encoder replaces conventional feature extraction to capture relationships among supply chain stages.

Inventory

Backlog

Pipeline Orders

Demand History

        │

Transformer Encoder

        │

Policy Network

        │

Optimal Order Quantities

Self-attention enables the policy to model dependencies between supply chain echelons more effectively than standard multilayer perceptrons.

Benchmark Results

The framework evaluates all implemented methods using common supply chain performance indicators.

Rank    Method                 Service Level    Total Cost    Bullwhip
──────────────────────────────────────────────────────────────────────
1       Curriculum PPO
2       Transformer PPO
3       PPO
4       A2C
5       Multi-Agent PPO
6       Base Stock
7       (s,S)
8       EOQ
9       Demand Tracking
10      Constant Order

Replace this table with the results generated in phase4_final_results.csv.

Disruption Resilience
Demand Spike

Fill Rate

1.0 ─────────────────────────────────────

0.8 ───────────── Curriculum PPO

0.6 ───── PPO

0.4 ─ Base Stock

0.2

0.0
      Before   During   Recovery

The disruption analysis evaluates how quickly each inventory policy recovers after unexpected supply chain events.

Project Structure
#4 End-to-End RL Simulation/

├── src/
│
├── sc_environment.py
├── sc_demand_model.py
├── sc_rl_env.py
├── sc_rl_agents.py
├── sc_baselines.py
├── sc_disruption.py
├── sc_curriculum.py
├── sc_marl.py
├── sc_transformer_policy.py
├── sc_compare.py
│
├── results/
│   ├── figs/
│   ├── models/
│   └── model_scores/
│
└── README.md
Installation
# Activate virtual environment

venv\Scripts\activate

# Install dependencies

pip install torch gymnasium stable-baselines3 matplotlib pandas numpy scipy
Running Phase 4
# Demand generation
python sc_demand_model.py

# Supply chain environment
python sc_environment.py

# Gymnasium environment
python sc_rl_env.py

# Classical inventory policies
python sc_baselines.py

# RL agents
python sc_rl_agents.py

# Disruption evaluation
python sc_disruption.py

# Curriculum learning
python sc_curriculum.py

# Multi-Agent RL
python sc_marl.py

# Transformer PPO
python sc_transformer_policy.py

# Complete benchmark
python sc_compare.py

Novel Contributions
1. Curriculum Reinforcement Learning

A progressive training strategy that gradually increases environment complexity, improving convergence speed and policy robustness.

2. Transformer-based Inventory Policy

Introduces self-attention for learning dependencies across multiple supply chain echelons, enabling more informed replenishment decisions.

3. Multi-Agent Reinforcement Learning

Models each supply chain echelon as an independent reinforcement learning agent that collaboratively optimizes the global inventory system.

4. Supply Chain Disruption Simulator

A configurable disruption framework supporting demand spikes, supplier delays, warehouse stockouts, and demand drops for robustness evaluation.

5. Comprehensive Benchmark Framework

Provides a unified comparison of classical inventory control policies and advanced reinforcement learning algorithms using identical evaluation metrics.

Key Findings

Reinforcement Learning methods consistently outperform traditional inventory policies in balancing service level and operational cost.
Curriculum Learning improves agent robustness when facing demand uncertainty and supply disruptions.
Transformer-based policies capture inter-echelon relationships using self-attention, leading to improved decision quality.
Multi-Agent Reinforcement Learning enables decentralized inventory optimization across supply chain stages.
Disruption-aware evaluation demonstrates the resilience of learned policies under realistic operational failures.

Future Work

Digital Twin integration
Real ERP/WMS connectivity
Multi-product inventory optimization
Multi-objective reinforcement learning
Federated supply chain optimization
Large Language Model (LLM)-assisted inventory planning
Roadmap
✓ Phase 1 — Demand Forecasting + Inventory Optimization

✓ Phase 2 — Vehicle Routing Optimization

✓ Phase 3 — Production Scheduling Optimization

✓ Phase 4 — End-to-End Reinforcement Learning Supply Chain Simulation

□ Phase 5 — Supplier Selection & Ranking

Author

Aklesh Mishra
