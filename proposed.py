from env import FL_INPUT_DIM
from federated import FederatedRiskTrainer
from rl_core import SharedQLearner

class ProposedDDQNAgent(SharedQLearner):
    def __init__(self, state_dim: int, action_dim: int, cfg, aggregator: str = "trust", seed: int = 0):
        super().__init__(state_dim, action_dim, cfg, use_double=True)
        self.risk_estimator = FederatedRiskTrainer(cfg, FL_INPUT_DIM, aggregator=aggregator, seed=seed)

    def attach(self, env):
        env.attach_risk_model(self.risk_estimator)

    def federated_round(self, env):
        self.risk_estimator.aggregate(env.local_fl_buffers)
