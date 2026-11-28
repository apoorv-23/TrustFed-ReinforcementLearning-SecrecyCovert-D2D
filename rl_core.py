import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from replay_buffer import ReplayBuffer

def mlp(inp: int, out: int, hidden: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class SharedQLearner:
    def __init__(self, state_dim: int, action_dim: int, cfg, use_double: bool):
        self.cfg = cfg
        self.action_dim = action_dim
        self.use_double = use_double
        self.online = mlp(state_dim, action_dim, cfg.hidden_dim)
        self.target = mlp(state_dim, action_dim, cfg.hidden_dim)
        self.target.load_state_dict(self.online.state_dict())
        self.optimizer = optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.replay = ReplayBuffer(cfg.replay_size, state_dim)
        self.env_steps = 0
        self.train_steps = 0

    def epsilon(self) -> float:
        frac = min(1.0, self.env_steps / self.cfg.epsilon_decay_env_steps)
        return self.cfg.epsilon_start + frac * (self.cfg.epsilon_end - self.cfg.epsilon_start)

    def act(self, states, greedy: bool = False):
        with torch.no_grad():
            actions = self.online(torch.as_tensor(states)).argmax(dim=1).numpy()
        if not greedy:
            explore = np.random.rand(len(actions)) < self.epsilon()
            actions[explore] = np.random.randint(0, self.action_dim, size=int(explore.sum()))
        return actions.astype(np.int64)

    def observe(self, states, actions, rewards, next_states, done=False):
        self.replay.push_many(states, actions, rewards, next_states)
        self.env_steps += 1

    def train_step(self):
        if len(self.replay) < self.cfg.min_replay_for_train:
            return
        s, a, r, ns = (torch.as_tensor(x) for x in self.replay.sample(self.cfg.batch_size))
        q = self.online(s).gather(1, a.unsqueeze(1))
        with torch.no_grad():
            if self.use_double:         
                nq = self.target(ns).gather(1, self.online(ns).argmax(dim=1, keepdim=True))
            else:
                nq = self.target(ns).max(dim=1, keepdim=True)[0]
            y = r.unsqueeze(1) + self.cfg.gamma * nq
        loss = F.smooth_l1_loss(q, y)    
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.cfg.grad_clip)
        self.optimizer.step()
        self.train_steps += 1
        if self.train_steps % self.cfg.target_update_freq == 0:
            self.target.load_state_dict(self.online.state_dict())
