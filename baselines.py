import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from replay_buffer import ReplayBuffer
from rl_core import SharedQLearner, mlp


#  Greedy
def greedy_policy(env):
    meas = env._meas
    taken = set()
    actions = np.zeros(env.num_agents, dtype=np.int64)
    for i in np.argsort(-meas["snr_db"]):
        free = [k for k in range(env.num_rbs) if k not in taken] or list(range(env.num_rbs))
        rb = min(free, key=lambda k: meas["inr_db"][i, k])
        taken.add(rb)
        actions[i] = rb * env.L + (env.L - 1)
    return actions


#  DQN
class DQNAgent(SharedQLearner):
    def __init__(self, state_dim: int, action_dim: int, cfg):
        super().__init__(state_dim, action_dim, cfg, use_double=False)


#  DDQN
class DDQNAgent(SharedQLearner):
    def __init__(self, state_dim: int, action_dim: int, cfg):
        super().__init__(state_dim, action_dim, cfg, use_double=True)


#  DDPG
class DDPGAgent:
    def __init__(self, state_dim: int, num_rbs: int, num_power_levels: int, cfg):
        self.cfg = cfg
        self.K, self.L = num_rbs, num_power_levels
        h = cfg.hidden_dim
        self.actor, self.actor_t = mlp(state_dim, 2, h), mlp(state_dim, 2, h)
        self.critic, self.critic_t = mlp(state_dim + 2, 1, h), mlp(state_dim + 2, 1, h)
        self.actor_t.load_state_dict(self.actor.state_dict())
        self.critic_t.load_state_dict(self.critic.state_dict())
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=cfg.ddpg_actor_lr)
        self.critic_opt = optim.Adam(self.critic.parameters(), lr=cfg.ddpg_critic_lr)
        self.replay = ReplayBuffer(cfg.replay_size, state_dim, (2,), np.float32)
        self.env_steps = 0
        self.warmup_env_steps = int(np.ceil(cfg.min_replay_for_train / cfg.num_d2d))
        self._last_u = None

    def _pi(self, net, s):
        return torch.tanh(net(s))

    def _q(self, net, s, u):
        return net(torch.cat([s, u], dim=-1))

    def noise_std(self) -> float:
        frac = min(1.0, self.env_steps / self.cfg.epsilon_decay_env_steps)
        return self.cfg.ddpg_noise_start + frac * (self.cfg.ddpg_noise_end - self.cfg.ddpg_noise_start)

    def quantize(self, u):
        k = np.minimum(np.floor((u[:, 0] + 1.0) / 2.0 * self.K), self.K - 1).astype(np.int64)
        l = np.minimum(np.floor((u[:, 1] + 1.0) / 2.0 * self.L), self.L - 1).astype(np.int64)
        return k * self.L + l

    def act(self, states, greedy: bool = False):
        n = len(states)
        if not greedy and self.env_steps < self.warmup_env_steps:
            u = np.random.uniform(-1.0, 1.0, size=(n, 2))
        else:
            with torch.no_grad():
                u = self._pi(self.actor, torch.as_tensor(states)).numpy()
            if not greedy:
                u = np.clip(u + self.noise_std() * np.random.randn(n, 2), -1.0, 1.0)
        self._last_u = u.astype(np.float32)
        return self.quantize(self._last_u)

    def observe(self, states, actions, rewards, next_states, done=False):
        self.replay.push_many(states, self._last_u, rewards, next_states)
        self.env_steps += 1

    def _soft_update(self, net, target):
        with torch.no_grad():
            for p, pt in zip(net.parameters(), target.parameters()):
                pt.mul_(1.0 - self.cfg.ddpg_tau).add_(self.cfg.ddpg_tau * p)

    def train_step(self):
        if len(self.replay) < self.cfg.min_replay_for_train:
            return
        s, u, r, ns = (torch.as_tensor(x) for x in self.replay.sample(self.cfg.batch_size))
        with torch.no_grad():
            y = r.unsqueeze(1) + self.cfg.gamma * self._q(self.critic_t, ns, self._pi(self.actor_t, ns))
        critic_loss = F.smooth_l1_loss(self._q(self.critic, s, u), y)
        self.critic_opt.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_clip)
        self.critic_opt.step()

        actor_loss = -self._q(self.critic, s, self._pi(self.actor, s)).mean()
        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), self.cfg.grad_clip)
        self.actor_opt.step()

        self._soft_update(self.actor, self.actor_t)
        self._soft_update(self.critic, self.critic_t)


class MAPPOAgent:
    def __init__(self, state_dim: int, action_dim: int, cfg):
        self.cfg = cfg
        self.actor = mlp(state_dim, action_dim, cfg.hidden_dim)
        self.critic = mlp(state_dim, 1, cfg.hidden_dim)
        self.params = list(self.actor.parameters()) + list(self.critic.parameters())
        self.opt = optim.Adam(self.params, lr=cfg.ppo_lr)
        self.buf = {k: [] for k in ("s", "a", "logp", "v", "r", "v_next", "end")}
        self._last = None

    def act(self, states, greedy: bool = False):
        s = torch.as_tensor(states)
        with torch.no_grad():
            logits = self.actor(s)
            if greedy:
                return logits.argmax(dim=1).numpy().astype(np.int64)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            self._last = (dist.log_prob(a).numpy(), self.critic(s).squeeze(1).numpy())
        return a.numpy().astype(np.int64)

    def observe(self, states, actions, rewards, next_states, done=False):
        logp, v = self._last
        with torch.no_grad():
            v_next = self.critic(torch.as_tensor(next_states)).squeeze(1).numpy()
        for k, x in (("s", states), ("a", actions), ("logp", logp), ("v", v), ("r", rewards), ("v_next", v_next)):
            self.buf[k].append(np.asarray(x))
        self.buf["end"].append(done)

    def train_step(self):
        c = self.cfg
        if len(self.buf["r"]) < c.ppo_rollout_steps:
            return
        r, v, v_next = (np.stack(self.buf[k]) for k in ("r", "v", "v_next"))       
        adv = np.zeros_like(r)
        last = np.zeros(r.shape[1])
        for t in reversed(range(len(r))):                                       
            last = r[t] + c.gamma * v_next[t] - v[t] + \
                (0.0 if self.buf["end"][t] else c.gamma * c.ppo_gae_lambda * last)
            adv[t] = last
        S = torch.as_tensor(np.concatenate(self.buf["s"]))
        A = torch.as_tensor(np.concatenate(self.buf["a"]))
        LP = torch.as_tensor(np.concatenate(self.buf["logp"]))
        RET = torch.as_tensor((adv + v).reshape(-1), dtype=torch.float32)
        ADV = torch.as_tensor(adv.reshape(-1), dtype=torch.float32)
        ADV = (ADV - ADV.mean()) / (ADV.std() + 1e-8)
        for _ in range(c.ppo_epochs):
            perm = torch.randperm(len(S))
            for i in range(0, len(S), c.ppo_minibatch):
                idx = perm[i:i + c.ppo_minibatch]
                dist = torch.distributions.Categorical(logits=self.actor(S[idx]))
                ratio = torch.exp(dist.log_prob(A[idx]) - LP[idx])
                surr = torch.min(ratio * ADV[idx], torch.clamp(ratio, 1 - c.ppo_clip, 1 + c.ppo_clip) * ADV[idx])
                v_loss = F.mse_loss(self.critic(S[idx]).squeeze(1), RET[idx])
                loss = -surr.mean() + c.ppo_value_coef * v_loss - c.ppo_entropy_coef * dist.entropy().mean()
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.params, c.ppo_max_grad_norm)
                self.opt.step()
        self.buf = {k: [] for k in self.buf}                                     
