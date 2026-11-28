import copy
import hashlib
import json
import multiprocessing as mp
import os
import time
import matplotlib
from collections import defaultdict
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from baselines import DDPGAgent, DDQNAgent, DQNAgent, MAPPOAgent, greedy_policy
from env import SecureCovertD2DEnv
from metrics import mean_ci
from proposed import ProposedDDQNAgent
from utils import ensure_dir, set_seed

BASELINES = ["greedy", "dqn", "ddqn", "ddpg", "mappo"]
METHODS = BASELINES + ["proposed"]
NO_FL = "no_fl"
KEY_COLS = ["scheme", "aggregator", "num_d2d", "pmax_dbm", "phi_cov", "seed"]
POLICY_METRICS = ["avg_secrecy_rate_bps", "avg_covert_risk", "covert_outage_prob", "secrecy_outage_prob",
                  "cu_outage_prob", "jain_fairness", "avg_reward"]
RATE_UNITS = {"bps": (1.0, "bits/s"), "kbps": (1e-3, "kbit/s"), "Mbps": (1e-6, "Mbit/s")}

LEGEND = {"greedy": "Greedy-based Resource Allocation", "dqn": "DQN-based Resource Allocation",
          "ddqn": "DDQN-based Resource Allocation", "ddpg": "DDPG-based Resource Allocation",
          "mappo": "MA-PPO-based Resource Allocation", "proposed": "Proposed Resource Allocation Scheme"}
COLOR = {"greedy": "gray", "dqn": "orange", "ddqn": "blue", "ddpg": "purple", "mappo": "red", "proposed": "green"}
MARKER = {"greedy": "v", "dqn": "s", "ddqn": "^", "ddpg": "D", "mappo": "p", "proposed": "o"}
STYLE = dict(figsize=(10, 6), label_size=12.5, tick_size=10.5, legend_size=10.5, lw=2.5, ms=6, dpi=600)
XLABEL_N = "Number of D2D Users"


def make_agent(cfg, env, scheme, aggregator, seed=0):
    if scheme == "greedy":
        return None
    if scheme == "dqn":
        return DQNAgent(env.state_dim, env.action_dim, cfg)
    if scheme == "ddqn":
        return DDQNAgent(env.state_dim, env.action_dim, cfg)
    if scheme == "ddpg":
        return DDPGAgent(env.state_dim, env.num_rbs, env.L, cfg)
    if scheme == "mappo":
        return MAPPOAgent(env.state_dim, env.action_dim, cfg)
    if scheme == "proposed":
        return ProposedDDQNAgent(env.state_dim, env.action_dim, cfg, aggregator=aggregator, seed=seed)
    raise ValueError(f"unknown scheme {scheme}")


def train(cfg, scheme, aggregator, seed):
    set_seed(seed)
    env = SecureCovertD2DEnv(cfg, use_fl_features=scheme == "proposed", collect_fl_data=scheme == "proposed")
    agent = make_agent(cfg, env, scheme, aggregator, seed)
    if agent is None:
        return None, []
    is_proposed = isinstance(agent, ProposedDDQNAgent)
    if is_proposed:
        agent.attach(env)

    curve, step = [], 0
    for _ in range(cfg.episodes):
        states = env.reset()
        ep_reward = 0.0
        for _ in range(cfg.steps_per_episode):
            actions = agent.act(states)
            next_states, rewards, done, info = env.step(actions)
            step += 1
            if is_proposed and step % cfg.fl_round_freq == 0:      
                agent.federated_round(env)
                next_states = env.build_agent_states()            
            agent.observe(states, actions, rewards, next_states, done=done)
            agent.train_step()
            ep_reward += info["avg_reward"]
            states = next_states
            if done:
                break
        curve.append(ep_reward / cfg.steps_per_episode)
    return agent, curve


def evaluate(cfg, scheme, agent, eval_seed, episodes):
    set_seed(eval_seed)
    env = SecureCovertD2DEnv(cfg, use_fl_features=scheme == "proposed", collect_fl_data=False)
    if isinstance(agent, ProposedDDQNAgent):
        agent.attach(env)
    acc, n = defaultdict(float), 0
    for _ in range(episodes):
        states = env.reset()
        done = False
        while not done:
            actions = greedy_policy(env) if scheme == "greedy" else agent.act(states, greedy=True)
            states, _, done, info = env.step(actions)
            for k, v in info.items():
                acc[k] += v
            n += 1
    return {k: v / n for k, v in acc.items()}


def make_key(scheme, aggregator, n, pmax, phi, seed):
    return (scheme, aggregator, int(n), float(pmax), float(phi), int(seed))

def run_one(args):
    base_cfg, key = args
    import torch
    torch.set_num_threads(1)
    scheme, aggregator, n, pmax, phi, seed = key
    cfg = copy.deepcopy(base_cfg)
    cfg.num_d2d, cfg.d2d_max_power_dbm, cfg.phi_cov = n, pmax, phi
    t0 = time.time()
    agent, curve = train(cfg, scheme, aggregator, seed)
    res = evaluate(cfg, scheme, agent, 10_000 + seed, cfg.eval_episodes)
    row = dict(zip(KEY_COLS, key))
    row.update(res)
    row["train_time_s"] = round(time.time() - t0, 1)
    return row

class ResultStore:
    def __init__(self, path):
        self.path = path
        self.df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
        self.keys = {make_key(*[r[c] for c in KEY_COLS]) for _, r in self.df.iterrows()}

    def __contains__(self, key):
        return key in self.keys

    def add(self, row):
        self.df = pd.concat([self.df, pd.DataFrame([row])], ignore_index=True)
        self.keys.add(make_key(*[row[c] for c in KEY_COLS]))
        self.df.to_csv(self.path, index=False)


def _cfg_hash(cfg):
    skip = {"num_d2d", "d2d_max_power_dbm", "phi_cov", "output_dir", "d2d_user_values",
            "pmax_values_dbm", "pmax_num_d2d", "phi_cov_values", "rate_plot_unit"}
    d = {k: v for k, v in cfg.to_dict().items() if k not in skip}
    return hashlib.md5(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]


def collect(base_cfg, keys, store, jobs=1):
    todo = [k for k in dict.fromkeys(keys) if k not in store]
    print(f"[runs] {len(set(keys))} needed, {len(set(keys)) - len(todo)} cached, {len(todo)} to run "
          f"({jobs} process{'es' if jobs > 1 else ''})", flush=True)
    if not todo:
        return
    todo.sort(key=lambda k: (k[2], k[0] == "greedy"))
    args = [(base_cfg, k) for k in todo]

    def _done(i, row):
        store.add(row)
        print(f"[runs] {i}/{len(todo)} {row['scheme']:9s} {row['aggregator']:6s} N={row['num_d2d']:<3d} "
              f"Pmax={row['pmax_dbm']:<5g} phi_cov={row['phi_cov']:<4g} seed={row['seed']} "
              f"({row['train_time_s']:.0f}s)", flush=True)

    if jobs > 1:
        with mp.get_context("spawn").Pool(jobs) as pool:
            for i, row in enumerate(pool.imap_unordered(run_one, args), 1):
                _done(i, row)
    else:
        for i, a in enumerate(args, 1):
            _done(i, run_one(a))

def _series(df, x_col, metric, **filt):
    d = df
    for k, v in filt.items():
        d = d[np.isclose(d[k], v)] if isinstance(v, float) else d[d[k] == v]
    rows = []
    for x, g in d.groupby(x_col):
        m, sd, half = mean_ci(g[metric].values)
        rows.append({x_col: x, "mean": m, "std": sd, "ci95": half, "n_seeds": len(g)})
    return pd.DataFrame(rows, columns=[x_col, "mean", "std", "ci95", "n_seeds"]).sort_values(x_col)


def _new_figure():
    fig, ax = plt.subplots(figsize=STYLE["figsize"])
    ax.grid(alpha=0.3)
    ax.tick_params(labelsize=STYLE["tick_size"])
    return fig, ax


def _save(fig, ax, xlabel, ylabel, path, legend=True, legend_size=None, legend_loc="best"):
    ax.set_xlabel(xlabel, fontsize=STYLE["label_size"])
    ax.set_ylabel(ylabel, fontsize=STYLE["label_size"])
    if legend:
        ax.legend(fontsize=legend_size or STYLE["legend_size"], loc=legend_loc)
    fig.tight_layout()
    fig.savefig(path, dpi=STYLE["dpi"], bbox_inches="tight")
    plt.close(fig)


def _plot(curves, x_col, xlabel, ylabel, path, data_dir, scale=1.0, legend_size=None, legend_loc="best", lw=None):
    fig, ax = _new_figure()
    out = []
    for label, s, color, marker in curves:
        if s.empty:
            continue
        ax.plot(s[x_col], s["mean"] * scale, color=color, marker=marker, lw=lw or STYLE["lw"], ms=STYLE["ms"], label=label)
        out.append(s.assign(curve=label))
    _save(fig, ax, xlabel, ylabel, path, legend_size=legend_size, legend_loc=legend_loc)
    if out:
        name = os.path.splitext(os.path.basename(path))[0] + ".csv"
        pd.concat(out)[["curve", x_col, "mean", "std", "ci95", "n_seeds"]].to_csv(os.path.join(data_dir, name), index=False)

def run_figures(cfg, seeds, out, jobs=1):
    fig_dir, data_dir = (os.path.join(out, d) for d in ("figures", "figure_data"))
    for d in (fig_dir, data_dir):
        ensure_dir(d)
    store = ResultStore(os.path.join(out, f"runs_{_cfg_hash(cfg)}.csv"))

    Ns, P0, phi0 = list(cfg.d2d_user_values), float(cfg.d2d_max_power_dbm), float(cfg.phi_cov)
    Ps, N_p, phis = list(cfg.pmax_values_dbm), cfg.pmax_num_d2d, list(cfg.phi_cov_values)
    agg_of = {s: (NO_FL if s in BASELINES else "trust") for s in METHODS}

    keys = []
    for seed in seeds:
        for n in Ns:                                                   
            keys += [make_key(s, agg_of[s], n, P0, phi0, seed) for s in METHODS]
        for p in Ps:                                                   
            keys += [make_key(s, agg_of[s], N_p, p, phi0, seed) for s in METHODS]
        for n in Ns:
            keys += [make_key("proposed", "trust", n, P0, phi, seed) for phi in phis]   
            keys += [make_key("proposed", "fedavg", n, P0, phi0, seed),                 
                     make_key("proposed", "median", n, P0, phi0, seed)]
    collect(cfg, keys, store, jobs)

    df = store.df[store.df["seed"].isin(seeds)]
    scale, unit = RATE_UNITS[cfg.rate_plot_unit]
    rate_label = f"Average Secrecy Rate ({unit})"
    fig = lambda name: os.path.join(fig_dir, name + ".png")

    for name, metric, ylabel, sc, loc in [
        ("avg_secrecy_rate_vs_d2d_users", "avg_secrecy_rate_bps", rate_label, scale, "upper right"),
        ("avg_covert_risk_vs_d2d_users", "avg_covert_risk", "Average Covert Risk", 1.0, "upper left"),
        ("fairness_index_vs_d2d_users", "jain_fairness", "Jain Fairness Index", 1.0, "lower left"),
        ("secrecy_outage_vs_d2d_users", "secrecy_outage_prob", "Secrecy Outage Probability", 1.0, "upper left"),
        ("covert_outage_vs_d2d_users", "covert_outage_prob", "Covert Outage Probability", 1.0, "upper left"),
    ]:
        curves = [(LEGEND[s], _series(df, "num_d2d", metric, scheme=s, aggregator=agg_of[s], pmax_dbm=P0, phi_cov=phi0),
                   COLOR[s], MARKER[s]) for s in METHODS]
        _plot(curves, "num_d2d", XLABEL_N, ylabel, fig(name), data_dir, sc, legend_loc=loc)

    curves = [(LEGEND[s], _series(df, "pmax_dbm", "avg_secrecy_rate_bps", scheme=s, aggregator=agg_of[s],
                                  num_d2d=N_p, phi_cov=phi0), COLOR[s], MARKER[s]) for s in METHODS]
    _plot(curves, "pmax_dbm", r"Maximum D2D Transmit Power, $P_{\max}$ (dBm)", rate_label,
          fig("avg_secrecy_rate_vs_pmax"), data_dir, scale, legend_loc="upper left")

    curves = [(rf"$\varphi_{{\mathrm{{cov}}}} = {phi:.1f}$",
               _series(df, "num_d2d", "avg_covert_risk", scheme="proposed", aggregator="trust", pmax_dbm=P0,
                       phi_cov=float(phi)), f"C{i}", mk)
              for i, (phi, mk) in enumerate(zip(phis, ["o", "s", "^", "d", "v", "P"]))]
    _plot(curves, "num_d2d", XLABEL_N, "Average Covert Risk", fig("avg_covert_risk_vs_d2d_users_phi_cov"),
          data_dir, legend_size=9.5, legend_loc="upper left", lw=2.0)

    ablation = {
        "Proposed scheme w/o federated learning": (dict(scheme="ddqn", aggregator=NO_FL), "gray"),
        "Proposed scheme with FedAvg": (dict(scheme="proposed", aggregator="fedavg"), "orange"),
        "Proposed scheme with median aggregation": (dict(scheme="proposed", aggregator="median"), "blue"),
        "Proposed resource allocation scheme": (dict(scheme="proposed", aggregator="trust"), "purple"),
    }
    curves = [(lab, _series(df, "num_d2d", "avg_secrecy_rate_bps", pmax_dbm=P0, phi_cov=phi0, **f), c, mk)
              for (lab, (f, c)), mk in zip(ablation.items(), ["v", "s", "^", "D"])]
    _plot(curves, "num_d2d", XLABEL_N, rate_label, fig("ablation_avg_secrecy_rate"), data_dir, scale,
          legend_loc="upper right")
