import argparse
import json
import os
from config import Config
from runner import run_figures
from utils import ensure_dir

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5, help="number of independent random seeds")
    ap.add_argument("--jobs", type=int, default=1, help="parallel training processes")
    ap.add_argument("--out", default=None, help="output folder")
    ap.add_argument("--quick", action="store_true", help="tiny run to check the pipeline")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)      
    cfg = Config()
    seeds = list(range(args.seeds))
    if args.quick:
        cfg.episodes, cfg.eval_episodes, cfg.epsilon_decay_env_steps = 15, 2, 300
        cfg.ppo_rollout_steps = 50
        cfg.d2d_user_values, cfg.pmax_values_dbm, cfg.pmax_num_d2d = (10, 20), (15.0, 23.0), 10
        cfg.phi_cov_values = (0.0, 5.0)
        seeds = seeds[:1]
    out = args.out or (cfg.output_dir + ("_quick" if args.quick else ""))
    cfg.output_dir = out
    ensure_dir(out)
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**cfg.to_dict(), "power_levels_dbm": cfg.power_levels_dbm(), "seeds": seeds}, f, indent=2)

    run_figures(cfg, seeds, out, jobs=args.jobs)
    print(f"\nDone. Results in: {out}")

if __name__ == "__main__":
    main()
