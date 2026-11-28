"""Count Honey-Jar episodes with no arrival in the DAC lesion runs, with the same rows and seeds as
experiments/run_dac_lesion.py, and report CALT and AALT beside the counts.

CALT can exceed 1 in a window that contains episodes nobody finished, so the reactive-only CALT has
to be read with the number of such episodes. It produces the episode counts of Supplementary
Section S11. Run from the project root:

    python -m gamebrains.experiments.count_empty_episodes experiments/results/dac_empty_episodes_<host>.json
"""

import json
import platform
import subprocess
import sys
from pathlib import Path

import gamebrains
from . import run_dac_lesion as d

SEEDS = range(1, 11)


def top_vector(episode):
    return episode.get("top_agents") or episode.get("reached") or []


def main(out_path):
    pkg = Path(gamebrains.__file__).resolve().parent
    commit = subprocess.run(["git", "-C", str(pkg), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    rows = {}
    for row, kwargs in d.HJG_ROWS.items():
        runs = []
        for seed in SEEDS:
            game = d.from_preset("hjg", d.HJG_AGENTS)
            if kwargs is None:
                roster = [d.QLearningAgent(f"Q{i}", game.n_states, game.n_actions, seed=seed * 10 + i)
                          for i in range(d.HJG_AGENTS)]
            else:
                roster = [d.DACAgent(f"D{i}", seed=seed * 10 + i, **kwargs)
                          for i in range(d.HJG_AGENTS)]
            records = d.run_match(game, roster, rounds=d.HJG_ROUNDS, seed=seed)
            episodes = records["episodes"]
            arrivals = [sum(top_vector(e)) for e in episodes]
            alt = d.social_alt.compute_all(episodes, n_agents=d.HJG_AGENTS,
                                           full_reward=game.full_reward)
            runs.append({"seed": seed, "episodes": len(episodes),
                         "empty": sum(1 for a in arrivals if a == 0),
                         "solo": sum(1 for a in arrivals if a == 1),
                         "collision": sum(1 for a in arrivals if a >= 2),
                         "CALT": alt["CALT"], "AALT": alt["AALT"]})
        rows[row] = runs
        empty = sum(r["empty"] for r in runs)
        total = sum(r["episodes"] for r in runs)
        calt = sum(r["CALT"] for r in runs) / len(runs)
        print(f"{row:24s} episodes {total:6d}  empty {empty:6d} ({empty / total:.3f})  "
              f"mean CALT {calt:.3f}", flush=True)
    result = {"what": "empty episodes in the DAC lesion runs (Honey-Jar, hjg preset)",
              "code_version": f"git:{commit[:7]}", "package": str(pkg),
              "python": platform.python_version(), "seeds": list(SEEDS),
              "rounds": d.HJG_ROUNDS, "agents": d.HJG_AGENTS, "rows": rows}
    Path(out_path).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1])
