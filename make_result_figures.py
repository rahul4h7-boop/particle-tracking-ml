"""Rebuild the figures that depend only on outputs/results.json (no retraining)."""
import json

from run_experiments import fig_alpha_by_length, fig_importance, fig_noise

if __name__ == "__main__":
    res = json.load(open("outputs/results.json"))
    fig_alpha_by_length(res)
    fig_noise(res)
    fig_importance(res)
    print("rebuilt fig3, fig5, fig7")
