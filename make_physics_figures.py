"""Regenerate the two physics figures (examples + ergodicity breaking).

These depend only on the simulators, not on any trained model, so they can be rebuilt in seconds
without repeating the full experiment.
"""
import numpy as np

from run_experiments import fig_ergodicity, fig_examples
from spt.simulate import generate

if __name__ == "__main__":
    rng = np.random.default_rng(7)
    fig_examples({200: generate(50, 200, rng)})
    fig_ergodicity(rng)
    print("wrote outputs/figures/fig1_example_trajectories.png and fig2_ergodicity_breaking.png")
