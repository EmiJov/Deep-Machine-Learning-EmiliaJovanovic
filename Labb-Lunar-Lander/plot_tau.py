import os
import numpy as np
import matplotlib.pyplot as plt

RUNS = [
    ("models",           0.001, 0),
    ("models_tau001_s1", 0.001, 1),
    ("models_tau001_s2", 0.001, 2),
    ("models_tau016_s0", 0.016, 0),
    ("models_tau016",    0.016, 1),
    ("models_tau016_s2", 0.016, 2),
]
COLORS = {0.001: "tab:blue", 0.016: "tab:orange"}

plt.figure(figsize=(9, 5))
for folder, tau, seed in RUNS:
    path = f"{folder}/train_rewards.npy"
    if not os.path.exists(path):
        print("Saknas:", path)
        continue
    r = np.load(path)
    ma = np.convolve(r, np.ones(100) / 100, mode="valid")
    plt.plot(range(99, len(r)), ma, color=COLORS[tau], alpha=0.8,
             label=f"τ = {tau}" if seed == 0 else None)

plt.axhline(250, color="green", linestyle="--", label="Mål (250)")
plt.xlabel("Episod")
plt.ylabel("Glidande medel (100 episoder)")
plt.title("Målnätverkets uppdateringstakt: τ = 0.001 mot 0.016")
plt.legend()
plt.tight_layout()
plt.savefig("tau_comparison.png", dpi=150)
plt.show()