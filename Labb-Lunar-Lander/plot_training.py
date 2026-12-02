import numpy as np
import matplotlib.pyplot as plt

r = np.load("models/train_rewards.npy")
ma = np.convolve(r, np.ones(100) / 100, mode="valid")

plt.figure(figsize=(9, 5))
plt.plot(r, alpha=0.3, label="Belöning per episod")
plt.plot(range(99, len(r)), ma, label="Glidande medel (100 episoder)")
plt.axhline(200, color="gray", linestyle="--", label="Löst (200)")
plt.axhline(250, color="green", linestyle="--", label="Mål (250)")
plt.xlabel("Episod")
plt.ylabel("Belöning")
plt.title("Double DQN på LunarLander")
plt.legend()
plt.tight_layout()
plt.savefig("training_curve.png", dpi=150)
plt.show()