import gymnasium as gym
import torch
from PIL import Image

from lunar_lander_dqn import QNetwork, ENV_ID, DEVICE

MODEL = "models/lunar_lander_final.pt"

env = gym.make(ENV_ID, render_mode="rgb_array")
q = QNetwork(env.observation_space.shape[0], env.action_space.n).to(DEVICE)
q.load_state_dict(torch.load(MODEL, map_location=DEVICE))
q.eval()

# Spela in episoder tills en får minst 250 poäng (max 50 försök)
for ep in range(50):
    s, _ = env.reset(seed=50_000 + ep)
    frames, total, done = [], 0.0, False
    while not done:
        frames.append(env.render())
        with torch.no_grad():
            a = int(q(torch.as_tensor(s, device=DEVICE).unsqueeze(0)).argmax())
        s, r, term, trunc, _ = env.step(a)
        total += r
        done = term or trunc
    print(f"Episod {ep}: belöning {total:.1f}")
    if total >= 250:
        break
env.close()

# Spara som GIF (var 2:a bildruta, mindre storlek)
imgs = [Image.fromarray(f).resize((300, 200)) for f in frames[::2]]
imgs[0].save("landing.gif", save_all=True, append_images=imgs[1:],
             duration=40, loop=0, optimize=True)
print(f"Sparade landing.gif ({len(imgs)} bildrutor, belöning {total:.1f})")