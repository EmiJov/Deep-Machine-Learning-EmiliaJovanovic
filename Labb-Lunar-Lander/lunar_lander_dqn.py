"""
Double DQN för LunarLander (Gymnasium).

Skriptet tränar en agent (`train`) och utvärderar en sparad modell (`eval`).

Framgångskriterium: snittet över de senaste 100 träningsepisoderna >= 250
(miljön räknas som löst vid 200).

Användning av AI: skriptet har delvis tagits fram med hjälp av Claude (Anthropic).
"""
import argparse
import os
import random
from collections import deque

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ENV_ID = "LunarLander-v3"  # använd "LunarLander-v2" om gymnasium är en äldre version
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class QNetwork(nn.Module):
    # Tillstånd (8 tal) in, ett Q-värde per handling (4 tal) ut
    def __init__(self, state_dim, n_actions, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    # Minne av gamla erfarenheter; träningen sker på slumpade omgångar därifrån
    def __init__(self, capacity, state_dim):
        self.cap, self.idx, self.size = capacity, 0, 0
        self.s = np.zeros((capacity, state_dim), np.float32)
        self.a = np.zeros(capacity, np.int64)
        self.r = np.zeros(capacity, np.float32)
        self.s2 = np.zeros((capacity, state_dim), np.float32)
        self.d = np.zeros(capacity, np.float32)

    def add(self, s, a, r, s2, done):
        i = self.idx
        self.s[i], self.a[i], self.r[i], self.s2[i], self.d[i] = s, a, r, s2, done
        self.idx = (i + 1) % self.cap   # full buffert: skriv över de äldsta
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch):
        ix = np.random.randint(0, self.size, size=batch)
        t = lambda x: torch.as_tensor(x[ix], device=DEVICE)
        return t(self.s), t(self.a), t(self.r), t(self.s2), t(self.d)


def train(args):
    os.makedirs(args.out, exist_ok=True)
    env = gym.make(ENV_ID)
    state_dim = env.observation_space.shape[0]
    n_actions = env.action_space.n

    q = QNetwork(state_dim, n_actions).to(DEVICE)       # nätverket som tränas
    q_target = QNetwork(state_dim, n_actions).to(DEVICE)        # långsamt följande kopia för målet
    q_target.load_state_dict(q.state_dict())
    opt = optim.Adam(q.parameters(), lr=args.lr)
    buf = ReplayBuffer(args.buffer, state_dim)

    eps, step = args.eps_start, 0
    recent = deque(maxlen=100)      # de senaste 100 episodernas belöning
    best_avg = -np.inf
    all_rewards = []

    for ep in range(1, args.episodes + 1):
        s, _ = env.reset(seed=args.seed + ep)
        total, done = 0.0, False
        while not done:
            # Epsilon-greedy: slump (utforska) eller bästa Q-värde (utnyttja)
            if random.random() < eps:
                a = env.action_space.sample()
            else:
                with torch.no_grad():
                    a = int(q(torch.as_tensor(s, device=DEVICE).unsqueeze(0)).argmax())
            s2, r, terminated, truncated, _ = env.step(a)
            done = terminated or truncated
            # bara 'terminated' är ett riktigt sluttillstånd; vid tidsgräns (truncated) räknas framtida värde ändå med
            buf.add(s, a, r, s2, float(terminated))
            s, total, step = s2, total + r, step + 1

            if buf.size >= args.batch and step % args.train_every == 0:
                bs, ba, br, bs2, bd = buf.sample(args.batch)
                with torch.no_grad():
                    # Double DQN: q väljer handling, q_target värderar den
                    next_a = q(bs2).argmax(1, keepdim=True)
                    next_q = q_target(bs2).gather(1, next_a).squeeze(1)
                    # Bellman-mål: belöning + diskonterat värde av nästa läge
                    target = br + args.gamma * next_q * (1 - bd)
                pred = q(bs).gather(1, ba.unsqueeze(1)).squeeze(1)
                loss = nn.functional.smooth_l1_loss(pred, target)
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(q.parameters(), 10.0)
                opt.step()
                # Mjuk uppdatering: flytta q_target en liten bit (tau) mot q
                for p, pt in zip(q.parameters(), q_target.parameters()):
                    pt.data.mul_(1 - args.tau).add_(args.tau * p.data)

        eps = max(args.eps_end, eps * args.eps_decay)       # utforska allt mindre
        recent.append(total)
        all_rewards.append(total)
        avg = float(np.mean(recent))

        if len(recent) == 100 and avg > best_avg:
            best_avg = avg
            torch.save(q.state_dict(), f"{args.out}/best.pt")
        if ep % 100 == 0:
            torch.save(q.state_dict(), f"{args.out}/checkpoint_ep{ep}.pt")
            print(f"ep {ep:5d} | avg100 {avg:7.1f} | best {best_avg:7.1f} | eps {eps:.3f}")
        if len(recent) == 100 and avg >= args.target:
            print(f"SUCCESS at episode {ep}: avg100 = {avg:.1f} >= {args.target}")
            torch.save(q.state_dict(), f"{args.out}/solved.pt")
            break

    torch.save(q.state_dict(), f"{args.out}/final.pt")
    np.save(f"{args.out}/train_rewards.npy", np.array(all_rewards))
    env.close()


def evaluate(args):
    env = gym.make(ENV_ID, render_mode="human" if args.render else None)
    q = QNetwork(env.observation_space.shape[0], env.action_space.n).to(DEVICE)
    q.load_state_dict(torch.load(args.model, map_location=DEVICE))
    q.eval()
    rewards = []
    for ep in range(args.episodes):
        s, _ = env.reset(seed=args.seed + ep)       # egna seeds, annat än träningen
        done, total = False, 0.0
        while not done:
            with torch.no_grad():
                a = int(q(torch.as_tensor(s, device=DEVICE).unsqueeze(0)).argmax())     # helt girig
            s, r, term, trunc, _ = env.step(a)
            done, total = term or trunc, total + r
        rewards.append(total)
    print(f"{args.episodes} episodes: mean {np.mean(rewards):.1f} "
          f"± {np.std(rewards):.1f} | min {np.min(rewards):.1f} | "
          f"max {np.max(rewards):.1f} | >=200: {np.mean(np.array(rewards) >= 200):.0%}")
    env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--episodes", type=int, default=1500)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--gamma", type=float, default=0.99)     # hur mycket framtida belöning väger
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--buffer", type=int, default=100_000)
    t.add_argument("--tau", type=float, default=1e-3)       # hur snabbt q_target följer med
    t.add_argument("--train_every", type=int, default=4)
    t.add_argument("--eps_start", type=float, default=1.0)
    t.add_argument("--eps_end", type=float, default=0.01)
    t.add_argument("--eps_decay", type=float, default=0.995)
    t.add_argument("--target", type=float, default=250.0)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--out", type=str, default="models")
    t.set_defaults(fn=train)

    e = sub.add_parser("eval")
    e.add_argument("--model", type=str, required=True)
    e.add_argument("--episodes", type=int, default=100)
    e.add_argument("--render", action="store_true")
    e.add_argument("--seed", type=int, default=10_000)
    e.set_defaults(fn=evaluate)

    args = p.parse_args()
    args.fn(args)