import gymnasium as gym

env = gym.make("LunarLander-v3")
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

s, _ = env.reset(seed=0)
total = 0
done = False
while not done:
    s, r, term, trunc, _ = env.step(env.action_space.sample())
    total += r
    done = term or trunc
print("Slumpmässig agent, total belöning:", total)