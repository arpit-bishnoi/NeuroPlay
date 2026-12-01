
import time
import numpy as np

from environment import NeuroPlayEnv


env = NeuroPlayEnv()

env.action_space.seed(42)

episodes = 1000

rewards = []
distances = []

total_steps = 0
wins = 0

start_time = time.perf_counter()

for episode in range(episodes):

    observation, info = env.reset()

    done = False

    while not done:

        action = env.action_space.sample()


        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        total_steps += 1

    rewards.append(info["total_reward"])
    distances.append(info["best_distance"])

    if info["won"]:
        wins += 1

end_time = time.perf_counter()

elapsed = end_time - start_time

print("\nBENCHMARK RESULTS")
print("-" * 35)

print(f"Episodes: {episodes}")
print(f"Total steps: {total_steps}")
print(f"Elapsed time: {elapsed:.2f} seconds")
print(f"Steps per second: {total_steps / elapsed:.0f}")

print(f"Average reward: {np.mean(rewards):.2f}")
print(f"Best reward: {np.max(rewards):.2f}")

print(f"Average distance: {np.mean(distances):.2f}")
print(f"Maximum distance: {np.max(distances):.2f}")

print(f"Win rate: {wins / episodes * 100:.2f}%")

env.close()
