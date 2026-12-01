
import time
import numpy as np

from environment import NeuroPlayEnv
from neural_net import NeuralNetwork


env = NeuroPlayEnv()

population_size = 100

rewards = []
distances = []

wins = 0
total_steps = 0

best_reward = -float("inf")
best_network = None

start_time = time.perf_counter()


for i in range(population_size):

    network = NeuralNetwork(seed=i)

    observation, info = env.reset()

    done = False

    while not done:

        action = network.predict(observation)

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

        total_steps += 1

    fitness = info["total_reward"]

    rewards.append(fitness)

    distances.append(
        info["best_distance"]
    )

    if info["won"]:
        wins += 1

    if fitness > best_reward:

        best_reward = fitness

        best_network = network

    print(
        f"Network {i + 1:3d} | "
        f"Fitness: {fitness:7.2f} | "
        f"Distance: "
        f"{info['best_distance']:6.0f}"
    )


elapsed = time.perf_counter() - start_time

assert best_network is not None
best_network.save(
    "best_random_network.npz"
)

print("\nBENCHMARK RESULTS")
print("-" * 40)

print(f"Networks: {population_size}")
print(f"Total steps: {total_steps}")
print(f"Time: {elapsed:.2f} seconds")

print(
    f"Steps per second: "
    f"{total_steps / elapsed:.0f}"
)

print(
    f"Average fitness: "
    f"{np.mean(rewards):.2f}"
)

print(
    f"Best fitness: "
    f"{np.max(rewards):.2f}"
)

print(
    f"Average distance: "
    f"{np.mean(distances):.2f}"
)

print(
    f"Maximum distance: "
    f"{np.max(distances):.2f}"
)

print(
    f"Win rate: "
    f"{wins / population_size * 100:.2f}%"
)

env.close()
