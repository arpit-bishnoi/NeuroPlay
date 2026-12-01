
import pygame
import numpy as np

from environment import NeuroPlayEnv
from neural_net import NeuralNetwork


env = NeuroPlayEnv(
    render_mode="human"
)

network = NeuralNetwork(seed=42)

observation, info = env.reset()

running = True
done = False
episode = 1

actions = [
    "Idle",
    "Move left",
    "Move right",
    "Jump",
    "Jump left",
    "Jump right"
]


while running:

    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False

        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            if event.key == pygame.K_r:

                observation, info = env.reset()

                done = False
                episode += 1

            if event.key == pygame.K_n:

                network = NeuralNetwork()

                observation, info = env.reset()

                done = False
                episode += 1

                print("\nNew random network")

            if event.key == pygame.K_s:

                network.save("saved_network.npz")

                print("Network saved")

    if not running:
        break

    if done:

        env.render()

        continue

    # Neural network selects an action

    action = network.predict(observation)

    # Environment executes the action

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    done = terminated or truncated

    # Display network information in terminal

    if info["steps"] % 60 == 0:

        print(
            f"Step: {info['steps']} | "
            f"Action: {actions[action]} | "
            f"Scores: "
            f"{np.round(network.output, 2)}"
        )

    if done:

        print("\nEPISODE COMPLETE")

        print(f"Episode: {episode}")
        print(f"Reward: {info['total_reward']:.2f}")
        print(f"Distance: {info['best_distance']}")
        print(f"Won: {info['won']}")

        print("\nR: Retry same network")
        print("N: Create new random network")
        print("S: Save network")


env.close()
