
import pygame

from environment import NeuroPlayEnv


env = NeuroPlayEnv(render_mode="human")

env.action_space.seed(42)

episodes = 5
running = True

for episode in range(episodes):

    observation, info = env.reset()

    done = False

    while not done and running:

        for event in pygame.event.get():

            if event.type == pygame.QUIT:
                running = False

            if event.type == pygame.KEYDOWN:

                if event.key == pygame.K_ESCAPE:
                    running = False

        if not running:
            break

        action = env.action_space.sample()

        observation, reward, terminated, truncated, info = (
            env.step(action)
        )

        done = terminated or truncated

    if not running:
        break

    print(f"Episode: {episode + 1}")
    print(f"Steps: {info['steps']}")
    print(f"Reward: {info['total_reward']:.2f}")
    print(f"Best distance: {info['best_distance']:.0f}")
    print(f"Won: {info['won']}")
    print("-" * 30)


env.close()
