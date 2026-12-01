import pygame
import numpy as np
import gymnasium as gym

from gymnasium import spaces
from settings import *
from player import Player


class NeuroPlayEnv(gym.Env):

    metadata = {
        "render_modes": ["human"],
        "render_fps": FPS
    }

    ACTIONS = [
        (False, False, False),
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, False, True),
        (False, True, True)
    ]

    def __init__(self, render_mode=None):

        super().__init__()

        if render_mode not in (None, "human"):
            raise ValueError("Invalid render mode")

        self.render_mode = render_mode

        self.action_space = spaces.Discrete(6)

        self.observation_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(12,),
            dtype=np.float32
        )

        self.player = Player()

        self.obstacles = [
            pygame.Rect(250, GROUND_Y - 50, 40, 50),
            pygame.Rect(450, GROUND_Y - 80, 45, 80),
            pygame.Rect(680, GROUND_Y - 60, 50, 60)
        ]

        self.goal = pygame.Rect(
            930, GROUND_Y - 100, 20, 100
        )

        self.max_steps = 600
        self.steps = 0
        self.total_reward = 0.0
        self.best_x = self.player.x
        self.dead = False
        self.won = False
        self.episode_done = False

        self.screen = None
        self.clock = None
        self.font = None
        self.window_closed = False

    def get_observation(self):

        p = self.player

        observation = [
            p.x / WIDTH,
            p.y / HEIGHT,
            p.vx / MOVE_SPEED,
            p.vy / JUMP_STRENGTH,
            float(p.grounded),
            (self.goal.left - p.rect.right) / WIDTH
        ]

        upcoming = [
            obstacle
            for obstacle in self.obstacles
            if obstacle.right > p.rect.left
        ]

        upcoming.sort(key=lambda obstacle: obstacle.left)

        for i in range(2):

            if i < len(upcoming):

                obstacle = upcoming[i]

                distance = obstacle.left - p.rect.right

                observation.extend([
                    distance / WIDTH,
                    obstacle.height / HEIGHT,
                    obstacle.width / WIDTH
                ])

            else:

                observation.extend([
                    1.0, 0.0, 0.0
                ])

        return np.clip(
            np.array(observation, dtype=np.float32),
            -1.0,
            1.0
        )

    def get_info(self):

        return {
            "steps": self.steps,
            "distance": self.player.x - 50,
            "best_distance": self.best_x - 50,
            "total_reward": self.total_reward,
            "won": self.won,
            "dead": self.dead
        }

    def reset(self, seed=None, options=None):

        super().reset(seed=seed)

        self.player.reset()

        self.steps = 0
        self.total_reward = 0.0
        self.best_x = self.player.x

        self.dead = False
        self.won = False
        self.episode_done = False

        if self.render_mode == "human":
            self.render()

        return self.get_observation(), self.get_info()

    def step(self, action):

        if self.episode_done:
            raise RuntimeError(
                "Episode ended. Call reset() first."
            )

        if not self.action_space.contains(action):
            raise ValueError("Invalid action")

        previous_x = self.player.x

        left, right, jump = self.ACTIONS[action]

        self.player.update(left, right, jump)

        self.steps += 1

        self.best_x = max(
            self.best_x,
            self.player.x
        )

        self.dead = any(
            self.player.rect.colliderect(obstacle)
            for obstacle in self.obstacles
        )

        self.won = (
            not self.dead
            and self.player.rect.colliderect(self.goal)
        )

        reward = (
            0.01 * (self.player.x - previous_x)
            - 0.001
        )

        if self.dead:
            reward -= 5

        if self.won:
            reward += 20

        self.total_reward += reward

        terminated = self.dead or self.won

        truncated = (
            self.steps >= self.max_steps
            and not terminated
        )

        self.episode_done = terminated or truncated

        if self.render_mode == "human":
            self.render()

        return (
            self.get_observation(),
            reward,
            terminated,
            truncated,
            self.get_info()
        )

    def render(self):

        if self.render_mode != "human":
            return

        if self.window_closed:
            return

        if self.screen is None:

            pygame.init()

            self.screen = pygame.display.set_mode(
                (WIDTH, HEIGHT)
            )

            pygame.display.set_caption("NeuroPlay")

            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont(None, 28)

        pygame.event.pump()

        self.screen.fill(SKY)

        pygame.draw.rect(
            self.screen,
            GROUND_COLOR,
            (0, GROUND_Y, WIDTH, HEIGHT - GROUND_Y)
        )

        for obstacle in self.obstacles:

            pygame.draw.rect(
                self.screen,
                OBSTACLE_COLOR,
                obstacle
            )

        pygame.draw.rect(
            self.screen,
            GOAL_COLOR,
            self.goal
        )

        self.player.draw(self.screen)

        assert self.font is not None
        stats = self.font.render(
            f"Steps: {self.steps} | "
            f"Reward: {self.total_reward:.2f} | "
            f"Distance: {self.best_x - 50:.0f}",
            True,
            BLACK
        )

        self.screen.blit(stats, (20, 20))

        if self.won:
            message = "LEVEL COMPLETE!"

        elif self.dead:
            message = "COLLISION!"

        elif self.episode_done:
            message = "TIME LIMIT!"

        else:
            message = ""

        if message:

            text = self.font.render(
                message, True, BLACK
            )

            self.screen.blit(text, (20, 60))

        pygame.display.flip()

        assert self.clock is not None
        self.clock.tick(FPS)

    def close(self):

        if self.screen is not None:

            pygame.display.quit()
            pygame.quit()

            self.screen = None

        self.window_closed = True
