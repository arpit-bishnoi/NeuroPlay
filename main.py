'''
import pygame
from settings import *
from player import Player

pygame.init()

screen = pygame.display.set_mode((WIDTH,HEIGHT))
pygame.display.set_caption("NeuroPlay = Milestone 1")

clock = pygame.time.Clock()
font = pygame.font.SysFont(None, 28)

player = Player()

obstacles = [
    pygame.Rect(250, GROUND_Y-50, 40, 50),
    pygame.Rect(450, GROUND_Y-80, 45, 80),
    pygame.Rect(680, GROUND_Y-60, 50, 60),
    pygame.Rect(940, GROUND_Y-70, 20, 70),
]

goal = pygame.Rect(
    1230,
    GROUND_Y - 100,
    20,
    100
)

running = True
won = False

attempts = 1
best_dist = player.x

while running:
    for event in pygame.event.get():

        if event.type == pygame.QUIT:
            running = False
        
        if event.type == pygame.KEYDOWN:

            if event.key == pygame.K_ESCAPE:
                running = False

            if event.key == pygame.K_r:
                player.reset()
                won = False
                attempts += 1

    keys = pygame.key.get_pressed()

    left = keys[pygame.K_LEFT]
    right = keys[pygame.K_RIGHT]
    jump = keys[pygame.K_SPACE]

    if not won:

        player.update(left, right, jump)

        best_dist = max(best_dist, player.x)

        for obstacle in obstacles:
            
            if player.rect.colliderect(obstacle):
                player.reset()
                attempts += 1

            if player.rect.colliderect(goal):
                won = True

    screen.fill(SKY)

    pygame.draw.rect(screen, GROUND_COLOR, (0, GROUND_Y, WIDTH, HEIGHT-GROUND_Y))

    for obstacle in obstacles:
        pygame.draw.rect(screen, OBSTACLE_COLOR, obstacle)

    pygame.draw.rect(screen, GOAL_COLOR, goal)

    player.draw(screen)

    stats = font.render(
        f"Attempts: {attempts} | "
        f"Best Distance: {int(best_dist-50)}",
        True,
        BLACK
    )

    screen.blit(stats, (20, 20))

    controls = font.render(
        "Arrow keys: Move | Space: jump | R: Reset",
        True,
        BLACK
    )

    screen.blit(controls, (20, 55))

    if won:

        message = font.render(
            "LEVEL COMPLETE! Press R to restart.",
            True,
            BLACK
        )

        screen.blit(
            message,
            (WIDTH // 2 - message.get_width() // 2, 150)
        )

    pygame.display.flip()

    clock.tick(FPS)

pygame.quit()


'''
'''
new main is below
'''



import pygame

from environment import NeuroPlayEnv


env = NeuroPlayEnv(render_mode="human")

observation, info = env.reset()

running = True
done = False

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

    if not running:
        break

    if done:
        env.render()
        continue

    keys = pygame.key.get_pressed()

    left = keys[pygame.K_LEFT]
    right = keys[pygame.K_RIGHT]
    jump = keys[pygame.K_SPACE]

    direction = int(right) - int(left)

    if direction == -1:

        action = 4 if jump else 1

    elif direction == 1:

        action = 5 if jump else 2

    else:

        action = 3 if jump else 0

    observation, reward, terminated, truncated, info = (
        env.step(action)
    )

    done = terminated or truncated

    if done:

        print("Episode finished")
        print(info)
        print("Press R to restart")


env.close()