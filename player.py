import pygame
from settings import *

print(GRAVITY)
print(MOVE_SPEED)

class Player:

    def __init__(self):
        self.reset()

    def reset(self):
        self.x = 50.0
        self.y = float(GROUND_Y-PLAYER_HEIGHT)

        self.vx = 0.0
        self.vy = 0.0

        self.grounded = True

        self.rect = pygame.Rect(
            int(self.x),
            int(self.y),
            PLAYER_WIDTH,
            PLAYER_HEIGHT
        )

    def update(self, left, right, jump):
        self.vx = 0

        if left:
            self.vx -= MOVE_SPEED
        if right:
            self.vx += MOVE_SPEED

        if jump and self.grounded:
            self.vy += -JUMP_STRENGTH
            self.grounded = False

        self.vy += GRAVITY

        self.x += self.vx
        self.y += self.vy

        self.x = max(0,min(self.x, WIDTH-PLAYER_WIDTH))

        if self.y + PLAYER_HEIGHT >= GROUND_Y:
            self.y = GROUND_Y-PLAYER_HEIGHT
            self.vy = 0
            self.grounded = True

        self.rect.topleft = (
            int(self.x),
            int(self.y)
        )

    def draw(self, screen):
        pygame.draw.rect(
            screen,
            PLAYER_COLOR,
            self.rect
        )