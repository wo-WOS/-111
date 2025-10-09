import pygame
import numpy as np
import random

pygame.init()
WINDOW_SIZE = 400
GRID_SIZE = WINDOW_SIZE // 4
screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
pygame.display.set_caption("Q-Learning小游戏")

WHITE = (255, 255, 255)
GREEN = (0, 255, 0)
RED = (255, 0, 0)
BLACK = (0, 0, 0)
BLUE = (0, 0, 255)

Q = np.zeros((4, 4, 4))
alpha = 0.1
gamma = 0.9
epsilon = 0.1
obstacles = [(1, 1), (2, 2)]

def get_next_state(state, action):
    x, y = state
    if action == 0:  # Up
        x -= 1
    elif action == 1:  # Right
        y += 1
    elif action == 2:  # Down
        x += 1
    elif action == 3:  # Left
        y -= 1

    if x < 0 or x >= 4 or y < 0 or y >= 4 or (x, y) in obstacles:
        return state
    return (x, y)

running = True
clock = pygame.time.Clock()

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    for episode in range(100):
        state = (0, 0)
        total_reward = 0
        while state != (3, 3):
            if random.random() < epsilon:
                action = random.randint(0, 3)
            else:
                action = np.argmax(Q[state[0], state[1]])
            next_state = get_next_state(state, action)
            reward = 10 if next_state == (3, 3) else -1 if state == next_state else -5
            total_reward += reward
            Q[state[0], state[1], action] += alpha * (
                reward + gamma * np.max(Q[next_state[0], next_state[1]]) - Q[state[0], state[1], action]
            )
            state = next_state

            # 绘制屏幕
            screen.fill(WHITE)
            for x in range(4):
                for y in range(4):
                    pygame.draw.rect(screen, BLACK, (y * GRID_SIZE, x * GRID_SIZE, GRID_SIZE, GRID_SIZE), 1)
                    if (x, y) == (0, 0):
                        pygame.draw.rect(screen, GREEN, (y * GRID_SIZE, x * GRID_SIZE, GRID_SIZE, GRID_SIZE))
                    elif (x, y) == (3, 3):
                        pygame.draw.rect(screen, RED, (y * GRID_SIZE, x * GRID_SIZE, GRID_SIZE, GRID_SIZE))
                    elif (x, y) in obstacles:
                        pygame.draw.rect(screen, BLACK, (y * GRID_SIZE, x * GRID_SIZE, GRID_SIZE, GRID_SIZE))
            x, y = state
            pygame.draw.rect(screen, BLUE, (y * GRID_SIZE, x * GRID_SIZE, GRID_SIZE, GRID_SIZE))

            font = pygame.font.Font(None, 20)
            q_text = font.render(f"Q({state[0]},{state[1]}):{Q[state[0], state[1]]}", True, BLACK)
            reward_text = font.render(f"Reward:{total_reward}", True, BLACK)
            screen.blit(q_text, (10, 10))
            screen.blit(reward_text, (10, 30))

            pygame.display.flip()
            clock.tick(10)  # 控制更新速度
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

    np.save("q_table.npy", Q)
    print("Q表已保存到q_table.npy")

pygame.quit()