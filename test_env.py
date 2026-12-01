
from gymnasium.utils.env_checker import check_env

from environment import NeuroPlayEnv


env = NeuroPlayEnv()

# Test 1: Gymnasium compatibility

check_env(env, skip_render_check=True)

print("PASS: Gymnasium compatibility")


# Test 2: Observation format

obs, info = env.reset()

assert obs.shape == (12,)
assert env.observation_space.contains(obs)

print("PASS: Observation format")


# Test 3: Movement

env.reset()

initial_x = env.player.x

env.step(2)

assert env.player.x == initial_x + 5

print("PASS: Right movement")


# Test 4: Jumping

env.reset()

initial_y = env.player.y

env.step(3)

assert env.player.y < initial_y

print("PASS: Jumping")


# Test 5: Obstacle collision

env.reset()

done = False

while not done:

    obs, reward, terminated, truncated, info = (
        env.step(2)
    )

    done = terminated or truncated

assert terminated
assert info["dead"]
assert not info["won"]

print("PASS: Obstacle collision")


# Test 6: Time limit

env.reset()

for i in range(600):

    obs, reward, terminated, truncated, info = (
        env.step(0)
    )

assert truncated
assert not terminated

print("PASS: Time limit")


# Test 7: Reset

env.reset()

assert env.player.x == 50
assert env.steps == 0
assert env.total_reward == 0
assert not env.episode_done

print("PASS: Reset")


env.close()

print("\nALL TESTS PASSED")
