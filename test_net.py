
import numpy as np

from neural_net import NeuralNetwork


network = NeuralNetwork(seed=42)


# Test 1: Weight dimensions

assert network.W1.shape == (12, 8)
assert network.b1.shape == (8,)
assert network.W2.shape == (8, 6)
assert network.b2.shape == (6,)

print("PASS: Parameter dimensions")


# Test 2: Forward propagation

inputs = np.ones(
    12,
    dtype=np.float32
)

outputs = network.forward(inputs)

assert outputs.shape == (6,)
assert np.all(np.isfinite(outputs))

print("PASS: Forward propagation")


# Test 3: Action selection

action = network.predict(inputs)

assert 0 <= action < 6

print("PASS: Action selection")


# Test 4: Parameter count

parameters = network.get_parameters()

assert parameters.shape == (158,)

print("PASS: Parameter count")


# Test 5: Parameter reconstruction

original_output = network.forward(
    inputs
).copy()

new_network = NeuralNetwork(seed=100)

new_network.set_parameters(parameters)

new_output = new_network.forward(inputs)

assert np.allclose(
    original_output,
    new_output
)

print("PASS: Parameter reconstruction")


# Test 6: Reproducibility

same_network = NeuralNetwork(seed=42)

assert np.array_equal(
    network.get_parameters(),
    same_network.get_parameters()
)

print("PASS: Random seed reproducibility")


# Test 7: Save and load

network.save("test_network.npz")

loaded = NeuralNetwork.load(
    "test_network.npz"
)

assert np.array_equal(
    network.get_parameters(),
    loaded.get_parameters()
)

print("PASS: Save and load")


# Test 8: Verify manual calculation

small = NeuralNetwork(
    input_size=2,
    hidden_size=2,
    output_size=2
)

small.W1 = np.array([
    [0.5, -0.4],
    [0.8, 0.3]
], dtype=np.float32)

small.b1 = np.array([
    0.1, -0.2
], dtype=np.float32)

small.W2 = np.array([
    [0.6, -0.5],
    [-0.2, 0.9]
], dtype=np.float32)

small.b2 = np.array([
    0.1, 0.2
], dtype=np.float32)

result = small.forward([0.2, 1.0])

assert np.allclose(
    result,
    [0.552956, -0.162799],
    atol=0.0001
)

print("PASS: Manual mathematical verification")

print("\nALL NETWORK TESTS PASSED")
