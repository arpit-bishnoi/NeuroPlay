
import numpy as np


class NeuralNetwork:

    def __init__(
        self,
        input_size=12,
        hidden_size=8,
        output_size=6,
        seed=42
    ):

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.rng = np.random.default_rng(seed)

        # Initialize input-to-hidden weights
        limit1 = np.sqrt(
            6 / (input_size + hidden_size)
        )

        self.W1 = self.rng.uniform(
            -limit1,
            limit1,
            size=(input_size, hidden_size)
        ).astype(np.float32)

        # Hidden-layer biases
        self.b1 = np.zeros(
            hidden_size,
            dtype=np.float32
        )

        # Initialize hidden-to-output weights
        limit2 = np.sqrt(
            6 / (hidden_size + output_size)
        )

        self.W2 = self.rng.uniform(
            -limit2,
            limit2,
            size=(hidden_size, output_size)
        ).astype(np.float32)

        # Output-layer biases
        self.b2 = np.zeros(
            output_size,
            dtype=np.float32
        )

    def forward(self, inputs):

        inputs = np.asarray(
            inputs,
            dtype=np.float32
        )

        if inputs.shape != (self.input_size,):
            raise ValueError("Invalid input shape")

        # Hidden layer
        self.z1 = inputs @ self.W1 + self.b1

        self.hidden = np.tanh(self.z1)

        # Output layer
        self.output = (
            self.hidden @ self.W2 + self.b2
        )

        return self.output

    def predict(self, inputs):

        scores = self.forward(inputs)

        action = np.argmax(scores)

        return int(action)

    def get_parameters(self):

        return np.concatenate([
            self.W1.flatten(),
            self.b1,
            self.W2.flatten(),
            self.b2
        ])

    def set_parameters(self, parameters):

        parameters = np.asarray(
            parameters,
            dtype=np.float32
        )

        expected_size = (
            self.input_size * self.hidden_size
            + self.hidden_size
            + self.hidden_size * self.output_size
            + self.output_size
        )

        if parameters.shape != (expected_size,):
            raise ValueError("Invalid parameters")

        index = 0

        size = self.input_size * self.hidden_size

        self.W1 = parameters[
            index:index + size
        ].reshape(
            self.input_size,
            self.hidden_size
        ).copy()

        index += size

        self.b1 = parameters[
            index:index + self.hidden_size
        ].copy()

        index += self.hidden_size

        size = self.hidden_size * self.output_size

        self.W2 = parameters[
            index:index + size
        ].reshape(
            self.hidden_size,
            self.output_size
        ).copy()

        index += size

        self.b2 = parameters[
            index:index + self.output_size
        ].copy()

    def save(self, filename):

        np.savez(
            filename,
            W1=self.W1,
            b1=self.b1,
            W2=self.W2,
            b2=self.b2
        )

    @classmethod
    def load(cls, filename):

        with np.load(
            filename,
            allow_pickle=False
        ) as data:

            network = cls(
                input_size=data["W1"].shape[0],
                hidden_size=data["W1"].shape[1],
                output_size=data["W2"].shape[1]
            )

            network.W1 = data["W1"].copy()
            network.b1 = data["b1"].copy()
            network.W2 = data["W2"].copy()
            network.b2 = data["b2"].copy()

        return network
