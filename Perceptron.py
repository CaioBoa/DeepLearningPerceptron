import numpy as np

class Perceptron:
    """
    Single-layer Perceptron implemented from scratch.
    """
    def __init__(
        self,
        lr: float = 0.1,
        max_epochs: int = 100,
        random_state: int | None = None,
        track_history: bool = True,
    ):
        self.lr = lr
        self.max_epochs = max_epochs
        self.random_state = random_state
        self.track_history = track_history

        self.w = None
        self.b = 0.0
        self.accuracy_history_ = []

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Compute raw scores (w·x + b).
        X: shape (n_samples, n_features)
        """
        if self.w is None:
            raise ValueError("Model is not fitted yet.")
        return X @ self.w + self.b

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predict labels in {-1, +1} using sign(w·x + b).
        """
        scores = self.decision_function(X)
        return np.where(scores >= 0, 1, -1)

    def fit(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Fit the perceptron on labels in {-1, +1}.
        Stops early if an epoch completes with zero updates.
        Records accuracy after each epoch.
        Returns a training log with 'epochs_run' and 'converged' keys.
        """
        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape

        # Initialize parameters
        self.w = np.zeros(n_features, dtype=float)
        self.b = 0.0
        self.accuracy_history_ = []
        self.boundary_history_ = []

        indices = np.arange(n_samples)

        converged = False
        epochs_run = 0

        for epoch in range(self.max_epochs):
            epochs_run += 1
            # Shuffle each epoch for robustness
            rng.shuffle(indices)
            updates = 0

            for idx in indices:
                x_i = X[idx]
                y_i = y[idx]  # must be -1 or +1
                margin = y_i * (np.dot(self.w, x_i) + self.b)
                if margin <= 0:
                    # Misclassified -> update
                    self.w = self.w + self.lr * y_i * x_i
                    self.b = self.b + self.lr * y_i
                    updates += 1

            # Accuracy after epoch
            y_pred = self.predict(X)
            acc = np.mean(y_pred == y)
            self.accuracy_history_.append(acc)

            if updates == 0:
                converged = True
                break

        return {"epochs_run": epochs_run, "converged": converged}

