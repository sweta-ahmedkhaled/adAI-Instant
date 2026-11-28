import numpy as np

# Formulate the hypothesis, start with deliberately poor parameters
def predict(X, w, b):
    return w * X + b


# Measure the errors with MSE
def mse(y_true, y_pred):
    return np.mean((y_pred - y_true) ** 2)



# Calculate the gradients
def gradients(X, y, w, b):
    errors = predict(X, w, b) - y

    dw = 2 * np.mean(errors * X)
    db = 2 * np.mean(errors)

    return dw, db



def train(X, y, batch_size, learning_rate=0.03, epochs=100, seed=123, w=0.1, b=0.1):
    rng = np.random.default_rng(seed)

    # Always record full-dataset loss for a consistent comparison.
    loss_history = [mse(y, predict(X, w, b))]
    parameter_history = [(w, b)]
    update_count = 0

    for _ in range(epochs):
        indices = rng.permutation(X.size)

        for start in range(0, X.size, batch_size):
            batch_ids = indices[start:start + batch_size]

            X_batch = X[batch_ids]
            y_batch = y[batch_ids]

            dw, db = gradients(X_batch, y_batch, w, b)

            w = w - learning_rate * dw
            b = b - learning_rate * db

            update_count += 1

        # Record progress at the end of each complete epoch.
        loss_history.append(mse(y, predict(X, w, b)))
        parameter_history.append((w, b))

    return {
        "w": w,
        "b": b,
        "loss_history": np.array(loss_history),
        "parameter_history": np.array(parameter_history),
        "updates": update_count,
    }




