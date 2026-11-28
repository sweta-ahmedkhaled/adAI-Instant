from instant_src import predict, mse, gradients, train
import matplotlib.pyplot as plt
import numpy as np



# Set the style and parameters for the plots
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "figure.figsize": (7, 4), # size of the figure
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})



# Create a scatter plot
def scatter_plot(X, y):
    plt.scatter(X, y, alpha=0.65, label="Observed data")
    # plt.plot(
    #     x_line,
    #     2.5 * x_line + 1.2,
    #     color="black",
    #     linestyle="--",
    #     label="Underlying reality",
    # )
    plt.xlabel("Input x")
    plt.ylabel("Target y")
    plt.title("Observations = underlying relationship + noise")
    plt.legend()
    plt.tight_layout()
    plt.show()


    # Draw the initial hypothesis
def draw_hypothesis(X, y, w, b, w2=None, b2=None):
    x_line = np.linspace(X.min(), X.max(), 200)
    plt.scatter(X, y, alpha=0.55, label="Observed data")
    plt.plot(
        x_line,
        predict(x_line, w, b),
        color="tab:orange",
        linewidth=2,
        label="Initial hypothesis",
    )
    if w2 is not None and b2 is not None:
        plt.plot(
            x_line,
            predict(x_line, w2, b2),
            color="tab:blue",
            linewidth=2,
            label="Updated hypothesis",
        )
    plt.xlabel("Input x")
    plt.ylabel("Target y")
    plt.title("A hypothesis can make predictions before it learns")
    plt.legend()
    plt.tight_layout()
    plt.show()




def draw_residuals(X, y, y_pred, sample_ids=None):
    if sample_ids is None:
        sample_ids = range(len(X))
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, label='Data points', color='blue')
    plt.plot(X, y_pred, label='Predicted line', color='red')
    
    for i in sample_ids:
        plt.plot([X[i], X[i]], [y[i], y_pred[i]], color='green', linestyle='--')
    
    plt.title('Residuals Visualization')
    plt.xlabel('X')
    plt.ylabel('y')
    plt.legend()
    plt.show()





def gradient_updates_comparisons(results, X, y, x_line):
    colors = {
        "Batch GD": "tab:blue",
        "SGD": "tab:orange",
        "Mini-batch GD": "tab:green",
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    for name, result in results.items():
        axes[0].plot(
            result["loss_history"],
            color=colors[name],
            label=name,
        )

        axes[1].plot(
            x_line,
            predict(x_line, result["w"], result["b"]),
            color=colors[name],
            label=name,
        )

    axes[0].set(
        xlabel="Epoch",
        ylabel="Full-dataset MSE",
        title="Same objective, different update schedules",
        yscale="log",
    )
    axes[0].legend()

    axes[1].scatter(X, y, color="gray", alpha=0.4)
    axes[1].set(
        xlabel="Input x",
        ylabel="Target y",
        title="Final prediction lines",
    )
    axes[1].legend()

    plt.tight_layout()
    plt.show()




def show_loss_surface(learning_rate=0.03, epochs=40, w_initial=-1.0, b_initial=-1.0, X=None, y=None):
    n = X.size
    start = np.array([w_initial, b_initial], dtype=float)

    # Exact least-squares solution: reference minimum.
    design = np.column_stack([X, np.ones(n)])
    w_best, b_best = np.linalg.lstsq(design, y, rcond=None)[0]
    minimum_loss = mse(y, predict(X, w_best, b_best))

    # For this quadratic, batch GD is stable when:
    # 0 < learning_rate < 2 / largest Hessian eigenvalue.
    hessian = 2 * np.array([
        [np.mean(X**2), np.mean(X)],
        [np.mean(X),    1.0],
    ])
    stable_limit = 2 / np.linalg.eigvalsh(hessian).max()

    # Fixed parameter window: changing η does not change the landscape.
    w_limits = (min(start[0], w_best) - 1, max(start[0], w_best) + 1)
    b_limits = (min(start[1], b_best) - 1, max(start[1], b_best) + 1)

    W, B = np.meshgrid(
        np.linspace(*w_limits, 65),
        np.linspace(*b_limits, 65),
    )

    # Full-dataset MSE for every parameter pair.
    Z = np.mean(
        (
            W[..., None] * X
            + B[..., None]
            - y
        ) ** 2,
        axis=-1,
    )

    def trace(batch_size):
        """Train locally without changing the earlier notebook results."""
        shuffle_rng = np.random.default_rng(123)
        w, b = start.copy()

        path = [(w, b)]
        losses = [mse(y, predict(X, w, b))]
        data_passes = [0.0]
        seen = 0
        stopped = False

        for epoch in range(epochs):
            indices = shuffle_rng.permutation(n)

            for offset in range(0, n, batch_size):
                ids = indices[offset:offset + batch_size]

                dw, db = gradients(X[ids], y[ids], w, b)

                new_w = w - learning_rate * dw
                new_b = b - learning_rate * db

                # Stop divergent runs before overflow or unreadable scales.
                if (
                    not np.isfinite([new_w, new_b]).all()
                    or max(abs(new_w), abs(new_b)) > 100
                ):
                    stopped = True
                    break

                new_loss = mse(y, predict(X, new_w, new_b))

                if not np.isfinite(new_loss) or new_loss > 100_000:
                    stopped = True
                    break

                w, b = new_w, new_b
                seen += ids.size

                path.append((w, b))
                losses.append(new_loss)
                data_passes.append(seen / n)

            if stopped:
                break

        return (
            np.array(path),
            np.array(losses),
            np.array(data_passes),
            stopped,
        )

    methods = [
        ("Batch GD", n, "tab:blue", "-"),
        ("SGD", 1, "tab:orange", "--"),
        ("Mini-batch GD", 16, "tab:green", "-."),
    ]

    fig = plt.figure(figsize=(13, 5))
    ax_surface = fig.add_subplot(121, projection="3d")
    ax_loss = fig.add_subplot(122)

    ax_surface.plot_surface(
        W, B, Z,
        cmap="Blues",
        alpha=0.28,
        linewidth=0,
        antialiased=True,
    )

    ax_surface.scatter(
        *start,
        mse(y, predict(X, *start)),
        color="black",
        marker="o",
        s=45,
        label="Starting point",
        depthshade=False,
    )

    ax_surface.scatter(
        w_best, b_best, minimum_loss,
        color="purple",
        marker="*",
        s=160,
        label="Least-squares minimum",
        depthshade=False,
    )

    notices = []

    for name, batch_size, color, linestyle in methods:
        path, losses, passes, stopped = trace(batch_size)

        # Hide out-of-window sections without connecting across gaps.
        inside = (
            (path[:, 0] >= w_limits[0])
            & (path[:, 0] <= w_limits[1])
            & (path[:, 1] >= b_limits[0])
            & (path[:, 1] <= b_limits[1])
        )

        visible_path = np.where(inside[:, None], path, np.nan)
        visible_losses = np.where(inside, losses, np.nan)

        ax_surface.plot(
            visible_path[:, 0],
            visible_path[:, 1],
            visible_losses,
            color=color,
            linestyle=linestyle,
            linewidth=2,
            label=name,
        )

        ax_loss.plot(
            passes,
            losses,
            color=color,
            linestyle=linestyle,
            label=name,
        )

        if not inside.all():
            notices.append(f"{name}: path leaves the surface window.")

        if stopped:
            notices.append(f"{name}: stopped by the divergence guard.")

    ax_surface.set(
        xlabel="Weight w",
        ylabel="Bias b",
        zlabel="Full-dataset MSE",
        title=f"Parameter paths · learning rate = {learning_rate:.3f}",
        xlim=w_limits,
        ylim=b_limits,
        zlim=(0, Z.max() * 1.05),
    )
    ax_surface.view_init(elev=28, azim=-125)
    ax_surface.legend(fontsize=8, loc="upper left")

    ax_loss.axhline(
        minimum_loss,
        color="purple",
        linestyle=":",
        label="Minimum MSE",
    )
    ax_loss.set(
        xlabel="Epochs / data passes",
        ylabel="Full-dataset MSE",
        yscale="log",
        title="Progress after every update",
    )
    ax_loss.legend(fontsize=9)

    plt.tight_layout()
    plt.show()
    plt.close(fig)

    print(f"Batch GD stability range: 0 < η < {stable_limit:.3f}")
    print("This bound does not guarantee stable SGD or mini-batch updates.")
    print("Same epochs ≠ same update count or computation time.")

    for notice in notices:
        print(notice)


