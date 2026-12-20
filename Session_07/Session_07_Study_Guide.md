# Session 07 | Keras end to end, training dynamics and regularisation

**Module 2 · Artificial neural networks · Study guide and 65-minute lab**

Can a model achieve 75% accuracy while missing most positive cases? In the session example, it missed 9 of 15. This guide follows the decisions behind that result, from choosing inputs to setting a classification threshold.

## 1. Define the prediction task

The [UCI Heart Failure Clinical Records dataset](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records) contains 299 patients, 12 predictors and one target, `DEATH_EVENT`. During follow-up, 96 patients died and 203 had no recorded death. Follow-up length varies. The label alone cannot establish a fixed 30-day or 90-day risk. Use this example for teaching only.

| Term | Definition | Session example |
|---|---|---|
| Feature | An input available when a prediction is made | Age or an available lab result |
| Target | The outcome the model learns to predict | 1 for a recorded death during follow-up, 0 otherwise |
| Binary classification | Choosing between two classes | Predict 0 or 1 |
| Data leakage | Information enters training or evaluation that would be unavailable in the intended use | Using eventual follow-up duration at the initial assessment |
| Generalisation | How well a learned pattern holds on unseen examples | Performance on new patients |
| Baseline | A simple reference for judging improvement | Always predict 0, then try logistic regression |

**First check.** Always predicting 0 gives 203/299 = **67.9% accuracy** and **0% recall** for deaths. An accuracy score only becomes meaningful alongside a baseline and the errors that matter.

### Prepare the data

1. Set the prediction time. Exclude `time`, which records future follow-up duration, and separate the target. This leaves 11 candidate inputs. Confirm each is available at the intended prediction time.
2. Split before fitting preprocessing. Training data teaches the model. Validation data guides choices. Reserve the test set for one final evaluation. A stratified split keeps class proportions similar.
3. Fit numerical scaling on training rows only. Standardisation uses `z = (x − training mean) / training standard deviation`. Comparable scales can make gradient updates easier to optimise.
4. Keep binary indicators as 0/1. For other datasets, consider one-hot encoding for a few unordered categories and learned embeddings for many categories.
5. Reuse the fitted transformations, feature order and units for validation, testing and inference.

## 2. Build and train a Keras classifier

A **multilayer perceptron (MLP)** is a feedforward network of fully connected layers. Each **Dense** unit computes a weighted sum plus a bias. An **activation function** transforms that result. ReLU keeps positive values and sets negative values to zero. A final sigmoid produces a score between 0 and 1.

| Keras operation | Purpose |
|---|---|
| `Sequential` | Connect layers in order |
| `compile()` | Choose the optimiser, loss and metrics |
| `fit()` | Update weights from training batches and record a history |
| `evaluate()` | Measure loss and metrics without updating weights |
| `predict()` | Generate scores for new inputs |
| `save()` and `load_model()` | Store and restore the network |

### Worked example · Count the parameters

For a Dense layer with biases, **parameters = (inputs + 1) × units**. Each unit receives one weight per input and one bias.

| Layer | Calculation | Trainable parameters |
|---|---:|---:|
| 11 input features, 64 ReLU units | (11 + 1) × 64 | 768 |
| 64 inputs, 32 ReLU units | (64 + 1) × 32 | 2,080 |
| 32 inputs, 1 sigmoid unit | (32 + 1) × 1 | 33 |
| **Total** | | **2,881** |

Check with `model.summary()`. Dropout adds no parameters. BatchNorm with default settings adds a trainable scale and shift per feature, plus two non-trainable moving statistics per feature.

### What happens during training?

- **Forward pass** computes scores from the current weights.
- **Loss** measures prediction error. Binary cross-entropy penalises confident mistakes heavily. For a positive example, the loss is `−ln(p)`, so scores of 0.9 and 0.1 give losses of about 0.105 and 2.303.
- **Backpropagation** computes gradients showing how each parameter affects the loss.
- **Optimiser** uses gradients to update weights. The learning rate controls the step size. Adam adapts updates using past gradients.
- **Metrics** measure performance. The optimiser minimises the training objective even when early stopping monitors a different metric such as validation AUC.

| Term | Meaning |
|---|---|
| Parameter | A learned value, such as a weight or bias |
| Hyperparameter | A chosen setting, such as learning rate, layer width or dropout rate |
| Batch | A group of examples processed together |
| Iteration | One training step, usually one parameter update |
| Epoch | One pass through the training set |

**Quick calculation.** With 179 training rows and batch size 32, five full batches and one batch of 19 give six updates per epoch. Twenty epochs give 120 updates if training runs to completion.

## 3. Read the curves before changing the model

Plot training and validation loss against epoch. Judge “high” and “low” relative to a baseline on the same task.

| Observed pattern | Likely explanation | First experiment |
|---|---|---|
| Both high and still falling | Training may be incomplete | Train longer and monitor validation |
| Both high and flat | Underfitting or poor optimisation | Check labels, scaling and learning rate before increasing capacity |
| Training falls while validation rises persistently | Overfitting | Restore an earlier checkpoint, then test L2 or Dropout |
| Both low with a small gap | Promising fit | Compare against the baseline and audit leakage |
| Loss jumps or diverges | Unstable optimisation | Inspect inputs and try a smaller learning rate |

**Slide 16.** Validation loss bottoms out near epoch 15, then rises towards 0.9 by epoch 60. Training loss keeps falling. If validation loss is the selection metric, keep the checkpoint near epoch 15. A different metric can select a different epoch.

## 4. Understand what each technique changes

**Regularisation** encourages solutions that generalise by limiting how freely the model fits the training data. Excessive regularisation can cause underfitting.

| Technique | Mechanism | Starting experiment |
|---|---|---|
| L1 | Adds λ times the sum of absolute weights. Encourages sparsity | `keras.regularizers.L1(1e-4)` |
| L2 | Adds λ times the sum of squared weights. Large weights incur a larger penalty | `keras.regularizers.L2(1e-3)` |
| Dropout | Randomly zeroes activations during training, reducing dependence on particular combinations | `layers.Dropout(0.3)` |
| Early stopping | Ends training after a monitored metric fails to improve for a chosen number of epochs | Monitor `val_auc` in max mode and restore the best weights |
| Batch normalisation | Uses batch statistics during training and moving statistics during inference. Learns a scale and shift | Try Dense, BatchNorm, then ReLU |
| Glorot and He initialisation | Set the starting weight scale to help signals propagate through layers | Compare Glorot with He for ReLU |

BatchNorm mainly helps optimisation and may also regularise. Initialisation determines where training begins. These roles matter when interpreting experiments.

### Three short demonstrations

**L1 versus L2.** For weights [3, −4], the L1 penalty is 7λ and the L2 penalty is 25λ. Slide 19 shows five of eight Lasso coefficients reaching zero. Ordinary neural-network training with L1 may leave small nonzero weights. A single zero connection need not eliminate an input feature.

**L2 and gradient descent.** The penalty adds `2λw` to each penalised weight’s gradient. Under plain gradient descent, the update becomes `w_new = (1 − 2ηλ)w − η × data_gradient`. Here η is the learning rate. The data gradient can outweigh the shrinkage. [Decoupled weight decay in AdamW differs from adding L2 to Adam's loss](https://arxiv.org/abs/1711.05101).

**Dropout.** At a rate of 0.3, expect 3.3 of 11 hidden activations to drop on average. Five can drop in one draw. A retained activation of 7 becomes 7/0.7 = 10 during training. Its expected value remains 0.7 × 10 + 0.3 × 0 = 7. [Keras disables Dropout at inference](https://keras.io/api/layers/regularization_layers/dropout/).

## 5. Evaluate the decision

A **threshold** converts a score into a label. Predict positive when the score reaches or exceeds the threshold. A **class weight** changes how strongly examples contribute to training loss. Changing a threshold works on existing scores without retraining.

### Worked example · Slides 23 and 27

The slides use four-feature logistic regression on 60 held-out patients. These numbers belong to that demonstration. Your Keras results will vary.

| Actual outcome | Predicted positive | Predicted negative |
|---|---:|---:|
| Death recorded | 6 true positives (TP) | 9 false negatives (FN) |
| No death recorded | 6 false positives (FP) | 39 true negatives (TN) |

| Metric | Question | Result at 0.50 |
|---|---|---:|
| Accuracy | What fraction of all predictions were correct? | 45/60 = 75% |
| Recall | What fraction of recorded deaths did we identify? | 6/15 = 40% |
| Precision | What fraction of positive predictions were correct? | 6/12 = 50% |
| F1 | What is the harmonic mean of precision and recall? | 12/27 = 44.4% |
| ROC-AUC | How well do scores rank positive cases above negative cases across thresholds? | Requires scores across thresholds |

Always predicting 0 also scores 75% accuracy on these 60 patients. It misses all 15 positives. Under the slide's illustrative cost rule, `cost = 5 × FN + FP`, the classifier costs **51** and the all-negative baseline costs **75**. Flagging everyone costs **45**. At 0.50 the model still loses to that simple rule on cost.

**Try the slider.** Lower the threshold and count additional positives and false alarms. Slide 27 finds a minimum near 0.13 on its sample. The 5-to-1 cost ratio is fictional and the threshold is sample-specific. [Choose the threshold on validation data](https://scikit-learn.org/stable/modules/classification_threshold.html), freeze it, then test once. The 40% ejection-fraction cutoff on slide 26 splits a measured feature, while 0.13 cuts the model score.

## 6. Run the 65-minute lab

### A · Prepare the pipeline · 15 minutes

- Use a reproducible stratified split, for example 179 training, 60 validation and 60 test rows. Record the class counts.
- Fit the scaler on training rows. Compare raw and scaled inputs using identical MLP settings. Plot validation loss for both runs.
- **Leakage demonstration.** On training and validation data only, compare logistic regression with and without follow-up duration. Explain why the version using future information is ineligible even if it scores higher.

### B · Establish a baseline · 20 minutes

Train logistic regression and a small MLP on the same eligible inputs. The following notebook excerpt assumes preprocessed arrays and binary labels from Part A.

```python
import keras
from keras import layers

keras.utils.set_random_seed(42)
model = keras.Sequential([
    keras.Input(shape=(X_train.shape[1],)),
    layers.Dense(64, activation="relu", kernel_initializer="he_normal"),
    layers.Dense(32, activation="relu", kernel_initializer="he_normal"),
    layers.Dense(1, activation="sigmoid"),
])
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=1e-3),
    loss="binary_crossentropy",
    metrics=[keras.metrics.AUC(name="auc"),
             keras.metrics.BinaryCrossentropy(name="bce")],
)
model.summary()
history = model.fit(
    X_train, y_train, validation_data=(X_val, y_val),
    epochs=100, batch_size=32, verbose=0,
)
```

Check the parameter count. Plot `bce` and `val_bce` from `history.history`. Mark the epoch with the highest `val_auc`. Does it coincide with the lowest validation BCE?

### C · Compare techniques · 20 minutes

Build a fresh network for each run. Keep the split, seed, optimiser, batch size and epoch budget fixed. Compare fixed-duration runs at their final epoch. For the early-stopping run, evaluate the restored checkpoint. Use the separate BCE metric because [Keras adds weight penalties to the loss](https://keras.io/api/layers/regularizers/).

| Run | Single change from baseline MLP | Epochs run | Val AUC | Val BCE | Recall at 0.50 |
|---|---|---|---|---|---|
| Logistic regression | Simpler reference model | N/A | | | |
| Baseline MLP | None | | | | |
| L2 | Add L2 of 0.001 to both hidden kernels | | | | |
| Dropout | Add rate 0.3 after each hidden ReLU | | | | |
| BatchNorm | Insert before the first ReLU | | | | |
| Early stopping | Monitor validation AUC with patience 10 | | | | |

For the last run, pass this callback to `fit()` using `callbacks=[stop]`.

```python
stop = keras.callbacks.EarlyStopping(
    monitor="val_auc", mode="max", patience=10, restore_best_weights=True
)
```

Select a model by validation AUC. Sweep thresholds on its validation scores and minimise the illustrative cost. Compare against flagging everyone and flagging nobody. If logistic regression wins, also choose a separate validation threshold for the best MLP used in Part D. Freeze all choices, then report the final test confusion matrix, precision, recall and cost. With only 299 observations, small differences can shift across splits. Repeat with several seeds if time permits.

### D · Save, reload and serve · 10 minutes

1. Save the best Keras network with `model.save("model.keras")`. If logistic regression wins, record that result and use the best MLP for the Keras serving exercise.
2. Save the fitted preprocessor, ordered input names, units, class labels and the threshold selected for the served model.
3. Reload the network with `keras.models.load_model("model.keras")`. Connect a local Gradio form to a function that validates inputs, applies the saved transformations and returns the score and decision.
4. Send the same synthetic row through the notebook and form. Check that scores agree within numerical tolerance and decisions match. If they differ, inspect feature order, units, preprocessing and threshold.

**Lab hand-in.** Include the curves, completed comparison table, threshold rationale, final test results and one successful reload check. Finish with one sentence explaining whether the MLP improved on logistic regression and which result supports your conclusion.
