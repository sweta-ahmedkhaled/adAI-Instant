import joblib
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

iris = load_iris()

X = iris.data
y = iris.target_names[iris.target]

pipeline = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000),
)

pipeline.fit(X, y)

print(pipeline.predict([[5.1, 3.5, 1.4, 0.2]])[0])

joblib.dump(pipeline, "model.joblib") # serializes the trained Python object and stores it in a file.