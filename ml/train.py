
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import joblib

# 1. load Data 
iris = load_iris() 

# 2. Separate Target from Features
X = iris.data
y = iris.target_names[iris.target]

# print(X[:5])
# print(y[:5])

# Normalization (Types): make Data at the same Scale
# 3. creat pipeline ? Sequence of Operations
pipeline = make_pipeline(
    StandardScaler(), # some statistics
    LogisticRegression(max_iter=1000) # wieghts
)

# 4. training
pipeline.fit(X, y)

# 5. prediction
print(   pipeline.predict([ [5.1, 3.5, 1.4, 0.2] ])[0]     )


# 6. save for deployment 
joblib.dump(pipeline, "model.joblib") # Artifact, Model, Weights, Statistics, Preprocessing Steps

