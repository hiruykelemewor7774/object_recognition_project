"""k-Nearest Neighbours on HOG features (comparison model)."""
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config


def train_knn(x_train, y_train):
    """Tune k by cross-validation on the training set, then refit on all of it."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(weights="distance")),
    ])
    search = GridSearchCV(
        pipeline,
        param_grid={"knn__n_neighbors": config.KNN_K_GRID},
        cv=config.CV_FOLDS,
        scoring="accuracy",
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def save_model(model, path):
    joblib.dump(model, path)