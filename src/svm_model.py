"""Support Vector Machine (RBF kernel) on HOG features."""
import joblib
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config


def _make_pipeline(c_value=10, seed=config.RANDOM_SEED):
    # StandardScaler gives every HOG feature zero mean / unit variance,
    # which SVMs need to work well.
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(kernel="rbf", C=c_value, gamma="scale", random_state=seed)),
    ])


def train_svm(x_train, y_train, seed=config.RANDOM_SEED):
    """Tune C with cross-validation on the training set, then refit on all of it."""
    search = GridSearchCV(
        _make_pipeline(seed=seed),
        param_grid={"svm__C": config.SVM_C_GRID},
        cv=config.CV_FOLDS,
        scoring="accuracy",
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    return search.best_estimator_, search.best_params_, float(search.best_score_)


def train_svm_fixed(x_train, y_train, c_value=10, seed=config.RANDOM_SEED):
    """Fast SVM without tuning - used for the feature ablation study."""
    model = _make_pipeline(c_value, seed)
    model.fit(x_train, y_train)
    return model


def save_model(model, path):
    joblib.dump(model, path)


def load_model(path):
    return joblib.load(path)