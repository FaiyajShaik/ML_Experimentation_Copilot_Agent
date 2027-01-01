
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor



def train_logistic_regression(
    X_train,
    y_train,
) -> dict:
    """
    Train a Logistic Regression classification model.
    """

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have the same number of records."
        )

    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "Logistic Regression",
        "training_records": len(y_train),
        "training_accuracy": round(
            model.score(X_train, y_train), 4
        ),
        "status": "trained",
    }





def train_decision_tree(
    X_train,
    y_train,
) -> dict:
    """
    Train a Decision Tree classification model.
    """

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have the same number of records."
        )

    model = DecisionTreeClassifier(
        random_state=42,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "Decision Tree",
        "training_records": len(y_train),
        "training_accuracy": round(
            model.score(X_train, y_train), 4
        ),
        "tree_depth": model.get_depth(),
        "number_of_leaves": model.get_n_leaves(),
        "status": "trained",
    }





def train_random_forest(
    X_train,
    y_train,
) -> dict:
    """
    Train a Random Forest classification model.
    """

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have the same number of records."
        )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "Random Forest",
        "training_records": len(y_train),
        "training_accuracy": round(
            model.score(X_train, y_train), 4
        ),
        "number_of_trees": model.n_estimators,
        "status": "trained",
    }




def train_xgboost(X_train, y_train):
    if len(X_train) != len(y_train):
        raise ValueError(
            "Training features and target must have the same number of records."
        )

    label_encoder = LabelEncoder()
    y_train_encoded = label_encoder.fit_transform(y_train)

    model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        eval_metric="logloss",
        n_jobs=-1,
    )

    model.fit(X_train, y_train_encoded)

    model._target_label_encoder = label_encoder

    return {
        "model": model,
        "model_name": "XGBoost",
        "training_records": len(y_train),
        "training_accuracy": round(
            model.score(X_train, y_train_encoded), 4
        ),
        "status": "trained",
    }


def train_lightgbm(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of records.")

    model = LGBMClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=-1,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "LightGBM",
        "training_records": len(y_train),
        "training_accuracy": round(model.score(X_train, y_train), 4),
        "number_of_trees": model.n_estimators,
        "status": "trained",
    }
    
    
    
    
    
    
def train_linear_regression(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of records.")

    model = LinearRegression()

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "Linear Regression",
        "training_records": len(y_train),
        "training_r2_score": round(model.score(X_train, y_train), 4),
        "number_of_features": X_train.shape[1],
        "status": "trained",
    }





def train_decision_tree_regressor(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train must contain the same number of records."
        )
    
    model = DecisionTreeRegressor(
        max_depth =10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
    )
    
    model.fit(X_train, y_train)
    
    return{
        "model": model,
        "model_name": "Decision Tree Regressor",
        "training_records": len(y_train),
        "training_r2_score": round(model.score(X_train, y_train), 4),
        "tree_depth": model.get_depth(),
        "number_of_leaves": model.get_n_leaves(),
        "status": "trained",
    }






def train_random_forest_regressor(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train must contain the same number of records."
        )

    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "Random Forest Regressor",
        "training_records": len(y_train),
        "training_r2_score": round(model.score(X_train, y_train), 4),
        "number_of_trees": model.n_estimators,
        "status": "trained",
    }






def train_xgboost_regressor(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train must contain the same number of records."
        )

    model = XGBRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "XGBoost Regressor",
        "training_records": len(y_train),
        "training_r2_score": round(model.score(X_train, y_train), 4),
        "number_of_trees": model.n_estimators,
        "status": "trained",
    }
    





def train_lightgbm_regressor(X_train, y_train) -> dict:
    if len(X_train) != len(y_train):
        raise ValueError(
            "X_train and y_train must contain the same number of records."
        )

    model = LGBMRegressor(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=-1,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(X_train, y_train)

    return {
        "model": model,
        "model_name": "LightGBM Regressor",
        "training_records": len(y_train),
        "training_r2_score": round(model.score(X_train, y_train), 4),
        "number_of_trees": model.n_estimators,
        "status": "trained",
    }