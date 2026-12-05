from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
ONE_HOT_COLS = ["MARRIAGE", "EDUCATION"]
PASS_COLS = ["SEX"]
NUMERIC_COLS = (
    ["LIMIT_BAL", "AGE"]
    + [f"PAY_{i}" for i in [0, 2, 3, 4, 5, 6]]
    + [f"BILL_AMT{i}" for i in range(1, 7)]
    + [f"PAY_AMT{i}" for i in range(1, 7)]
    
)

def clean_credit_data(X):
    X = X.copy()
    X["EDUCATION"] = X["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    X["MARRIAGE"] = X["MARRIAGE"].replace({0: 3})
    return X

def build_preprocessor():
    column_transformer = ColumnTransformer(
        transformers=[
            ("scale", StandardScaler(), NUMERIC_COLS),
            ("onehot", OneHotEncoder(handle_unknown="ignore"), ONE_HOT_COLS),
            ("pass", "passthrough", PASS_COLS),
        ]
    )

    return Pipeline([
        ("clean", FunctionTransformer(clean_credit_data)),
        ("columns", column_transformer),
    ])
   
