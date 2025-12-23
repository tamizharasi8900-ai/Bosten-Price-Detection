# backend/model_utils.py
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

FEATURE_NAMES = [
    'CRIM','ZN','INDUS','CHAS','NOX','RM','AGE','DIS','RAD','TAX','PTRATIO','B','LSTAT'
]

def load_boston_dataset():
    """
    Robust loader for Boston dataset. Uses fetch_openml for modern sklearn.
    Returns (X: DataFrame, y: Series) with columns in FEATURE_NAMES order.
    """
    try:
        from sklearn.datasets import fetch_openml
        b = fetch_openml(name='Boston', version=1, as_frame=True)
        df = b.frame
        # target may be 'MEDV' or 'medv' or last column
        if 'MEDV' in df.columns:
            y = df['MEDV']
            X = df.drop(columns=['MEDV'])
        elif 'medv' in df.columns:
            y = df['medv']
            X = df.drop(columns=['medv'])
        else:
            y = df.iloc[:, -1]
            X = df.iloc[:, :-1]
    except Exception:
        # fallback for older sklearn
        try:
            from sklearn.datasets import load_boston
            d = load_boston()
            X = pd.DataFrame(d.data, columns=d.feature_names)
            y = pd.Series(d.target, name='MEDV')
        except Exception as e:
            raise RuntimeError("Unable to load Boston dataset. Ensure internet or compatible sklearn.") from e

    # Normalize column names to FEATURE_NAMES if counts match
    if len(X.columns) == len(FEATURE_NAMES):
        X.columns = FEATURE_NAMES
    # Ensure numeric and reset index
    X = X.astype(float).reset_index(drop=True)
    y = pd.to_numeric(y).reset_index(drop=True)
    return X, y

def preprocess(X, scaler=None, fit_scaler=True):
    """
    Fill missing values (median) then scale with StandardScaler.
    Returns (Xs: DataFrame, scaler)
    """
    Xc = X.copy().astype(float)
    if Xc.isnull().any().any():
        Xc = Xc.fillna(Xc.median())
    if scaler is None and fit_scaler:
        scaler = StandardScaler()
        Xs = pd.DataFrame(scaler.fit_transform(Xc), columns=Xc.columns, index=Xc.index)
    else:
        Xs = pd.DataFrame(scaler.transform(Xc), columns=Xc.columns, index=Xc.index)
    return Xs, scaler

def split_data(X, y, test_size=0.2, random_state=42):
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
