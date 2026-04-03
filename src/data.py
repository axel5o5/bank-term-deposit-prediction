import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
import warnings
warnings.filterwarnings("ignore")

SEED = 42
DATA_PATH = "bank-additional/bank-additional-full.csv"


def load_raw():
    df = pd.read_csv(DATA_PATH, sep=";")
    df["y"] = (df["y"] == "yes").astype(int)
    df.drop(columns=["duration"], inplace=True)  # leaks target
    return df


def engineer_features(df):
    df["prev_contacted"] = (df["pdays"] != 999).astype(int)  # 999 = never contacted
    df["campaign"] = df["campaign"].clip(upper=10)
    return df


def split(X, y):
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)
    return X_tr, X_val, X_te, y_tr, y_val, y_te


def _impute_unknowns(X_tr, X_val, X_te):
    """Compute imputation modes from X_tr only, then apply to all splits."""
    # default is kept as-is (21% unknown -- informative, not imputed)
    modes = {}
    for col in ["job", "marital", "education", "housing", "loan"]:
        modes[col] = X_tr.loc[X_tr[col] != "unknown", col].mode()[0]

    result = []
    for df in [X_tr, X_val, X_te]:
        d = df.copy()
        for col, mode in modes.items():
            d[col] = d[col].replace("unknown", mode)
        result.append(d)
    return result


def _encode_all(X_tr, X_val, X_te):
    """Encode all three splits consistently. Categories derived from X_tr only."""
    edu_order   = ["illiterate", "basic.4y", "basic.6y", "basic.9y",
                   "high.school", "professional.course", "university.degree", "unknown"]
    month_order = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"]
    dow_order   = ["mon","tue","wed","thu","fri"]

    # Ordinal -- order is predefined, not data-driven; safe to apply per split
    splits = []
    for df in [X_tr, X_val, X_te]:
        d = df.copy()
        for col, order in [("education", edu_order), ("month", month_order), ("day_of_week", dow_order)]:
            d[col] = OrdinalEncoder(categories=[order]).fit_transform(d[[col]])
        splits.append(d)
    X_tr_e, X_val_e, X_te_e = splits

    # Label encode -- categories derived from X_tr so codes are consistent
    for col in ["default", "housing", "loan", "contact"]:
        cats = sorted(X_tr_e[col].unique())
        for df in [X_tr_e, X_val_e, X_te_e]:
            df[col] = pd.Categorical(df[col], categories=cats).codes

    # One-hot -- encode each split, then align val/test columns to train
    ohe_cols = ["job", "marital", "poutcome"]
    X_tr_e  = pd.get_dummies(X_tr_e,  columns=ohe_cols, drop_first=False)
    X_val_e = pd.get_dummies(X_val_e, columns=ohe_cols, drop_first=False).reindex(columns=X_tr_e.columns, fill_value=0)
    X_te_e  = pd.get_dummies(X_te_e,  columns=ohe_cols, drop_first=False).reindex(columns=X_tr_e.columns, fill_value=0)

    return X_tr_e, X_val_e, X_te_e


def make_scaler(X_tr):
    num_cols = X_tr.select_dtypes(include=np.number).columns.tolist()
    sc = StandardScaler().fit(X_tr[num_cols])
    return sc, num_cols


def apply_scaler(sc, num_cols, *dfs):
    out = []
    for df in dfs:
        d = df.copy()
        d[num_cols] = sc.transform(df[num_cols])
        out.append(d)
    return out


def run():
    df = load_raw()
    df = engineer_features(df)  # pure arithmetic, no leakage risk

    # Split before any imputation or encoding
    X, y = df.drop(columns=["y"]), df["y"]
    X_tr, X_val, X_te, y_tr, y_val, y_te = split(X, y)

    # Impute using training modes only
    X_tr, X_val, X_te = _impute_unknowns(X_tr, X_val, X_te)

    # Encode consistently (categories anchored to X_tr)
    X_tr, X_val, X_te = _encode_all(X_tr, X_val, X_te)

    # Scale (fit on X_tr only)
    sc, num_cols = make_scaler(X_tr)
    X_tr_sc, X_val_sc, X_te_sc = apply_scaler(sc, num_cols, X_tr, X_val, X_te)

    return {
        "X_tr": X_tr, "X_val": X_val, "X_te": X_te,
        "y_tr": y_tr, "y_val": y_val, "y_te": y_te,
        "X_tr_sc": X_tr_sc, "X_val_sc": X_val_sc, "X_te_sc": X_te_sc,
    }
