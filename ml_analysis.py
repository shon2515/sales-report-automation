"""Statistical learning tools. All models operate on explicitly selected data."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from analysis import parse_dates

SEED = 42
MAX_ML_ROWS = 30_000

def numeric_frame(df, columns):
    return df[list(columns)].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)

def detect_column(columns, aliases):
    lookup = {''.join(ch for ch in str(c).lower() if ch.isalnum()): c for c in columns}
    for name in aliases:
        key = ''.join(ch for ch in name.lower() if ch.isalnum())
        if key in lookup:
            return lookup[key]
    return None

def measure_columns(df):
    numeric = df.select_dtypes(include="number").columns.tolist()
    filtered = []
    for c in numeric:
        k = ''.join(ch for ch in str(c).lower() if ch.isalnum())
        if k.endswith("id") or k in {"zipcode","postalcode","year","month","day","index","rownumber"}:
            continue
        if df[c].nunique(dropna=True) >= 2:
            filtered.append(c)
    return filtered

def errors(actual, predicted):
    return {"MAE": float(mean_absolute_error(actual, predicted)),
            "RMSE": float(np.sqrt(mean_squared_error(actual, predicted)))}

def business_kpis(df, revenue=None, profit=None, quantity=None, order_id=None):
    result = {}
    for name, col in [("Revenue",revenue),("Profit",profit),("Quantity",quantity)]:
        if col is not None:
            series = numeric_frame(df,[col])[col]
            if series.notna().any():
                result[name] = float(series.sum(min_count=1))
    if order_id is not None:
        result["Unique orders"] = int(df[order_id].nunique(dropna=True))
    if "Revenue" in result and "Profit" in result and result["Revenue"] != 0:
        result["Profit margin (%)"] = 100 * result["Profit"]/result["Revenue"]
    return result

def forecast_data(df, date_col, metric_col, freq, fill_gaps=False):
    dates = parse_dates(df[date_col])
    valid = dates.notna()
    if not valid.any():
        raise ValueError("No valid dates in the selected column.")
    if metric_col is None:
        values = pd.Series(1.0, index=df.index)
    else:
        values = numeric_frame(df, [metric_col])[metric_col]
    periods = dates.loc[valid].dt.to_period(freq)
    y = values.loc[valid].groupby(periods, sort=True).sum(min_count=1)
    if not len(y):
        raise ValueError("No available observations.")
    span = y.index[-1].ordinal - y.index[0].ordinal + 1
    if span > 2000:
        raise ValueError("More than 2,000 calendar periods. Choose a coarser time interval.")
    complete = pd.period_range(y.index.min(), y.index.max(), freq=freq)
    gaps = len(complete)-len(y)
    if gaps and not fill_gaps:
        raise ValueError(f"{gaps} calendar periods have no rows. Choose a different interval or explicitly treat missing periods as zero.")
    y = y.reindex(complete, fill_value=0 if fill_gaps else np.nan)
    if y.isna().any():
        raise ValueError("At least one observed period has no valid numeric target. Check missing values before forecasting.")
    return y.astype(float), int(valid.sum()), gaps

def _lag_xy(values, lags):
    a = np.asarray(values, dtype=float)
    return np.array([a[i-lags:i] for i in range(lags,len(a))]), a[lags:]

def _forecast_model(name):
    if name == "Ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return RandomForestRegressor(n_estimators=100,max_depth=8,min_samples_leaf=2,random_state=SEED,n_jobs=1)

def _recursive(model, values, horizon, lags):
    history=list(np.asarray(values,dtype=float))
    forecast=[]
    for _ in range(horizon):
        prediction=float(model.predict(np.array(history[-lags:]).reshape(1,-1))[0])
        forecast.append(prediction)
        history.append(prediction)
    return np.asarray(forecast)

def time_forecast(y, lags=3, holdout=3, horizon=3, model_name="Ridge"):
    if len(y) < 12 or len(y)-holdout-lags < max(6,lags+1):
        raise ValueError("Need at least 12 complete periods and six lagged training examples. Use a longer series or fewer lags/holdout periods.")
    if y.isna().any() or not np.isfinite(y).all():
        raise ValueError("Forecast target must contain finite values.")
    train = y.iloc[:-holdout]
    test = y.iloc[-holdout:]
    xtr,ytr = _lag_xy(train,lags)
    baseline = np.repeat(float(train.iloc[-1]),holdout)
    comparison = [{"Model":"Naive (last value)",**errors(test,baseline)}]
    predictions = {}
    for name in ["Ridge","Random Forest"]:
        model = _forecast_model(name).fit(xtr,ytr)
        predicted = _recursive(model,train,holdout,lags)
        predictions[name] = predicted
        comparison.append({"Model":name,**errors(test,predicted)})
    xall,yall = _lag_xy(y,lags)
    final = _forecast_model(model_name).fit(xall,yall)
    future = _recursive(final,y,horizon,lags)
    future_idx = pd.period_range(y.index[-1]+1,periods=horizon,freq=y.index.freq)
    return (pd.DataFrame(comparison), pd.Series(predictions[model_name],index=test.index),
            pd.Series(future,index=future_idx), len(xtr))

def _scaled_features(df, columns):
    x = numeric_frame(df,columns)
    valid = x.notna().all(axis=1)
    x = x.loc[valid]
    if len(x) > MAX_ML_ROWS:
        x = x.sample(MAX_ML_ROWS,random_state=SEED)
    if len(x)<20:
        raise ValueError("At least 20 complete observations are required.")
    if (x.nunique() < 2).any():
        raise ValueError("Every selected feature must vary. Remove constant columns.")
    return x,StandardScaler().fit_transform(x),int(valid.sum())

def detect_anomalies(df, features, contamination=.05):
    x, scaled, complete = _scaled_features(df,features)
    model = IsolationForest(n_estimators=100,contamination=contamination,random_state=SEED,n_jobs=1)
    pred = model.fit_predict(scaled)
    result = x.copy()
    result["Row position"] = x.index.to_numpy()
    result["Anomaly score"] = -model.score_samples(scaled)
    result["Classification"] = np.where(pred==-1,"Flagged","Typical")
    return result.sort_values("Anomaly score",ascending=False),complete

def rfm_data(df, customer, date, amount, order_id=None):
    dates = parse_dates(df[date])
    amounts = numeric_frame(df,[amount])[amount]
    valid = dates.notna() & amounts.notna() & df[customer].notna()
    work = pd.DataFrame({"customer":df.loc[valid,customer].astype(str),
                         "date":dates.loc[valid],"amount":amounts.loc[valid]})
    if order_id is not None:
        work["order"] = df.loc[valid,order_id]
    if work.empty:
        raise ValueError("No rows have a customer, date and monetary value.")
    reference = work["date"].max().normalize()+pd.Timedelta(days=1)
    groups=work.groupby("customer")
    result=pd.DataFrame({"Recency (days)":(reference-groups["date"].max().dt.normalize()).dt.days,
                         "Frequency":groups["order"].nunique() if order_id is not None else groups.size(),
                         "Monetary":groups["amount"].sum()})
    return result.reset_index(),int(valid.sum()),reference

def cluster_data(df, features, k=3):
    x,scaled,complete = _scaled_features(df,features)
    if len(x)<=k or np.unique(scaled,axis=0).shape[0]<k:
        raise ValueError("Not enough distinct observations for this number of clusters.")
    model=KMeans(n_clusters=k,n_init=10,random_state=SEED)
    labels=model.fit_predict(scaled)
    out=x.copy()
    out["Cluster"]=labels.astype(str)
    sample=min(2000,len(out))
    silhouette=None
    if len(np.unique(labels))>1:
        try:
            silhouette=float(silhouette_score(scaled,labels,sample_size=sample,random_state=SEED))
        except ValueError:
            pass
    profile=out.groupby("Cluster").agg({c:"mean" for c in features})
    profile["Count"]=out.groupby("Cluster").size()
    return out,profile,silhouette,complete

def regression_models(df, target, features, test_fraction=.2):
    y=numeric_frame(df,[target])[target]
    x=numeric_frame(df,features).loc[y.notna()]
    y=y.loc[x.index]
    usable = x.notna().any(axis=1)
    x,y=x.loc[usable],y.loc[usable]
    total=len(x)
    if len(x)>MAX_ML_ROWS:
        x=x.sample(MAX_ML_ROWS,random_state=SEED)
        y=y.loc[x.index]
    if len(x)<40 or y.nunique()<2:
        raise ValueError("Need at least 40 usable rows and a varying target.")
    xtr,xte,ytr,yte=train_test_split(x,y,test_size=test_fraction,random_state=SEED)
    # Only inspect the training split when deciding whether a feature is usable.
    active=[c for c in features if xtr[c].notna().any() and xtr[c].nunique(dropna=True)>1]
    if not active:
        raise ValueError("Selected features are empty or constant in the training split.")
    xtr,xte=xtr[active],xte[active]
    models={
        "Linear Regression":make_pipeline(SimpleImputer(strategy="median"),StandardScaler(),LinearRegression()),
        "Random Forest":make_pipeline(SimpleImputer(strategy="median"),RandomForestRegressor(
            n_estimators=100,max_depth=12,min_samples_leaf=2,random_state=SEED,n_jobs=1)),
    }
    baseline=np.repeat(float(ytr.mean()),len(yte))
    scores=[{"Model":"Mean baseline",**errors(yte,baseline),"R²":float(r2_score(yte,baseline))}]
    predictions=pd.DataFrame({"Actual":yte.to_numpy()},index=yte.index)
    for name,model in models.items():
        model.fit(xtr,ytr)
        pred=model.predict(xte)
        predictions[name]=pred
        scores.append({"Model":name,**errors(yte,pred),"R²":float(r2_score(yte,pred))})
    importance=pd.DataFrame({"Feature":active,"Importance":models["Random Forest"][-1].feature_importances_}).sort_values("Importance",ascending=False)
    return pd.DataFrame(scores),predictions,importance,len(xtr),len(xte),total,active
