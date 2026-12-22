"""Business dashboard and optional machine learning pages."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from analysis import parse_dates, group_analysis, trend_analysis
from ml_analysis import numeric_frame
from ml_analysis import (
    business_kpis, detect_column, measure_columns, forecast_data, time_forecast,
    detect_anomalies, rfm_data, cluster_data, regression_models, MAX_ML_ROWS,
)
BLUE, TEAL, ORANGE, RED = "#2563EB","#0D9488","#E59A32","#DB5E78"

def _select(label, choices, default=None, key=None, allow_none=True):
    options=([None] if allow_none else [])+list(choices)
    return st.selectbox(label, options, index=options.index(default) if default in options else 0,
                        format_func=lambda x: "Not mapped" if x is None else str(x),key=key)

def _fmt(x):
    return f"{x:,.2f}" if abs(x)%1 else f"{x:,.0f}"

def _defaults(df, aliases, numeric=False):
    cols=df.select_dtypes(include="number").columns if numeric else df.columns
    return detect_column(cols,aliases)

def business_dashboard(df, show_chart):
    st.subheader("Business performance")
    st.caption("Review the suggested column mappings. Amounts are displayed in the dataset's original units; no currency conversion is performed.")
    nums=df.select_dtypes(include="number").columns.tolist()
    with st.expander("Configure business metrics", expanded=True):
        a,b,c,d=st.columns(4)
        with a:
            revenue=_select("Revenue / sales",nums,_defaults(df,["Sales","Revenue","Total Sales","Sales Amount","Total Revenue","Turnover"],True),"biz_revenue")
        with b:
            profit=_select("Profit",nums,_defaults(df,["Profit","Net Profit","Gross Profit"],True),"biz_profit")
        with c:
            quantity=_select("Quantity",nums,_defaults(df,["Quantity","Units Sold","Units","Qty"],True),"biz_qty")
        with d:
            order=_select("Order identifier",df.columns,_defaults(df,["Order ID","Order Number","Invoice No","Invoice ID","Transaction ID"],False),"biz_order")
    metrics=business_kpis(df,revenue,profit,quantity,order)
    if not metrics:
        st.info("Map at least one business field to show KPI cards.")
        return
    for start in range(0,len(metrics),3):
        columns=st.columns(min(3,len(metrics)-start))
        for col,(label,value) in zip(columns,list(metrics.items())[start:start+3]):
            col.metric(label,f"{value:,.2f}%" if label.endswith("(%)") else _fmt(value))
    st.caption("Profit margin = total profit ÷ total revenue. Unique orders count distinct, non-missing order identifiers; totals exclude missing or infinite numeric values.")
    date_cols=[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    default_date=_defaults(df,["Order Date","Date","Sale Date","Transaction Date"])
    cat_cols=list(df.columns)
    group_default=_defaults(df,["Category","Product Category","Region","Segment","Product"])
    if revenue:
        safe_df=df.copy()
        safe_df[revenue]=numeric_frame(df,[revenue])[revenue]
        left,right=st.columns([1,1])
        with left:
            category=_select("Break down revenue by",cat_cols,group_default,"biz_group",False)
            g=group_analysis(safe_df,category,revenue,"sum").head(12).dropna().sort_values()
            if len(g):
                data=pd.DataFrame({"Category":g.index.astype(str),"Revenue":g.to_numpy()})
                show_chart(px.bar(data,y="Category",x="Revenue",orientation="h",color_discrete_sequence=[BLUE]))
                st.caption("Top revenue groups only.")
        with right:
            date_col=_select("Trend date",date_cols,default_date,"biz_date")
            if date_col:
                s,valid=trend_analysis(safe_df,date_col,revenue,"sum","M")
                if not s.empty:
                    data=pd.DataFrame({"Month":s.index,"Revenue":s.to_numpy()})
                    show_chart(px.line(data,x="Month",y="Revenue",markers=True,color_discrete_sequence=[TEAL]))
                    st.caption(f"{valid:,} rows have parseable dates. Unobserved months are not filled.")
                else:
                    st.info("No parseable dates in the selected column.")
            else:
                st.info("Select a date column to show a monthly trend.")

def ml_workspace(df, show_chart):
    # Reindex to attach predictions and anomaly scores to unambiguous zero-based row positions.
    df=df.reset_index(drop=True)
    measures=measure_columns(df)
    st.subheader("Machine learning lab")
    st.caption("Choose the variables and review the assumptions before training. Only the current filtered dataset is analyzed.")
    task=st.radio("Analysis task", ["Time series forecast","Anomaly detection","Clustering / RFM","Regression comparison"],
                  horizontal=True,key="ml_task")
    if task=="Time series forecast":
        _forecast(df,measures,show_chart)
    elif not measures:
        st.info("No varying numeric columns were detected. Select or prepare numeric input data.")
    elif task=="Anomaly detection":
        _anomaly(df,measures,show_chart)
    elif task=="Clustering / RFM":
        _cluster(df,measures,show_chart)
    else:
        _regression(df,measures,show_chart)

def _forecast(df,measures,show_chart):
    st.markdown("#### Forecast a time series")
    st.write("Compare a last-value baseline with Ridge and Random Forest autoregressive models. Future forecasts use only past target values.")
    dates=[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not dates:
        st.info("Choose a dataset with a date column."); return
    date_default=_defaults(df,["Order Date","Date","Sale Date","Transaction Date"])
    target_default=_defaults(df,["Sales","Revenue","Total Sales"],True)
    with st.form("forecast_form"):
        a,b,c=st.columns(3)
        with a:
            date=_select("Date column",dates,date_default,"fc_date",False)
            target=_select("Numeric target (unmapped = row count)",measures,target_default,"fc_target")
        with b:
            grain=st.selectbox("Calendar interval",["Monthly","Weekly","Daily","Quarterly"])
            lags=st.slider("Past values (lags)",1,6,3)
        with c:
            holdout=st.slider("Holdout periods",2,12,3)
            horizon=st.slider("Future periods",1,12,3)
        fill=st.checkbox("Treat entirely unobserved periods as zero (only if no records truly means zero)")
        model=st.selectbox("Model for future forecast",["Ridge","Random Forest"])
        run=st.form_submit_button("Train & forecast",type="primary")
    if not run:
        st.info("Select the date and target, then run the forecast. Changing inputs requires retraining."); return
    try:
        with st.spinner("Training with chronological holdout..."):
            freq={"Monthly":"M","Weekly":"W","Daily":"D","Quarterly":"Q"}[grain]
            series,valid,gaps=forecast_data(df,date,target,freq,fill)
            scores,validation,future,n_train=time_forecast(series,lags,holdout,horizon,model)
        st.caption(f"Target: {target or 'row count'} (sum). {len(series)} calendar periods; {valid:,} valid-date rows; {gaps} entirely unobserved periods; {n_train} lagged training examples.")
        if len(series) < 24:
            st.warning("Short history: this is exploratory. Error estimates may be unstable and seasonality may not be learned.")
        c1,c2,c3=st.columns(3); row=scores.loc[scores.Model==model].iloc[0]
        c1.metric("Holdout MAE",_fmt(row.MAE)); c2.metric("Holdout RMSE",_fmt(row.RMSE)); c3.metric("Future periods",horizon)
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=series.index.start_time,y=series.values,name="Observed",line={"color":BLUE}))
        fig.add_trace(go.Scatter(x=validation.index.start_time,y=validation.values,name="Holdout prediction",mode="lines+markers",line={"color":ORANGE,"dash":"dash"}))
        future_x=[series.index[-1].start_time]+list(future.index.start_time)
        future_y=[series.iloc[-1]]+list(future.values)
        fig.add_trace(go.Scatter(x=future_x,y=future_y,name="Future forecast",mode="lines+markers",line={"color":TEAL,"dash":"dash"}))
        show_chart(fig,380)
        st.markdown("#### Chronological test results")
        st.dataframe(scores.round(3),hide_index=True,width="stretch")
        pred=pd.DataFrame({"Period":validation.index.astype(str),"Actual":series.iloc[-holdout:].values,"Predicted":validation.values})
        st.dataframe(pred.round(3),hide_index=True,width="stretch")
        st.markdown("#### Future estimates")
        st.dataframe(pd.DataFrame({"Period":future.index.astype(str),"Forecast":future.values}).round(3),hide_index=True,width="stretch")
        st.caption("Holdout predictions are recursive, without seeing the holdout values during fitting. The selected model is then refit on all history for future point estimates. No confidence intervals or causal claims.")
    except ValueError as exc:
        st.warning(str(exc))

def _anomaly(df,measures,show_chart):
    st.markdown("#### Isolation Forest")
    st.write("Flag unusually structured records using the numeric features you choose. Flagged rows are not automatically removed.")
    with st.form("anomaly_form"):
        feature_options=[c for c in measures if c not in {"Row position","Anomaly score","Classification"}]
        features=st.multiselect("Numeric features",feature_options,default=feature_options[:min(4,len(feature_options))],max_selections=12)
        contamination=st.slider("Expected flagged share (%)",1,15,5)
        run=st.form_submit_button("Detect potential anomalies",type="primary")
    if not run: return
    if not features:
        st.info("Select at least one feature."); return
    try:
        with st.spinner("Fitting Isolation Forest..."):
            result,complete=detect_anomalies(df,features,contamination/100)
        flagged=result[result.Classification=="Flagged"]
        a,b,c=st.columns(3)
        a.metric("Records analyzed",f"{len(result):,}")
        b.metric("Potential anomalies",f"{len(flagged):,}")
        c.metric("Flagged share",f"{100*len(flagged)/len(result):.1f}%")
        st.caption(f"{complete:,} rows have complete selected features. Up to {MAX_ML_ROWS:,} are sampled deterministically if needed. IDs are positions in the current filtered view (zero-based).")
        chart=result.sample(min(5000,len(result)),random_state=42)
        if len(features)>1:
            show_chart(px.scatter(chart,x=features[0],y=features[1],color="Classification",
                                  color_discrete_map={"Typical":BLUE,"Flagged":RED},opacity=.66,hover_data=["Anomaly score"]))
        else:
            show_chart(px.scatter(chart,x="Row position",y=features[0],color="Classification",
                                  color_discrete_map={"Typical":BLUE,"Flagged":RED},opacity=.66))
        st.markdown("#### Highest anomaly scores")
        st.dataframe(flagged.head(100).round(4),hide_index=True,width="stretch")
        st.caption("The contamination setting controls the algorithm's expected flagged fraction, not a measured fraud or error rate. Validate flagged records in context.")
    except ValueError as exc:
        st.warning(str(exc))

def _cluster(df,measures,show_chart):
    st.markdown("#### K-Means segmentation")
    mode=st.radio("Segmentation unit",["Dataset rows","Customers (RFM)"],horizontal=True)
    with st.form("cluster_form"):
        if mode=="Customers (RFM)":
            date_cols=[c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
            if not date_cols:
                st.info("RFM requires a date column."); st.form_submit_button("Run",disabled=True); return
            a,b=st.columns(2)
            with a:
                customer=_select("Customer identifier",df.columns,_defaults(df,["Customer ID","Customer Name","Client ID"]),"rfm_customer")
                date=_select("Transaction date",date_cols,_defaults(df,["Order Date","Date","Transaction Date"]),"rfm_date")
            with b:
                amount=_select("Monetary amount",measures,_defaults(df,["Sales","Revenue","Amount"],True),"rfm_amount")
                order=_select("Order identifier (unmapped = row count)",df.columns,_defaults(df,["Order ID","Invoice ID","Invoice No"]),"rfm_order")
            features=["Recency (days)","Frequency","Monetary"]
        else:
            options=[c for c in measures if c!="Cluster"]
            features=st.multiselect("Numeric dimensions",options,default=options[:min(3,len(options))],max_selections=12)
        k=st.slider("Number of clusters",2,8,3)
        run=st.form_submit_button("Fit clusters",type="primary")
    if not run: return
    try:
        if mode=="Customers (RFM)":
            if any(x is None for x in [customer,date,amount]):
                st.info("Map the customer, date and monetary fields."); return
            working,valid,ref=rfm_data(df,customer,date,amount,order)
            st.caption(f"RFM: {valid:,} usable transaction rows; reference date {ref.date()}; frequency = {'unique orders' if order else 'row count'}. Monetary is the sum of the mapped column.")
        else:
            working=df
        if not features:
            st.info("Select at least one numeric dimension."); return
        with st.spinner("Fitting standardized K-Means clusters..."):
            result,profiles,silhouette,complete=cluster_data(working,features,k)
        a,b,c=st.columns(3); a.metric("Observations",f"{len(result):,}"); b.metric("Clusters",len(profiles)); c.metric("Silhouette",f"{silhouette:.3f}" if silhouette is not None else "Unavailable")
        st.caption(f"{complete:,} complete observations; at most {MAX_ML_ROWS:,} fitted. Silhouette uses up to 2,000 observations and ranges from −1 to 1 (higher generally means better separation).")
        plot=result.sample(min(5000,len(result)),random_state=42)
        if len(features)>1:
            fig=px.scatter(plot,x=features[0],y=features[1],color="Cluster",opacity=.66)
        else:
            fig=px.histogram(plot,x=features[0],color="Cluster",barmode="overlay",opacity=.6)
        show_chart(fig)
        st.markdown("#### Cluster profiles — mean in original units")
        st.dataframe(profiles.round(3),width="stretch")
        st.caption("Labels are arbitrary segment IDs, not ground-truth customer categories. The chart shows at most two of the selected dimensions.")
        if mode=="Customers (RFM)":
            result=result.copy();result.insert(0,"Customer",working.loc[result.index,"customer"].to_numpy())
        st.dataframe(result.head(100).round(3),width="stretch",hide_index=True)
    except ValueError as exc:
        st.warning(str(exc))

def _regression(df,measures,show_chart):
    st.markdown("#### Regression model comparison")
    st.write("Train two numeric models and a mean baseline on the same holdout split.")
    if len(measures)<2:
        st.info("At least two varying numeric columns are required."); return
    target_default=_defaults(df,["Profit","Sales","Revenue","Target"],True)
    target=_select("Target to predict",measures,target_default,"reg_target",False)
    feature_opts=[c for c in measures if c!=target]
    with st.form("regression_form"):
        features=st.multiselect("Numeric predictors",feature_opts,default=feature_opts[:min(3,len(feature_opts))],max_selections=15)
        fraction=st.slider("Held-out test share (%)",15,40,20)
        run=st.form_submit_button("Compare models",type="primary")
    st.caption("Random holdout assumes independent observations. Remove identifiers, target-derived variables and information unavailable at prediction time. Use the forecast tool for time-ordered prediction.")
    if not run:return
    if not features:
        st.info("Select one or more predictor columns."); return
    try:
        with st.spinner("Training and evaluating models..."):
            scores,preds,importance,n_train,n_test,total,active=regression_models(df,target,features,fraction/100)
        st.caption(f"Usable observations: {total:,}. Train: {n_train:,}. Held-out test: {n_test:,}. Predictors: {', '.join(active)}. Median imputation fitted only on training rows.")
        st.dataframe(scores.round(4),hide_index=True,width="stretch")
        st.caption("MAE and RMSE are in target units; smaller is better. R² is a relative fit score, not an accuracy percentage, and may be negative on the test set.")
        chart=preds.sample(min(3000,len(preds)),random_state=42)
        fig=px.scatter(chart,x="Actual",y="Random Forest",opacity=.65,color_discrete_sequence=[BLUE])
        lo=min(chart["Actual"].min(),chart["Random Forest"].min())
        hi=max(chart["Actual"].max(),chart["Random Forest"].max())
        fig.add_shape(type="line",x0=lo,y0=lo,x1=hi,y1=hi,line={"dash":"dash","color":"#D97706"})
        show_chart(fig)
        st.markdown("#### Random Forest feature importance")
        show_chart(px.bar(importance.iloc[::-1],x="Importance",y="Feature",orientation="h",color_discrete_sequence=[TEAL]))
        st.caption("Impurity-based training importance. Higher importance does not imply causation; values can favor some feature types.")
        st.markdown("#### Held-out predictions")
        st.dataframe(preds.head(100).round(3),width="stretch")
    except ValueError as exc:
        st.warning(str(exc))
