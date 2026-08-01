import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

st.set_page_config(
    page_title="Food Adulteration Analysis",
    page_icon="🍽",
    layout="wide"
)

# -------------------- CSS --------------------
st.markdown("""
<style>
.main{
    background-color:#f8f9fa;
}
.metric-container{
    background:white;
    padding:15px;
    border-radius:12px;
    box-shadow:0px 0px 8px lightgray;
}
</style>
""", unsafe_allow_html=True)

st.title("🍽 Food Adulteration Data Analysis Dashboard")
st.write("Professional Data Cleaning & Exploratory Data Analysis")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Choose Module",
    [
        "🏠 Dashboard",
        "📂 Dataset",
        "🧹 Data Cleaning",
        "📊 EDA",
        "⚙ Feature Engineering",
        "🤖 Machine Learning",
        "📈 Model Evaluation",
        "📈 Insights",
        "📥 Download"
    ]
)

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV",
    type=["csv"]
)

if uploaded_file is None:
    st.info("Please upload a CSV file from the sidebar.")
    st.stop()

df = pd.read_csv(uploaded_file)

# Create cleaned copy
cleaned_df = df.copy()

# Remove duplicates
cleaned_df.drop_duplicates(inplace=True)

# Fill missing values
for col in cleaned_df.columns:

    if cleaned_df[col].dtype == "object":
        if cleaned_df[col].isnull().sum() > 0:
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].mode()[0])
    else:
        if cleaned_df[col].isnull().sum() > 0:
            cleaned_df[col] = cleaned_df[col].fillna(cleaned_df[col].median())

# ====================================================
# DASHBOARD
# ====================================================
# ====================================================
# PROFESSIONAL DASHBOARD
# ====================================================

if page == "🏠 Dashboard":

    st.markdown("""
    <style>
    .main-title{
        font-size:40px;
        font-weight:bold;
        color:#0F172A;
    }

    .sub-title{
        font-size:18px;
        color:#64748B;
    }

    .card{
        background:linear-gradient(135deg,#2563EB,#1E40AF);
        padding:22px;
        border-radius:15px;
        color:white;
        text-align:center;
        box-shadow:0px 6px 18px rgba(0,0,0,0.25);
        margin-bottom:15px;
    }

    .card h2{
        color:white;
        font-size:34px;
    }

    .card p{
        font-size:17px;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown('<p class="main-title">🍽 Food Adulteration Analytics Dashboard</p>', unsafe_allow_html=True)

    st.markdown('<p class="sub-title">Real-Time Data Cleaning & Exploratory Data Analysis</p>', unsafe_allow_html=True)

    st.markdown("---")

    total_rows = cleaned_df.shape[0]
    total_cols = cleaned_df.shape[1]
    missing = cleaned_df.isnull().sum().sum()
    duplicate = cleaned_df.duplicated().sum()

    c1,c2,c3,c4 = st.columns(4)

    with c1:
        st.markdown(f"""
        <div class="card">
        <h2>{total_rows}</h2>
        <p>Total Records</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown(f"""
        <div class="card">
        <h2>{total_cols}</h2>
        <p>Total Features</p>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown(f"""
        <div class="card">
        <h2>{missing}</h2>
        <p>Missing Values</p>
        </div>
        """, unsafe_allow_html=True)

    with c4:
        st.markdown(f"""
        <div class="card">
        <h2>{duplicate}</h2>
        <p>Duplicates</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    left,right = st.columns([2,1])

    with left:

        st.subheader("📋 Dataset Preview")

        st.dataframe(cleaned_df.head(10),use_container_width=True)

    with right:

        st.subheader("📊 Dataset Summary")

        st.info(f"""
        **Rows :** {total_rows}

        **Columns :** {total_cols}

        **Numeric Columns :** {len(cleaned_df.select_dtypes(include='number').columns)}

        **Categorical Columns :** {len(cleaned_df.select_dtypes(include='object').columns)}

        **Memory Usage :** {round(cleaned_df.memory_usage().sum()/1024,2)} KB
        """)

    st.markdown("---")

    col1,col2 = st.columns(2)

    with col1:

        st.subheader("📈 Missing Values")

        miss = cleaned_df.isnull().sum()

        miss = miss[miss>0]

        if len(miss)==0:

            st.success("No Missing Values Found")

        else:

            fig = px.bar(
                x=miss.index,
                y=miss.values,
                labels={"x":"Columns","y":"Missing"},
                color=miss.values,
                title="Missing Value Analysis"
            )

            st.plotly_chart(fig,use_container_width=True)

    with col2:

        st.subheader("📊 Data Types")

        dtype = cleaned_df.dtypes.astype(str).value_counts()

        fig = px.pie(
            names=dtype.index,
            values=dtype.values,
            hole=0.5,
            title="Column Data Types"
        )

        st.plotly_chart(fig,use_container_width=True)

    st.markdown("---")

    st.subheader("📌 Quick Statistics")

    st.dataframe(cleaned_df.describe(include='all'),use_container_width=True)

# ====================================================
# DATASET
# ====================================================

elif page=="📂 Dataset":

    st.header("Dataset Information")

    st.subheader("Explore Dataset")

    cols_to_show = st.multiselect(
        "Columns to display",
        cleaned_df.columns.tolist(),
        default=cleaned_df.columns.tolist()
    )

    row_limit = st.slider(
        "Number of rows to display",
        min_value=5,
        max_value=max(5, len(cleaned_df)),
        value=min(50, len(cleaned_df))
    )

    st.dataframe(cleaned_df[cols_to_show].head(row_limit), use_container_width=True)

    st.subheader("Shape")

    st.write(cleaned_df.shape)

    st.subheader("Columns")

    st.write(cleaned_df.columns.tolist())

    st.subheader("Data Types")

    st.dataframe(cleaned_df.dtypes.astype(str))

    st.subheader("Missing Values")

    missing=pd.DataFrame({
        "Column":cleaned_df.columns,
        "Missing":cleaned_df.isnull().sum().values
    })

    st.dataframe(missing)

    st.subheader("Unique Values")

    unique=pd.DataFrame({
        "Column":cleaned_df.columns,
        "Unique Values":[cleaned_df[col].nunique() for col in cleaned_df.columns]
    })

    st.dataframe(unique)

# ====================================================
# DATA CLEANING
# ====================================================

elif page=="🧹 Data Cleaning":

    st.header("Data Cleaning")

    st.success("Duplicates Removed Automatically")

    st.success("Missing Values Filled Automatically")

    st.subheader("Remaining Missing Values")

    st.write(cleaned_df.isnull().sum())

    st.subheader("Cleaned Dataset")

    st.dataframe(cleaned_df,use_container_width=True)

    st.subheader("Select Numeric Column for Outlier Detection")

    numeric_cols=cleaned_df.select_dtypes(include=np.number).columns

    if len(numeric_cols)>0:

        column=st.selectbox(
            "Column",
            numeric_cols
        )

        Q1=cleaned_df[column].quantile(0.25)
        Q3=cleaned_df[column].quantile(0.75)

        IQR=Q3-Q1

        lower=Q1-1.5*IQR
        upper=Q3+1.5*IQR

        outliers=cleaned_df[
            (cleaned_df[column]<lower)|
            (cleaned_df[column]>upper)
        ]

        st.write("Outliers Found :",len(outliers))

        st.dataframe(outliers)

# ====================================================
# Remaining sections:
# 1. 📊 EDA
# 2. 📈 Insights
# 3. 📥 Download
# ====================================================
# EDA
# ====================================================

elif page=="📊 EDA":

    st.header("📊 Exploratory Data Analysis")

    numeric_cols = cleaned_df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = cleaned_df.select_dtypes(include="object").columns.tolist()

    if len(numeric_cols)==0:
        st.warning("No numeric columns found.")
    else:

        # --------------------------------------------
        # Graph 1 : Histogram
        # --------------------------------------------

        st.subheader("1️⃣ Histogram")

        hist_col = st.selectbox(
            "Select Numeric Column",
            numeric_cols,
            key="hist"
        )

        fig = px.histogram(
            cleaned_df,
            x=hist_col,
            color_discrete_sequence=["royalblue"],
            title=f"Distribution of {hist_col}"
        )

        st.plotly_chart(fig,use_container_width=True)

        # --------------------------------------------
        # Graph 2 : Box Plot
        # --------------------------------------------

        st.subheader("2️⃣ Box Plot")

        box_col = st.selectbox(
            "Select Column for Box Plot",
            numeric_cols,
            key="box"
        )

        fig = px.box(
            cleaned_df,
            y=box_col,
            color_discrete_sequence=["orange"]
        )

        st.plotly_chart(fig,use_container_width=True)

        # --------------------------------------------
        # Graph 3 : Scatter Plot
        # --------------------------------------------

        st.subheader("3️⃣ Scatter Plot")

        col1,col2 = st.columns(2)

        x_axis = col1.selectbox(
            "X Axis",
            numeric_cols,
            key="x"
        )

        y_axis = col2.selectbox(
            "Y Axis",
            numeric_cols,
            index=1 if len(numeric_cols)>1 else 0,
            key="y"
        )

        fig = px.scatter(
            cleaned_df,
            x=x_axis,
            y=y_axis,
            color=y_axis,
            title=f"{x_axis} vs {y_axis}"
        )

        st.plotly_chart(fig,use_container_width=True)

        # --------------------------------------------
        # Graph 4 : Correlation Heatmap
        # --------------------------------------------

        st.subheader("4️⃣ Correlation Heatmap")

        corr = cleaned_df[numeric_cols].corr()

        fig,ax = plt.subplots(figsize=(10,7))

        sns.heatmap(
            corr,
            annot=True,
            cmap="coolwarm",
            linewidths=0.5,
            ax=ax
        )

        st.pyplot(fig)

    # --------------------------------------------
    # Graph 5 : Count Plot
    # --------------------------------------------

    if len(categorical_cols)>0:

        st.subheader("5️⃣ Count Plot")

        cat = st.selectbox(
            "Select Category",
            categorical_cols
        )

        fig = px.histogram(
            cleaned_df,
            x=cat,
            color=cat,
            title=f"Count of {cat}"
        )

        st.plotly_chart(fig,use_container_width=True)

# ====================================================
# INSIGHTS
# ====================================================

elif page=="📈 Insights":

    st.header("📈 Dataset Insights")

    st.subheader("Statistical Summary")

    st.dataframe(cleaned_df.describe(include="all"))

    st.subheader("Correlation Matrix")

    numeric = cleaned_df.select_dtypes(include=np.number)

    if len(numeric.columns)>1:

        corr = numeric.corr()

        st.dataframe(corr)

    st.subheader("Missing Values")

    missing = pd.DataFrame({

        "Column":cleaned_df.columns,

        "Missing":cleaned_df.isnull().sum(),

        "Percentage":round(
            cleaned_df.isnull().sum()*100/len(cleaned_df),
            2
        )

    })

    st.dataframe(missing)

    st.subheader("Top 10 Rows")

    st.dataframe(cleaned_df.head(10))

    st.subheader("Bottom 10 Rows")

    st.dataframe(cleaned_df.tail(10))
# FEATURE ENGINEERING
# ==========================================================
elif page == "⚙ Feature Engineering":

    st.title("⚙ Feature Engineering & Data Preprocessing")

    st.write("Prepare your dataset for Machine Learning.")

    st.markdown("---")

    st.subheader("Dataset Information")

    col1,col2,col3 = st.columns(3)

    col1.metric("Rows", cleaned_df.shape[0])
    col2.metric("Columns", cleaned_df.shape[1])
    col3.metric("Missing Values", cleaned_df.isnull().sum().sum())

    st.markdown("---")

    # Select Features

    st.subheader("Feature Selection")

    features = st.multiselect(
        "Select Feature Columns",
        cleaned_df.columns,
        default=cleaned_df.columns[:-1]
    )

    target = st.selectbox(
        "Select Target Column",
        cleaned_df.columns
    )

    st.success(f"Selected Target : {target}")

    st.markdown("---")

    # Encoding

    st.subheader("Categorical Encoding")

    object_cols = cleaned_df.select_dtypes(include="object").columns

    if len(object_cols) > 0:

        st.write("Categorical Columns")

        st.write(object_cols.tolist())

        if st.button("Apply Label Encoding"):

            from sklearn.preprocessing import LabelEncoder

            le = LabelEncoder()

            for col in object_cols:

                cleaned_df[col] = le.fit_transform(
                    cleaned_df[col].astype(str)
                )

            st.success("Encoding Completed")

            st.dataframe(cleaned_df.head())

    st.markdown("---")

    # Scaling

    st.subheader("Feature Scaling")

    numeric = cleaned_df.select_dtypes(include="number").columns

    scale = st.checkbox("Apply Standard Scaling")

    if scale:

        from sklearn.preprocessing import StandardScaler

        scaler = StandardScaler()

        cleaned_df[numeric] = scaler.fit_transform(
            cleaned_df[numeric]
        )

        st.success("Scaling Completed")

        st.dataframe(cleaned_df.head())

    st.markdown("---")

    st.subheader("Processed Dataset")

    st.dataframe(cleaned_df)

    csv = cleaned_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Processed Dataset",
        csv,
        "processed_dataset.csv",
        "text/csv"
    )
 # ==========================================================
# MACHINE LEARNING
# ==========================================================

elif page == "🤖 Machine Learning":

    st.title("🤖 Machine Learning Models")

    numeric_cols = cleaned_df.select_dtypes(include="number").columns.tolist()

    target = st.selectbox(
        "Select Target Column",
        cleaned_df.columns
    )

    feature_columns = st.multiselect(
        "Select Feature Columns",
        [c for c in cleaned_df.columns if c != target],
        default=[c for c in cleaned_df.columns if c != target]
    )

    algorithm = st.selectbox(
        "Choose Algorithm",
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ]
    )

    test_size = st.slider(
        "Test Size",
        0.1,
        0.4,
        0.2
    )

    if st.button("Train Model"):

        if len(feature_columns) == 0:

            st.warning("Please select at least one feature column.")

        else:

            df_ml = cleaned_df.copy()

            # Encode categorical columns (keep the fitted encoders so manual
            # inputs can be encoded the same way at prediction time)
            from sklearn.preprocessing import LabelEncoder

            encoders = {}

            for col in df_ml.select_dtypes(include="object").columns:

                col_encoder = LabelEncoder()

                df_ml[col] = col_encoder.fit_transform(df_ml[col].astype(str))

                encoders[col] = col_encoder

            X = df_ml[feature_columns]
            y = df_ml[target]

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=test_size,
                random_state=42
            )

            if algorithm == "Logistic Regression":

                model = LogisticRegression(max_iter=1000)

            elif algorithm == "Decision Tree":

                model = DecisionTreeClassifier(random_state=42)

            else:

                model = RandomForestClassifier(
                    random_state=42
                )

            model.fit(X_train, y_train)

            prediction = model.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                prediction
            )

            st.success(f"Accuracy : {accuracy*100:.2f}%")

            st.subheader("Confusion Matrix")

            cm = confusion_matrix(
                y_test,
                prediction
            )

            fig,ax = plt.subplots(figsize=(6,5))

            sns.heatmap(
                cm,
                annot=True,
                fmt="d",
                cmap="Blues",
                ax=ax
            )

            st.pyplot(fig)

            st.subheader("Classification Report")

            st.text(
                classification_report(
                    y_test,
                    prediction
                )
            )

            if algorithm == "Random Forest":

                st.subheader("Feature Importance")

                importance = pd.DataFrame({

                    "Feature":feature_columns,

                    "Importance":model.feature_importances_

                })

                importance = importance.sort_values(
                    by="Importance",
                    ascending=False
                )

                fig = px.bar(

                    importance,

                    x="Importance",

                    y="Feature",

                    orientation="h",

                    color="Importance"

                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            # Save the trained model, its features/target and encoders in
            # session_state so the manual prediction section below keeps
            # working across Streamlit reruns (e.g. when typing new values).
            st.session_state["ml_model"] = model
            st.session_state["ml_features"] = feature_columns
            st.session_state["ml_target"] = target
            st.session_state["ml_encoders"] = encoders
            st.session_state["ml_algorithm"] = algorithm

    # ------------------------------------------------------------
    # MANUAL DATA ENTRY + PREDICTION
    # ------------------------------------------------------------

    st.markdown("---")

    st.subheader("🔮 Predict on Manually Entered Data")

    if "ml_model" not in st.session_state:

        st.info("Train a model above first, then enter your own values here to get a prediction.")

    else:

        trained_model = st.session_state["ml_model"]
        trained_features = st.session_state["ml_features"]
        trained_target = st.session_state["ml_target"]
        trained_encoders = st.session_state["ml_encoders"]

        st.caption(f"Using the last trained **{st.session_state['ml_algorithm']}** model "
                   f"(target: **{trained_target}**).")

        manual_input = {}

        input_cols = st.columns(2)

        for i, col in enumerate(trained_features):

            with input_cols[i % 2]:

                if col in trained_encoders:

                    options = trained_encoders[col].classes_.tolist()

                    manual_input[col] = st.selectbox(
                        col,
                        options,
                        key=f"manual_{col}"
                    )

                else:

                    col_series = pd.to_numeric(cleaned_df[col], errors="coerce")

                    default_value = float(col_series.mean()) if not np.isnan(col_series.mean()) else 0.0

                    manual_input[col] = st.number_input(
                        col,
                        value=default_value,
                        key=f"manual_{col}"
                    )

        st.markdown("###")

        try:

            input_df = pd.DataFrame([manual_input])

            for col in trained_features:

                if col in trained_encoders:

                    input_df[col] = trained_encoders[col].transform(
                        input_df[col].astype(str)
                    )

            input_df = input_df[trained_features].apply(pd.to_numeric)

            pred_value = trained_model.predict(input_df)[0]

            if trained_target in trained_encoders:

                pred_label = trained_encoders[trained_target].inverse_transform(
                    [pred_value]
                )[0]

            else:

                pred_label = pred_value

            st.success(f"### Predicted {trained_target} : {pred_label}")

            if hasattr(trained_model, "predict_proba"):

                proba = trained_model.predict_proba(input_df)[0]

                classes = trained_model.classes_

                if trained_target in trained_encoders:

                    classes = trained_encoders[trained_target].inverse_transform(classes)

                proba_df = pd.DataFrame({
                    "Class": classes,
                    "Probability": proba
                }).sort_values("Probability", ascending=False)

                st.dataframe(proba_df, use_container_width=True)

        except Exception as e:

            st.error(f"Prediction failed: {e}")
# ==========================================================
# MODEL EVALUATION
# ==========================================================

elif page == "📈 Model Evaluation":

    st.title("📈 Model Evaluation Dashboard")

    st.write("Evaluate the performance of trained Machine Learning models.")

    numeric_cols = cleaned_df.select_dtypes(include="number").columns.tolist()

    target = st.selectbox(
        "Select Target Column",
        cleaned_df.columns,
        key="eval_target"
    )

    feature_columns = st.multiselect(
        "Select Feature Columns",
        [c for c in cleaned_df.columns if c != target],
        default=[c for c in cleaned_df.columns if c != target],
        key="eval_features"
    )

    algorithm = st.selectbox(
        "Choose Model",
        [
            "Logistic Regression",
            "Decision Tree",
            "Random Forest"
        ],
        key="eval_model"
    )

    if st.button("Evaluate Model"):

        if len(feature_columns) == 0:

            st.warning("Please select at least one feature column.")

            st.stop()

        from sklearn.preprocessing import LabelEncoder

        df_model = cleaned_df.copy()

        encoder_map = {}

        for col in df_model.select_dtypes(include="object").columns:

            col_encoder = LabelEncoder()

            df_model[col] = col_encoder.fit_transform(
                df_model[col].astype(str)
            )

            encoder_map[col] = col_encoder

        X = df_model[feature_columns]

        y = df_model[target]

        X_train,X_test,y_train,y_test = train_test_split(

            X,

            y,

            test_size=0.2,

            random_state=42

        )

        if algorithm=="Logistic Regression":

            model = LogisticRegression(max_iter=1000)

        elif algorithm=="Decision Tree":

            model = DecisionTreeClassifier(random_state=42)

        else:

            model = RandomForestClassifier(random_state=42)

        model.fit(X_train,y_train)

        pred = model.predict(X_test)

        accuracy = accuracy_score(y_test,pred)

        precision = precision_score(
            y_test,
            pred,
            average="weighted",
            zero_division=0
        )

        recall = recall_score(
            y_test,
            pred,
            average="weighted",
            zero_division=0
        )

        f1 = f1_score(
            y_test,
            pred,
            average="weighted",
            zero_division=0
        )

        st.markdown("---")

        c1,c2,c3,c4 = st.columns(4)

        c1.metric("Accuracy",f"{accuracy*100:.2f}%")
        c2.metric("Precision",f"{precision*100:.2f}%")
        c3.metric("Recall",f"{recall*100:.2f}%")
        c4.metric("F1 Score",f"{f1*100:.2f}%")

        st.markdown("---")

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(y_test,pred)

        fig,ax = plt.subplots(figsize=(6,5))

        sns.heatmap(

            cm,

            annot=True,

            fmt="d",

            cmap="Greens",

            ax=ax

        )

        st.pyplot(fig)

        st.subheader("Classification Report")

        st.text(classification_report(y_test,pred))

        if algorithm=="Random Forest":

            st.subheader("Feature Importance")

            importance = pd.DataFrame({

                "Feature":feature_columns,

                "Importance":model.feature_importances_

            })

            importance = importance.sort_values(

                by="Importance",

                ascending=False

            )

            fig = px.bar(

                importance,

                x="Importance",

                y="Feature",

                orientation="h",

                color="Importance"

            )

            st.plotly_chart(fig,use_container_width=True)

        # Save this model separately from the Machine Learning page's
        # model, so both pages can hold their own trained model at once.
        st.session_state["eval_trained_model"] = model
        st.session_state["eval_model_features"] = feature_columns
        st.session_state["eval_model_target"] = target
        st.session_state["eval_model_encoders"] = encoder_map
        st.session_state["eval_model_algorithm"] = algorithm

    # ------------------------------------------------------------
    # MANUAL DATA ENTRY + PREDICTION
    # ------------------------------------------------------------

    st.markdown("---")

    st.subheader("🔮 Predict on Manually Entered Data")

    if "eval_trained_model" not in st.session_state:

        st.info("Click 'Evaluate Model' above first, then enter your own values here to get a prediction.")

    else:

        eval_trained_model = st.session_state["eval_trained_model"]
        eval_trained_features = st.session_state["eval_model_features"]
        eval_trained_target = st.session_state["eval_model_target"]
        eval_trained_encoders = st.session_state["eval_model_encoders"]

        st.caption(f"Using the last evaluated **{st.session_state['eval_model_algorithm']}** model "
                   f"(target: **{eval_trained_target}**).")

        eval_manual_input = {}

        eval_input_cols = st.columns(2)

        for i, col in enumerate(eval_trained_features):

            with eval_input_cols[i % 2]:

                if col in eval_trained_encoders:

                    options = eval_trained_encoders[col].classes_.tolist()

                    eval_manual_input[col] = st.selectbox(
                        col,
                        options,
                        key=f"eval_manual_{col}"
                    )

                else:

                    col_series = pd.to_numeric(cleaned_df[col], errors="coerce")

                    default_value = float(col_series.mean()) if not np.isnan(col_series.mean()) else 0.0

                    eval_manual_input[col] = st.number_input(
                        col,
                        value=default_value,
                        key=f"eval_manual_{col}"
                    )

        st.markdown("###")

        try:

            eval_input_df = pd.DataFrame([eval_manual_input])

            for col in eval_trained_features:

                if col in eval_trained_encoders:

                    eval_input_df[col] = eval_trained_encoders[col].transform(
                        eval_input_df[col].astype(str)
                    )

            eval_input_df = eval_input_df[eval_trained_features].apply(pd.to_numeric)

            eval_pred_value = eval_trained_model.predict(eval_input_df)[0]

            if eval_trained_target in eval_trained_encoders:

                eval_pred_label = eval_trained_encoders[eval_trained_target].inverse_transform(
                    [eval_pred_value]
                )[0]

            else:

                eval_pred_label = eval_pred_value

            st.success(f"### Predicted {eval_trained_target} : {eval_pred_label}")

            if hasattr(eval_trained_model, "predict_proba"):

                eval_proba = eval_trained_model.predict_proba(eval_input_df)[0]

                eval_classes = eval_trained_model.classes_

                if eval_trained_target in eval_trained_encoders:

                    eval_classes = eval_trained_encoders[eval_trained_target].inverse_transform(eval_classes)

                eval_proba_df = pd.DataFrame({
                    "Class": eval_classes,
                    "Probability": eval_proba
                }).sort_values("Probability", ascending=False)

                st.dataframe(eval_proba_df, use_container_width=True)

        except Exception as e:

            st.error(f"Prediction failed: {e}")
# ====================================================
# DOWNLOAD
# ====================================================

elif page=="📥 Download":

    st.header("Download Cleaned Dataset")

    csv = cleaned_df.to_csv(index=False).encode("utf-8")

    st.download_button(

        label="📥 Download CSV",

        data=csv,

        file_name="cleaned_food_data.csv",

        mime="text/csv"

    )

    st.success("Dataset Ready for Download")

st.sidebar.markdown("---")
st.sidebar.info("Food Adulteration Data Analysis Dashboard")
# ====================================================
# ==========================================================

# ADVANCED ANALYTICS
# ====================================================

st.sidebar.markdown("---")
st.sidebar.subheader("Quick Analytics")

if st.sidebar.checkbox("Show Dataset Information"):

    st.sidebar.write("Rows :", cleaned_df.shape[0])
    st.sidebar.write("Columns :", cleaned_df.shape[1])

    st.sidebar.write(
        "Missing Values :",
        int(cleaned_df.isnull().sum().sum())
    )

    st.sidebar.write(
        "Duplicates :",
        int(cleaned_df.duplicated().sum())
    )


# ============================================
# Search Columns
# ============================================

st.sidebar.markdown("---")

search = st.sidebar.text_input("Search Column")

if search:

    cols = [c for c in cleaned_df.columns if search.lower() in c.lower()]

    if len(cols)>0:
        st.sidebar.success(cols)
    else:
        st.sidebar.error("Column Not Found")


# ============================================
# Dataset Profile
# ============================================


# ============================================
# Footer
# ============================================

st.markdown("---")

st.markdown(
"""
<center>

## 🍽 Food Adulteration Data Analysis Dashboard

Developed using **Python | Streamlit | Pandas | Plotly**

© 2026

</center>
""",
unsafe_allow_html=True
)
# ==========================================================
# FEATURE ENGINEERING
# ==========================================================
