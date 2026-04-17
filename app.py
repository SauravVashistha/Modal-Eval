import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score, mean_absolute_error,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB
from datetime import datetime
from io import BytesIO
import warnings
import traceback
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="ML Model Evaluator",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #1e3a8a;
        font-weight: 600;
        border-bottom: 3px solid #3b82f6;
        padding-bottom: 10px;
    }
    h2 {
        color: #1e40af;
        font-weight: 500;
        margin-top: 30px;
    }
    h3 {
        color: #2563eb;
        font-weight: 500;
    }
    [data-testid="stMetricValue"] {
        font-size: 28px;
        font-weight: 600;
        color: #1e3a8a;
    }
    .stAlert {
        border-radius: 5px;
    }
    .stButton>button {
        background-color: #3b82f6;
        color: white;
        font-weight: 500;
        border-radius: 5px;
        border: none;
        padding: 10px 24px;
    }
    .stButton>button:hover {
        background-color: #2563eb;
    }
    .dataframe {
        font-size: 14px;
    }
    .streamlit-expanderHeader {
        font-weight: 500;
        color: #1e40af;
    }
</style>
""", unsafe_allow_html=True)

def safe_label_encode(series):
    """Safely encode categorical data"""
    le = LabelEncoder()
    # Convert to string and handle any issues
    encoded = le.fit_transform(series.astype(str))
    return encoded, le

def prepare_features(X):
    """Prepare features by encoding categorical variables"""
    X_processed = X.copy()
    le_dict = {}
    encoded_features = []
    
    for col in X_processed.columns:
        if X_processed[col].dtype == 'object':
            try:
                X_processed[col], le = safe_label_encode(X_processed[col])
                le_dict[col] = le
                encoded_features.append(col)
            except Exception as e:
                st.warning(f"Could not encode column {col}: {str(e)}")
                X_processed = X_processed.drop(columns=[col])
    
    return X_processed, le_dict, encoded_features

# Title and description
st.title("Machine Learning Model Evaluator")
st.markdown("**Professional ML Model Training and Performance Analysis Platform**")

# Sidebar for configuration
st.sidebar.header("Configuration Panel")

# Home button
if st.sidebar.button("Home", use_container_width=True, type="secondary"):
    if 'uploaded_file' in st.session_state:
        del st.session_state['uploaded_file']
    if 'report_data' in st.session_state:
        del st.session_state['report_data']
    st.rerun()

st.sidebar.markdown("---")

# Homepage content
if 'uploaded_file' not in st.session_state or st.session_state.get('uploaded_file') is None:
    st.markdown("---")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Platform Overview")
        st.markdown("""
        This platform provides a comprehensive solution for rapid machine learning model development, 
        evaluation, and analysis.
        
        ### Key Capabilities
        
        **Automated Model Training**
        - Support for 13+ industry-standard ML algorithms
        - Automatic preprocessing and feature engineering
        - Intelligent train-test splitting
        
        **Comprehensive Performance Analysis**
        - Real-time metric computation
        - Interactive visualization dashboards
        - Overfitting detection and analysis
        
        **Professional Reporting**
        - Automatically generated detailed analysis reports
        - Export-ready documentation
        """)
    
    with col2:
        st.header("Quick Start")
        st.info("""
        **Getting Started**
        
        1. Upload your CSV dataset
        2. Select target variable and features
        3. Choose problem type
        4. Select algorithm
        5. Train and evaluate
        6. Download reports
        """)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("Classification Models")
        st.markdown("""
        - Logistic Regression
        - Decision Tree Classifier
        - Random Forest Classifier
        - Gradient Boosting Classifier
        - Support Vector Machine (SVM)
        - K-Nearest Neighbors
        - Naive Bayes
        """)
    
    with col2:
        st.subheader("Regression Models")
        st.markdown("""
        - Linear Regression
        - Ridge Regression
        - Lasso Regression
        - Decision Tree Regressor
        - Random Forest Regressor
        - Gradient Boosting Regressor
        - Support Vector Regression (SVR)
        - K-Nearest Neighbors
        """)
    
    with col3:
        st.subheader("Visualizations")
        st.markdown("""
        - Confusion Matrix
        - ROC Curves
        - Feature Importance Charts
        - Residual Plots
        - Prediction Distributions
        - Performance Comparisons
        """)
    
    st.markdown("---")
    st.info("**Ready to begin?** Upload your dataset using the configuration panel on the left.")

else:
    st.info("Dataset loaded. Configure your model training parameters in the sidebar.")

# File upload section
st.sidebar.header("Dataset Upload")
uploaded_file = st.sidebar.file_uploader("Upload Dataset (CSV)", type=['csv'])

if uploaded_file is not None:
    st.session_state['uploaded_file'] = uploaded_file

if uploaded_file is not None:
    try:
        # Load data with robust error handling
        df = pd.read_csv(uploaded_file)
        
        st.sidebar.success(f"✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")
        
        # Display dataset preview
        with st.expander("📊 Dataset Preview", expanded=False):
            st.dataframe(df.head(10), use_container_width=True)
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Total Rows", f"{df.shape[0]:,}")
            with col2:
                st.metric("Total Columns", df.shape[1])
            with col3:
                st.metric("Missing Values", df.isnull().sum().sum())
            with col4:
                numeric_cols = df.select_dtypes(include=[np.number]).columns
                st.metric("Numeric Columns", len(numeric_cols))
        
        # Data info
        with st.expander("📋 Column Information", expanded=False):
            col_info = pd.DataFrame({
                'Column': df.columns,
                'Type': df.dtypes.astype(str),
                'Non-Null': df.count().values,
                'Unique': [df[col].nunique() for col in df.columns]
            })
            st.dataframe(col_info, use_container_width=True)
        
        # STEP 1: Select Problem Type FIRST
        st.sidebar.subheader("🎯 Step 1: Select Problem Type")
        problem_type = st.sidebar.radio(
            "What do you want to predict?",
            ["Classification", "Regression"],
            help="Classification: Predict categories (Pass/Fail, A/B/C). Regression: Predict numbers (grades, prices)."
        )
        
        st.sidebar.markdown("---")
        
        # STEP 2: Intelligently suggest compatible targets based on problem type
        st.sidebar.subheader("📊 Step 2: Select Target Variable")
        
        # Analyze columns to find suitable targets
        suitable_targets = []
        target_info = {}
        
        for col in df.columns:
            unique_vals = df[col].nunique()
            is_numeric = pd.api.types.is_numeric_dtype(df[col])
            col_dtype = df[col].dtype
            
            if problem_type == "Classification":
                # For classification: categorical or discrete numeric with few unique values
                if col_dtype == 'object':
                    suitable_targets.append(col)
                    target_info[col] = f"Categorical - {unique_vals} classes"
                elif is_numeric and unique_vals <= 20:
                    suitable_targets.append(col)
                    target_info[col] = f"Discrete - {unique_vals} unique values"
            else:  # Regression
                # For regression: numeric with many unique values
                if is_numeric and unique_vals > 10:
                    suitable_targets.append(col)
                    target_info[col] = f"Numeric - Range: [{df[col].min():.1f}, {df[col].max():.1f}]"
        
        # Show info about suitable targets
        if len(suitable_targets) > 0:
            st.sidebar.success(f"✓ Found {len(suitable_targets)} suitable target(s) for {problem_type}")
            
            # Smart default: prioritize certain column names
            if problem_type == "Classification":
                priority_keywords = ['pass', 'fail', 'category', 'class', 'label', 'target']
            else:
                priority_keywords = ['g3', 'score', 'grade', 'price', 'value', 'target']
            
            # Find best default
            default_target = None
            for keyword in priority_keywords:
                for col in suitable_targets:
                    if keyword in col.lower():
                        default_target = col
                        break
                if default_target:
                    break
            
            if not default_target:
                default_target = suitable_targets[0]
            
            default_idx = suitable_targets.index(default_target)
            
            target_col = st.sidebar.selectbox(
                "Select target column",
                suitable_targets,
                index=default_idx,
                format_func=lambda x: f"{x} ({target_info[x]})",
                help=f"These columns are suitable for {problem_type}"
            )
            
            # Show target info
            unique_values = df[target_col].nunique()
            st.sidebar.info(f"💡 Selected: **{target_col}** - {target_info[target_col]}")
            
        else:
            st.sidebar.error(f"⚠️ No suitable columns found for {problem_type}")
            st.error(f"""
            ### No Suitable Target Columns Found
            
            **Problem Type:** {problem_type}
            
            **Requirements:**
            - **Classification:** Categorical columns or discrete numeric (≤20 unique values)
            - **Regression:** Numeric columns with many unique values (>10)
            
            **Suggestion:** Try changing the problem type or check your dataset.
            """)
            st.stop()
        
        st.sidebar.markdown("---")
        
        # STEP 3: Intelligently suggest features based on target and problem type
        st.sidebar.subheader("📌 Step 3: Select Features")
        
        feature_cols = [col for col in df.columns if col != target_col]
        
        # Smart feature selection based on problem type and target
        if problem_type == "Regression":
            # For regression, exclude other grade columns and classification columns
            exclude_keywords = ['pass', 'fail', 'grade', 'category', 'g1', 'g2', 'g3', 'score']
            # Don't exclude the target itself
            exclude_keywords = [kw for kw in exclude_keywords if kw not in target_col.lower()]
            
            smart_features = []
            for col in feature_cols:
                # Exclude columns that are likely related to the target
                if not any(keyword in col.lower() for keyword in exclude_keywords):
                    smart_features.append(col)
        else:  # Classification
            # For classification, exclude grade columns
            exclude_keywords = ['g1', 'g2', 'g3', 'grade', 'score']
            # Don't exclude if it's part of the target
            exclude_keywords = [kw for kw in exclude_keywords if kw not in target_col.lower()]
            
            smart_features = []
            for col in feature_cols:
                # Exclude columns that might leak information about the target
                if not any(keyword in col.lower() for keyword in exclude_keywords):
                    # Also exclude other classification targets
                    if df[col].nunique() > 20 or pd.api.types.is_numeric_dtype(df[col]) or col == target_col:
                        smart_features.append(col)
            
            # If too restrictive, include all except direct target-related columns
            if len(smart_features) < 5:
                smart_features = [col for col in feature_cols 
                                if target_col not in col and col not in target_col]
        
        # Limit to reasonable number
        default_features = smart_features[:min(15, len(smart_features))]
        
        if len(default_features) == 0:
            default_features = feature_cols[:min(10, len(feature_cols))]
        
        st.sidebar.info(f"💡 Suggested {len(default_features)} features (auto-excluded target-related columns)")
        
        selected_features = st.sidebar.multiselect(
            "Select features for training",
            feature_cols,
            default=default_features,
            help=f"Features to predict {target_col}. Target-related columns are auto-excluded."
        )
        
        if len(selected_features) == 0:
            st.warning("⚠️ Please select at least one feature to continue.")
            st.stop()
        
        # Show selected features summary
        st.sidebar.markdown(f"**Selected:** {len(selected_features)} features")
        
        # Show feature type breakdown
        numeric_selected = [f for f in selected_features if pd.api.types.is_numeric_dtype(df[f])]
        categorical_selected = [f for f in selected_features if f not in numeric_selected]
        st.sidebar.markdown(f"- Numeric: {len(numeric_selected)}")
        st.sidebar.markdown(f"- Categorical: {len(categorical_selected)}")
        
        # Prepare data
        X = df[selected_features].copy()
        y = df[target_col].copy()
        
        # Data preprocessing info
        with st.expander("🔧 Data Preprocessing Steps", expanded=False):
            st.markdown("### Automatic Preprocessing Pipeline:")
            
            # Check for missing values
            missing_in_X = X.isnull().sum().sum()
            missing_in_y = y.isnull().sum()
            
            st.markdown(f"**1. Missing Value Handling:**")
            if missing_in_X > 0 or missing_in_y > 0:
                st.markdown(f"   - Features: {missing_in_X} missing values (will be imputed)")
                st.markdown(f"   - Target: {missing_in_y} missing values (will be removed)")
            else:
                st.markdown("   - ✓ No missing values detected")
            
            # Categorical encoding
            cat_features = X.select_dtypes(include=['object']).columns.tolist()
            st.markdown(f"**2. Categorical Encoding:**")
            if len(cat_features) > 0:
                st.markdown(f"   - {len(cat_features)} categorical features will be label encoded:")
                for feat in cat_features:
                    st.markdown(f"     • {feat} ({X[feat].nunique()} unique values)")
            else:
                st.markdown("   - ✓ All features are numeric")
            
            st.markdown(f"**3. Feature Scaling:**")
            st.markdown("   - Will be applied for distance-based models (SVM, KNN)")
        
        # Remove rows with missing target
        if y.isnull().sum() > 0:
            valid_idx = y.notna()
            X = X[valid_idx]
            y = y[valid_idx]
            st.info(f"ℹ️ Removed {(~valid_idx).sum()} rows with missing target values")
        
        # Handle missing values in features
        numeric_cols = X.select_dtypes(include=[np.number]).columns
        categorical_cols = X.select_dtypes(include=['object']).columns
        
        # Fill numeric missing values with median (more robust than mean)
        if len(numeric_cols) > 0:
            for col in numeric_cols:
                if X[col].isnull().sum() > 0:
                    X[col] = X[col].fillna(X[col].median())
        
        # Fill categorical missing values with mode
        for col in categorical_cols:
            if X[col].isnull().sum() > 0:
                mode_val = X[col].mode()[0] if len(X[col].mode()) > 0 else 'Unknown'
                X[col] = X[col].fillna(mode_val)
        
        # Encode categorical features
        X_processed, le_dict, encoded_features = prepare_features(X)
        
        # Encode target if classification with categorical target
        le_target = None
        if problem_type == "Classification" and y.dtype == 'object':
            y_encoded, le_target = safe_label_encode(y)
            y = pd.Series(y_encoded, index=y.index)
        
        # Configuration
        st.sidebar.subheader("⚙️ Training Configuration")
        test_size = st.sidebar.slider("Test Set Size (%)", 10, 40, 20) / 100
        random_state = st.sidebar.number_input("Random State", 0, 100, 42, help="Set random seed for reproducibility")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X_processed, y, test_size=test_size, random_state=int(random_state), stratify=y if problem_type == "Classification" else None
        )
        
        # Feature scaling
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Show data split info
        st.sidebar.markdown(f"**Train:** {X_train.shape[0]} samples")
        st.sidebar.markdown(f"**Test:** {X_test.shape[0]} samples")
        
        # Model selection
        st.sidebar.markdown("---")
        st.sidebar.subheader("🤖 Model Selection")
        
        if problem_type == "Classification":
            model_options = {
                "Logistic Regression": LogisticRegression(max_iter=1000, random_state=int(random_state)),
                "Decision Tree": DecisionTreeClassifier(random_state=int(random_state)),
                "Random Forest": RandomForestClassifier(n_estimators=100, random_state=int(random_state)),
                "Gradient Boosting": GradientBoostingClassifier(random_state=int(random_state)),
                "SVM": SVC(probability=True, random_state=int(random_state)),
                "K-Nearest Neighbors": KNeighborsClassifier(),
                "Naive Bayes": GaussianNB()
            }
        else:
            model_options = {
                "Linear Regression": LinearRegression(),
                "Ridge Regression": Ridge(random_state=int(random_state)),
                "Lasso Regression": Lasso(random_state=int(random_state)),
                "Decision Tree": DecisionTreeRegressor(random_state=int(random_state)),
                "Random Forest": RandomForestRegressor(n_estimators=100, random_state=int(random_state)),
                "Gradient Boosting": GradientBoostingRegressor(random_state=int(random_state)),
                "SVR": SVR(),
                "K-Nearest Neighbors": KNeighborsRegressor()
            }
        
        selected_model = st.sidebar.selectbox("Select Algorithm", list(model_options.keys()))
        
        # Model description
        with st.sidebar.expander("ℹ️ About this model"):
            if "Regression" in selected_model and "Logistic" not in selected_model:
                st.markdown("Linear model for regression tasks")
            elif "Forest" in selected_model:
                st.markdown("Ensemble of decision trees - robust and accurate")
            elif "Gradient" in selected_model:
                st.markdown("Sequential ensemble - often best performance")
            elif "SVM" in selected_model or "SVR" in selected_model:
                st.markdown("Support Vector Machine - effective in high dimensions")
            elif "KNN" in selected_model or "Neighbors" in selected_model:
                st.markdown("Instance-based learning - simple and intuitive")
            else:
                st.markdown(f"{selected_model} - industry standard algorithm")
        
        # Train button
        if st.sidebar.button("🚀 Train Model", type="primary", use_container_width=True):
            with st.spinner(f"Training {selected_model}..."):
                try:
                    model = model_options[selected_model]
                    
                    # Determine if scaling is needed
                    needs_scaling = selected_model in ["Logistic Regression", "SVM", "SVR", "K-Nearest Neighbors"]
                    
                    # Train model
                    if needs_scaling:
                        model.fit(X_train_scaled, y_train)
                        y_pred = model.predict(X_test_scaled)
                        y_train_pred = model.predict(X_train_scaled)
                    else:
                        model.fit(X_train, y_train)
                        y_pred = model.predict(X_test)
                        y_train_pred = model.predict(X_train)
                    
                    st.success(f"✓ Model trained successfully!")
                    
                    # Display results
                    st.markdown("---")
                    st.header("📊 Performance Metrics")
                    
                    if problem_type == "Classification":
                        # Classification metrics
                        accuracy = accuracy_score(y_test, y_pred)
                        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
                        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
                        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
                        train_accuracy = accuracy_score(y_train, y_train_pred)
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("Accuracy", f"{accuracy:.4f}", f"{accuracy*100:.2f}%")
                        col2.metric("Precision", f"{precision:.4f}", f"{precision*100:.2f}%")
                        col3.metric("Recall", f"{recall:.4f}", f"{recall*100:.2f}%")
                        col4.metric("F1-Score", f"{f1:.4f}", f"{f1*100:.2f}%")
                        
                        # Detailed metric explanations
                        st.markdown("---")
                        st.markdown("### 📖 Understanding Your Results")
                        
                        # Accuracy explanation
                        with st.expander(f"✓ Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%) - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            Out of every 100 predictions, your model correctly predicts the class **{accuracy*100:.1f} times**.
                            
                            **What is Accuracy?**  
                            Accuracy measures the proportion of correct predictions (both positive and negative) out of all predictions made.
                            
                            **Your Result: {accuracy:.4f}**  
                            """)
                            if accuracy > 0.90:
                                st.success(f"**Excellent!** Your model is highly accurate, correctly classifying {accuracy*100:.1f}% of samples.")
                            elif accuracy > 0.80:
                                st.info(f"**Good!** Your model has solid performance, correctly classifying {accuracy*100:.1f}% of samples.")
                            elif accuracy > 0.70:
                                st.warning(f"**Moderate.** Your model is acceptable but has room for improvement ({accuracy*100:.1f}% correct).")
                            else:
                                st.error(f"**Poor.** Your model needs significant improvement (only {accuracy*100:.1f}% correct).")
                            
                            st.markdown(f"""
                            **In Context:**
                            - If you flip a fair coin, you'd get ~50% accuracy
                            - Random guessing for {len(np.unique(y_test))} classes would give ~{100/len(np.unique(y_test)):.1f}% accuracy
                            - Your model achieves {accuracy*100:.1f}%, which is {accuracy*100 - 100/len(np.unique(y_test)):.1f}% better than random!
                            """)
                        
                        # Precision explanation
                        with st.expander(f"🎯 Precision: {precision:.4f} ({precision*100:.1f}%) - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            When your model says "Yes, this is Class X", it's correct **{precision*100:.1f}% of the time**.
                            
                            **What is Precision?**  
                            Precision answers: "Of all the positive predictions I made, how many were actually correct?"  
                            Formula: True Positives / (True Positives + False Positives)
                            
                            **Your Result: {precision:.4f}**  
                            """)
                            if precision > 0.90:
                                st.success(f"**Excellent!** Very few false alarms - when the model predicts positive, it's right {precision*100:.1f}% of the time.")
                            elif precision > 0.75:
                                st.info(f"**Good!** Acceptable level of false alarms - correct {precision*100:.1f}% of the time.")
                            else:
                                st.warning(f"**Needs Improvement.** Many false alarms - only correct {precision*100:.1f}% of the time.")
                            
                            st.markdown("""
                            **When is Precision Important?**
                            - Email spam detection (avoid marking real emails as spam)
                            - Medical diagnosis (avoid false positive diagnoses)
                            - Fraud detection (avoid falsely accusing legitimate transactions)
                            """)
                        
                        # Recall explanation
                        with st.expander(f"🔍 Recall: {recall:.4f} ({recall*100:.1f}%) - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            Of all the actual positive cases, your model successfully catches **{recall*100:.1f}% of them**.
                            
                            **What is Recall?**  
                            Recall answers: "Of all actual positive cases, how many did I find?"  
                            Formula: True Positives / (True Positives + False Negatives)
                            
                            **Your Result: {recall:.4f}**  
                            """)
                            if recall > 0.90:
                                st.success(f"**Excellent!** Very few cases are missed - catches {recall*100:.1f}% of all positive cases.")
                            elif recall > 0.75:
                                st.info(f"**Good!** Acceptable - catches {recall*100:.1f}% of positive cases.")
                            else:
                                st.warning(f"**Needs Improvement.** Missing too many cases - only catches {recall*100:.1f}%.")
                            
                            st.markdown("""
                            **When is Recall Important?**
                            - Cancer detection (don't miss actual cancer cases)
                            - Security threats (catch all potential threats)
                            - Student failure prediction (identify all at-risk students)
                            """)
                        
                        # F1-Score explanation
                        with st.expander(f"⚖️ F1-Score: {f1:.4f} ({f1*100:.1f}%) - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            F1-Score is the **balance** between Precision and Recall. It's like finding the sweet spot between being careful (precision) and being thorough (recall).
                            
                            **What is F1-Score?**  
                            F1-Score is the harmonic mean of Precision and Recall. It's useful when you need balance between both metrics.  
                            Formula: 2 × (Precision × Recall) / (Precision + Recall)
                            
                            **Your Result: {f1:.4f}**  
                            """)
                            if f1 > 0.90:
                                st.success(f"**Excellent!** Great balance between precision and recall ({f1*100:.1f}%).")
                            elif f1 > 0.75:
                                st.info(f"**Good!** Decent balance between precision and recall ({f1*100:.1f}%).")
                            else:
                                st.warning(f"**Needs Improvement.** Either precision or recall (or both) need work ({f1*100:.1f}%).")
                            
                            st.markdown(f"""
                            **Breakdown:**
                            - Your Precision: {precision:.3f} (how often positive predictions are correct)
                            - Your Recall: {recall:.3f} (how many actual positives you catch)
                            - F1-Score: {f1:.3f} (the balanced score)
                            
                            **What does this tell you?**
                            """)
                            if abs(precision - recall) < 0.05:
                                st.markdown("✓ Your precision and recall are well-balanced!")
                            elif precision > recall + 0.1:
                                st.markdown(f"⚠️ Your model is more precise ({precision:.3f}) than sensitive ({recall:.3f}) - it's cautious but misses some cases.")
                            else:
                                st.markdown(f"⚠️ Your model is more sensitive ({recall:.3f}) than precise ({precision:.3f}) - it catches most cases but has false alarms.")
                        
                        # Overfitting check
                        st.markdown("---")
                        st.markdown("### 🔄 Model Generalization Check")
                        overfit_diff = train_accuracy - accuracy
                        
                        col_train, col_test, col_diff = st.columns(3)
                        col_train.metric("Training Accuracy", f"{train_accuracy:.4f}")
                        col_test.metric("Test Accuracy", f"{accuracy:.4f}")
                        col_diff.metric("Difference", f"{overfit_diff:.4f}")
                        
                        if overfit_diff > 0.10:
                            st.error(f"⚠️ **Significant Overfitting Detected**")
                            st.markdown(f"""
                            **Problem:** Your model performs much better on training data ({train_accuracy:.3f}) than test data ({accuracy:.3f}).
                            
                            **What this means:** The model has "memorized" the training data instead of learning general patterns.
                            
                            **Solutions:**
                            - Collect more training data
                            - Use regularization (Ridge, Lasso, or reduce model complexity)
                            - Try ensemble methods (Random Forest, Gradient Boosting)
                            - Remove irrelevant features
                            """)
                        elif overfit_diff > 0.05:
                            st.warning(f"ℹ️ **Slight Overfitting**")
                            st.markdown(f"""
                            **Status:** Training accuracy ({train_accuracy:.3f}) is slightly higher than test accuracy ({accuracy:.3f}).
                            
                            **What this means:** Minor overfitting is present but generally acceptable.
                            
                            **Recommendation:** Monitor performance; consider regularization if this worsens.
                            """)
                        else:
                            st.success(f"✓ **Good Generalization**")
                            st.markdown(f"""
                            **Excellent!** Training ({train_accuracy:.3f}) and test ({accuracy:.3f}) accuracies are similar.
                            
                            **What this means:** Your model has learned general patterns and should perform well on new, unseen data.
                            
                            **This is ideal!** The model is neither overfitting nor underfitting.
                            """)
                        
                        # Visualizations
                        st.markdown("---")
                        tab1, tab2, tab3 = st.tabs(["📊 Confusion Matrix", "📈 ROC Curve", "🔍 Feature Importance"])
                        
                        with tab1:
                            cm = confusion_matrix(y_test, y_pred)
                            fig = px.imshow(cm, 
                                          labels=dict(x="Predicted", y="Actual", color="Count"),
                                          x=[f"Class {i}" for i in range(cm.shape[1])],
                                          y=[f"Class {i}" for i in range(cm.shape[0])],
                                          color_continuous_scale="Blues",
                                          text_auto=True,
                                          title="Confusion Matrix")
                            fig.update_layout(height=500)
                            st.plotly_chart(fig, use_container_width=True)
                            
                            st.markdown("**Interpretation:**")
                            for i in range(cm.shape[0]):
                                correct = cm[i, i]
                                total = cm[i, :].sum()
                                st.markdown(f"- Class {i}: {correct}/{total} correct ({correct/total*100:.1f}%)")
                        
                        with tab2:
                            if len(np.unique(y_test)) == 2 and hasattr(model, "predict_proba"):
                                if needs_scaling:
                                    y_proba = model.predict_proba(X_test_scaled)[:, 1]
                                else:
                                    y_proba = model.predict_proba(X_test)[:, 1]
                                
                                fpr, tpr, _ = roc_curve(y_test, y_proba)
                                roc_auc = auc(fpr, tpr)
                                
                                fig = go.Figure()
                                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode='lines', 
                                                       name=f'ROC curve (AUC = {roc_auc:.3f})',
                                                       line=dict(color='blue', width=2)))
                                fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines',
                                                       name='Random Classifier',
                                                       line=dict(dash='dash', color='red')))
                                fig.update_layout(
                                    title="ROC Curve",
                                    xaxis_title="False Positive Rate",
                                    yaxis_title="True Positive Rate",
                                    height=500,
                                    showlegend=True
                                )
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown(f"**AUC Score: {roc_auc:.4f}**")
                                if roc_auc > 0.9:
                                    st.success("✓ Excellent discrimination ability")
                                elif roc_auc > 0.8:
                                    st.success("✓ Good discrimination ability")
                                elif roc_auc > 0.7:
                                    st.info("ℹ️ Acceptable discrimination ability")
                                else:
                                    st.warning("⚠️ Poor discrimination ability")
                            else:
                                st.info("ℹ️ ROC curve only available for binary classification with probability predictions")
                        
                        with tab3:
                            if hasattr(model, 'feature_importances_'):
                                importance_df = pd.DataFrame({
                                    'Feature': selected_features,
                                    'Importance': model.feature_importances_
                                }).sort_values('Importance', ascending=False).head(15)
                                
                                fig = px.bar(importance_df, x='Importance', y='Feature',
                                           orientation='h', title="Top 15 Feature Importances",
                                           color='Importance', color_continuous_scale='Blues')
                                fig.update_layout(height=500, showlegend=False)
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown("**Top 5 Most Important Features:**")
                                for i, row in importance_df.head(5).iterrows():
                                    st.markdown(f"{i+1}. **{row['Feature']}**: {row['Importance']:.4f}")
                                    
                            elif hasattr(model, 'coef_'):
                                coefs = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
                                importance_df = pd.DataFrame({
                                    'Feature': selected_features,
                                    'Coefficient': coefs
                                }).sort_values('Coefficient', ascending=False).head(15)
                                
                                fig = px.bar(importance_df, x='Coefficient', y='Feature',
                                           orientation='h', title="Top 15 Feature Coefficients (Absolute)",
                                           color='Coefficient', color_continuous_scale='Blues')
                                fig.update_layout(height=500, showlegend=False)
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown("**Top 5 Most Influential Features:**")
                                for i, row in importance_df.head(5).iterrows():
                                    st.markdown(f"{i+1}. **{row['Feature']}**: {row['Coefficient']:.4f}")
                            else:
                                st.info("ℹ️ Feature importance not available for this model type")
                    
                    else:  # Regression
                        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                        mae = mean_absolute_error(y_test, y_pred)
                        r2 = r2_score(y_test, y_pred)
                        train_r2 = r2_score(y_train, y_train_pred)
                        train_rmse = np.sqrt(mean_squared_error(y_train, y_train_pred))
                        
                        col1, col2, col3, col4 = st.columns(4)
                        col1.metric("RMSE", f"{rmse:.4f}", "Lower is better")
                        col2.metric("MAE", f"{mae:.4f}", "Lower is better")
                        col3.metric("R² (Test)", f"{r2:.4f}", f"{r2*100:.1f}%")
                        col4.metric("R² (Train)", f"{train_r2:.4f}", f"{train_r2*100:.1f}%")
                        
                        # Detailed metric explanations for Regression
                        st.markdown("---")
                        st.markdown("### 📖 Understanding Your Results")
                        
                        # Calculate additional context
                        y_range = y_test.max() - y_test.min()
                        rmse_percentage = (rmse / y_range) * 100 if y_range != 0 else 0
                        mae_percentage = (mae / y_range) * 100 if y_range != 0 else 0
                        mape = np.mean(np.abs((y_test - y_pred) / np.where(y_test != 0, y_test, 1))) * 100
                        
                        # RMSE explanation
                        with st.expander(f"📏 RMSE: {rmse:.4f} - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            On average, your predictions are off by approximately **{rmse:.2f} units** from the actual values.
                            
                            **What is RMSE (Root Mean Squared Error)?**  
                            RMSE measures the average magnitude of prediction errors. It penalizes large errors more heavily than small ones.
                            Think of it as the "typical" prediction error, but with extra weight on big mistakes.
                            
                            **Your Result: {rmse:.4f}**  
                            """)
                            
                            st.markdown(f"""
                            **In Context:**
                            - Target values range from {y_test.min():.2f} to {y_test.max():.2f} (range: {y_range:.2f})
                            - Your RMSE of {rmse:.2f} is {rmse_percentage:.1f}% of the target range
                            - Training RMSE: {train_rmse:.4f}
                            """)
                            
                            if rmse_percentage < 5:
                                st.success(f"**Excellent!** Error is only {rmse_percentage:.1f}% of the target range - very accurate predictions!")
                            elif rmse_percentage < 10:
                                st.info(f"**Good!** Error is {rmse_percentage:.1f}% of the target range - solid performance.")
                            elif rmse_percentage < 20:
                                st.warning(f"**Moderate.** Error is {rmse_percentage:.1f}% of the target range - acceptable but improvable.")
                            else:
                                st.error(f"**Poor.** Error is {rmse_percentage:.1f}% of the target range - needs significant improvement.")
                            
                            st.markdown("""
                            **Why RMSE matters:**
                            - Commonly used metric (easy to compare with other models)
                            - Same units as your target variable (easier to interpret)
                            - Heavily penalizes large errors (good if big mistakes are costly)
                            """)
                        
                        # MAE explanation
                        with st.expander(f"📐 MAE: {mae:.4f} - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            The typical (median) prediction error is **{mae:.2f} units**. This is how far off your predictions usually are.
                            
                            **What is MAE (Mean Absolute Error)?**  
                            MAE is the average absolute difference between predictions and actual values.
                            It treats all errors equally (unlike RMSE which penalizes large errors more).
                            
                            **Your Result: {mae:.4f}**  
                            """)
                            
                            st.markdown(f"""
                            **In Context:**
                            - Target values range from {y_test.min():.2f} to {y_test.max():.2f}
                            - Your MAE of {mae:.2f} is {mae_percentage:.1f}% of the target range
                            - Mean target value: {np.mean(y_test):.2f}
                            - Error as % of mean: {(mae/np.mean(y_test)*100):.1f}%
                            """)
                            
                            if mae_percentage < 5:
                                st.success(f"**Excellent!** Typical error is only {mae_percentage:.1f}% of the target range!")
                            elif mae_percentage < 10:
                                st.info(f"**Good!** Typical error is {mae_percentage:.1f}% of the target range.")
                            else:
                                st.warning(f"**Needs Improvement.** Typical error is {mae_percentage:.1f}% of the target range.")
                            
                            st.markdown(f"""
                            **MAE vs RMSE:**
                            - Your RMSE ({rmse:.4f}) vs MAE ({mae:.4f})
                            - Difference: {rmse - mae:.4f}
                            """)
                            
                            if rmse - mae < 0.5:
                                st.markdown("✓ Small difference means errors are consistent (no huge outliers)")
                            else:
                                st.markdown("⚠️ Larger difference suggests some predictions have very large errors")
                        
                        # R² explanation
                        with st.expander(f"📊 R² Score: {r2:.4f} ({r2*100:.1f}%) - What does this mean?"):
                            st.markdown(f"""
                            **Simple Explanation:**  
                            Your model explains **{r2*100:.1f}%** of the variance in the target variable.
                            
                            **What is R² (R-Squared / Coefficient of Determination)?**  
                            R² tells you how much of the variation in the target can be explained by your features.
                            - R² = 1.0 means perfect predictions
                            - R² = 0.0 means the model is no better than predicting the average
                            - R² < 0.0 means the model is worse than predicting the average!
                            
                            **Your Result: {r2:.4f}**  
                            """)
                            
                            if r2 > 0.90:
                                st.success(f"**Excellent!** Your model explains {r2*100:.1f}% of variance - near-perfect predictions!")
                                st.markdown("This means your features are highly predictive of the target.")
                            elif r2 > 0.75:
                                st.success(f"**Good!** Your model explains {r2*100:.1f}% of variance - reliable predictions.")
                                st.markdown("Most of the variation is captured by your model.")
                            elif r2 > 0.50:
                                st.info(f"**Moderate.** Your model explains {r2*100:.1f}% of variance - decent but improvable.")
                                st.markdown("About half the variation is explained. Consider adding more relevant features.")
                            elif r2 > 0:
                                st.warning(f"**Poor.** Your model explains only {r2*100:.1f}% of variance.")
                                st.markdown("The model barely outperforms predicting the average. Major improvements needed.")
                            else:
                                st.error(f"**Very Poor!** Negative R² means your model is worse than predicting the average!")
                                st.markdown("Something is seriously wrong - check your features and model choice.")
                            
                            st.markdown(f"""
                            **What this means practically:**
                            - Unexplained variance: {(1-r2)*100:.1f}%
                            - This {(1-r2)*100:.1f}% could be due to:
                              - Missing important features
                              - Random noise in the data
                              - Non-linear relationships not captured
                              - Measurement errors
                            """)
                        
                        # MAPE explanation (if calculable)
                        if not np.isinf(mape) and mape < 1000:
                            with st.expander(f"📈 MAPE: {mape:.2f}% - What does this mean?"):
                                st.markdown(f"""
                                **Simple Explanation:**  
                                On average, your predictions are off by **{mape:.1f}%** relative to the actual values.
                                
                                **What is MAPE (Mean Absolute Percentage Error)?**  
                                MAPE expresses error as a percentage of the actual values, making it easy to understand.
                                
                                **Your Result: {mape:.2f}%**  
                                """)
                                
                                if mape < 10:
                                    st.success(f"**Excellent!** Average error is only {mape:.1f}% - very accurate!")
                                elif mape < 20:
                                    st.info(f"**Good!** Average error is {mape:.1f}% - acceptable performance.")
                                elif mape < 30:
                                    st.warning(f"**Moderate.** Average error is {mape:.1f}% - could be improved.")
                                else:
                                    st.error(f"**Poor.** Average error is {mape:.1f}% - needs improvement.")
                                
                                st.markdown("""
                                **Example Interpretation:**
                                If predicting a value of 100:
                                """)
                                example_val = 100
                                example_error = example_val * (mape / 100)
                                st.markdown(f"- Predicted value might be between {example_val - example_error:.1f} and {example_val + example_error:.1f}")
                        
                        # Overfitting check with detailed explanation
                        st.markdown("---")
                        st.markdown("### 🔄 Model Generalization Check")
                        
                        r2_diff = train_r2 - r2
                        col_train, col_test, col_diff = st.columns(3)
                        col_train.metric("Training R²", f"{train_r2:.4f}")
                        col_test.metric("Test R²", f"{r2:.4f}")
                        col_diff.metric("Difference", f"{r2_diff:.4f}")
                        
                        if r2_diff > 0.15:
                            st.error(f"⚠️ **Significant Overfitting Detected**")
                            st.markdown(f"""
                            **Problem:** Training R² ({train_r2:.3f}) is much higher than test R² ({r2:.3f}).
                            
                            **What this means:** Your model "memorized" the training data instead of learning patterns that generalize.
                            
                            **Impact:** The model will likely perform poorly on new, unseen data.
                            
                            **Solutions:**
                            1. **Get more data:** More training samples help the model learn general patterns
                            2. **Reduce complexity:** Try simpler models (Linear/Ridge instead of Random Forest)
                            3. **Use regularization:** Ridge or Lasso regression with appropriate alpha
                            4. **Feature selection:** Remove irrelevant or redundant features
                            5. **Cross-validation:** Use k-fold CV to get more reliable estimates
                            """)
                        elif r2_diff > 0.10:
                            st.warning(f"ℹ️ **Slight Overfitting**")
                            st.markdown(f"""
                            **Status:** Training R² ({train_r2:.3f}) is somewhat higher than test R² ({r2:.3f}).
                            
                            **What this means:** Minor overfitting is present but generally acceptable for most applications.
                            
                            **Recommendation:** Monitor this if deploying to production. Consider light regularization.
                            """)
                        else:
                            st.success(f"✓ **Good Generalization**")
                            st.markdown(f"""
                            **Excellent!** Training R² ({train_r2:.3f}) and test R² ({r2:.3f}) are very similar.
                            
                            **What this means:** Your model has learned patterns that generalize well to new data.
                            
                            **This is ideal!** The model should perform consistently on new, unseen data.
                            """)
                        
                        # Overall performance summary
                        st.markdown("---")
                        st.markdown("### 📝 Overall Performance Summary")
                        
                        if r2 > 0.9:
                            st.success(f"**Excellent predictive performance!**")
                        elif r2 > 0.75:
                            st.success(f"**Good predictive performance**")
                        elif r2 > 0.5:
                            st.info(f"**Moderate predictive performance**")
                        else:
                            st.warning(f"**Poor predictive performance - consider feature engineering**")
                        
                        # Visualizations
                        st.markdown("---")
                        tab1, tab2, tab3 = st.tabs(["📊 Predictions vs Actual", "📈 Residuals Plot", "🔍 Feature Importance"])
                        
                        with tab1:
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=y_test, y=y_pred, mode='markers',
                                name='Predictions',
                                marker=dict(size=8, opacity=0.6, color='blue'),
                                text=[f"Actual: {a:.2f}<br>Predicted: {p:.2f}" for a, p in zip(y_test, y_pred)],
                                hovertemplate='%{text}<extra></extra>'
                            ))
                            
                            # Perfect prediction line
                            min_val, max_val = y_test.min(), y_test.max()
                            fig.add_trace(go.Scatter(
                                x=[min_val, max_val],
                                y=[min_val, max_val],
                                mode='lines',
                                name='Perfect Prediction',
                                line=dict(dash='dash', color='red', width=2)
                            ))
                            
                            fig.update_layout(
                                title="Predictions vs Actual Values",
                                xaxis_title="Actual Values",
                                yaxis_title="Predicted Values",
                                height=500,
                                showlegend=True
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            st.markdown("**Interpretation:**")
                            st.markdown(f"- Points closer to the red line indicate better predictions")
                            st.markdown(f"- Average prediction error: {mae:.3f} units")
                        
                        with tab2:
                            residuals = y_test - y_pred
                            
                            fig = go.Figure()
                            fig.add_trace(go.Scatter(
                                x=y_pred, y=residuals, mode='markers',
                                marker=dict(size=8, opacity=0.6, color='blue'),
                                text=[f"Predicted: {p:.2f}<br>Residual: {r:.2f}" for p, r in zip(y_pred, residuals)],
                                hovertemplate='%{text}<extra></extra>'
                            ))
                            fig.add_hline(y=0, line_dash="dash", line_color="red", line_width=2)
                            
                            fig.update_layout(
                                title="Residuals Plot",
                                xaxis_title="Predicted Values",
                                yaxis_title="Residuals (Actual - Predicted)",
                                height=500
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            st.markdown("**Residual Analysis:**")
                            st.markdown(f"- Mean Residual: {np.mean(residuals):.4f} (should be ~0)")
                            st.markdown(f"- Std Dev: {np.std(residuals):.4f}")
                            st.markdown(f"- Min Error: {np.min(residuals):.4f} (underestimation)")
                            st.markdown(f"- Max Error: {np.max(residuals):.4f} (overestimation)")
                        
                        with tab3:
                            if hasattr(model, 'feature_importances_'):
                                importance_df = pd.DataFrame({
                                    'Feature': selected_features,
                                    'Importance': model.feature_importances_
                                }).sort_values('Importance', ascending=False).head(15)
                                
                                fig = px.bar(importance_df, x='Importance', y='Feature',
                                           orientation='h', title="Top 15 Feature Importances",
                                           color='Importance', color_continuous_scale='Viridis')
                                fig.update_layout(height=500, showlegend=False)
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown("**Top 5 Most Important Features:**")
                                for i, row in importance_df.head(5).iterrows():
                                    st.markdown(f"{i+1}. **{row['Feature']}**: {row['Importance']:.4f}")
                                    
                            elif hasattr(model, 'coef_'):
                                coefs = np.abs(model.coef_)
                                importance_df = pd.DataFrame({
                                    'Feature': selected_features,
                                    'Coefficient': coefs
                                }).sort_values('Coefficient', ascending=False).head(15)
                                
                                fig = px.bar(importance_df, x='Coefficient', y='Feature',
                                           orientation='h', title="Top 15 Feature Coefficients (Absolute)",
                                           color='Coefficient', color_continuous_scale='Viridis')
                                fig.update_layout(height=500, showlegend=False)
                                st.plotly_chart(fig, use_container_width=True)
                                
                                st.markdown("**Top 5 Most Influential Features:**")
                                for i, row in importance_df.head(5).iterrows():
                                    st.markdown(f"{i+1}. **{row['Feature']}**: {row['Coefficient']:.4f}")
                            else:
                                st.info("ℹ️ Feature importance not available for this model type")
                    
                    # Summary
                    st.markdown("---")
                    st.header("📝 Summary")
                    
                    summary_col1, summary_col2 = st.columns(2)
                    
                    with summary_col1:
                        st.markdown("### Model Configuration")
                        st.markdown(f"- **Algorithm:** {selected_model}")
                        st.markdown(f"- **Problem Type:** {problem_type}")
                        st.markdown(f"- **Features:** {len(selected_features)}")
                        st.markdown(f"- **Training Samples:** {X_train.shape[0]}")
                        st.markdown(f"- **Test Samples:** {X_test.shape[0]}")
                        st.markdown(f"- **Random State:** {random_state}")
                    
                    with summary_col2:
                        st.markdown("### Key Results")
                        if problem_type == "Classification":
                            st.markdown(f"- **Accuracy:** {accuracy:.4f}")
                            st.markdown(f"- **Precision:** {precision:.4f}")
                            st.markdown(f"- **Recall:** {recall:.4f}")
                            st.markdown(f"- **F1-Score:** {f1:.4f}")
                        else:
                            st.markdown(f"- **R² Score:** {r2:.4f}")
                            st.markdown(f"- **RMSE:** {rmse:.4f}")
                            st.markdown(f"- **MAE:** {mae:.4f}")
                            st.markdown(f"- **Variance Explained:** {r2*100:.1f}%")
                    
                    st.success("✅ Analysis complete! Review the visualizations above for detailed insights.")
                    
                except Exception as e:
                    st.error(f"❌ Error during model training: {str(e)}")
                    with st.expander("Show detailed error trace"):
                        st.code(traceback.format_exc())
        
    except Exception as e:
        st.error(f"❌ Error loading dataset: {str(e)}")
        with st.expander("Show detailed error trace"):
            st.code(traceback.format_exc())
        
        st.markdown("---")
        st.markdown("### 💡 Troubleshooting Tips:")
        st.markdown("""
        1. **Check file format:** Ensure your CSV file is properly formatted
        2. **Check encoding:** Try saving your CSV with UTF-8 encoding
        3. **Check data types:** Verify that columns contain expected data types
        4. **Check for special characters:** Remove any special characters from column names
        """)

st.markdown("---")
st.markdown("*ML Model Evaluator v2.0 - Built with Streamlit*")
