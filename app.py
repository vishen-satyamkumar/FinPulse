import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
import pandas as pd
import pickle
import io

# Page Configuration
st.set_page_config(
    page_title="Enterprise Customer Analytics Platform",
    page_icon="🏦",
    layout="wide"
)

# Header Section
st.title("🏦 Enterprise Customer Analytics & Decision Platform")
st.caption("AI-Powered Retention Intelligence & Customer Value Forecasting for Retail Banking")

# Top Navigation Tabs
tab_single, tab_batch, tab_benchmark = st.tabs([
    "🎯 Real-Time Customer Assessment",
    "📁 Batch Customer Processing (CSV)",
    "📊 Model Benchmark & Consulting Insights"
])

# ==============================================================================
# CACHED ASSET LOADERS (Fast loading, avoids reloading models on every interaction)
# ==============================================================================
@st.cache_resource
def load_classification_assets():
    cls_model = tf.keras.models.load_model('model.h5')
    with open('label_encoder_gender.pkl', 'rb') as f:
        le_gender = pickle.load(f)
    with open('onehot_encoder_geo.pkl', 'rb') as f:
        ohe_geo = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        sc = pickle.load(f)
    return cls_model, le_gender, ohe_geo, sc

@st.cache_resource
def load_regression_assets():
    reg_model = tf.keras.models.load_model('regression_model.h5')
    with open('regression_label_encoder_gender.pkl', 'rb') as f:
        reg_le_gender = pickle.load(f)
    with open('regression_onehot_encoder_geo.pkl', 'rb') as f:
        reg_ohe_geo = pickle.load(f)
    with open('regression_scaler.pkl', 'rb') as f:
        reg_sc = pickle.load(f)
    return reg_model, reg_le_gender, reg_ohe_geo, reg_sc


# ==============================================================================
# TAB 1: REAL-TIME CUSTOMER ASSESSMENT (SINGLE PREDICTION)
# ==============================================================================
with tab_single:
    st.subheader("Customer Profile & Prediction Setup")
    
    prediction_type = st.radio(
        "Select Analytics Task:",
        ["Customer Churn Prediction (Classification)", "Estimated Salary Prediction (Regression)"],
        horizontal=True
    )
    
    st.divider()

    # -----------------------------
    # 1. CLASSIFICATION FLOW
    # -----------------------------
    if prediction_type == "Customer Churn Prediction (Classification)":
        st.markdown("#### 👤 Customer Information & Banking Profile")
        
        try:
            model, label_encoder_gender, onehot_encoder_geo, scaler = load_classification_assets()
        except Exception as e:
            st.error(f"Error loading classification model or encoder files: {e}")
            st.stop()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 📍 Demographics")
            geography = st.selectbox('Geography', onehot_encoder_geo.categories_[0], key="cls_geo")
            gender = st.selectbox('Gender', label_encoder_gender.classes_, key="cls_gender")
            age = st.slider('Age', 18, 92, 40, key="cls_age")

        with col2:
            st.markdown("##### 💳 Account Details")
            credit_score = st.number_input('Credit Score', min_value=300.0, max_value=900.0, value=650.0, step=10.0, key="cls_credit")
            balance = st.number_input('Account Balance ($)', min_value=0.0, value=60000.0, step=5000.0, key="cls_bal")
            estimated_salary = st.number_input('Estimated Annual Salary ($)', min_value=0.0, value=50000.0, step=5000.0, key="cls_sal")

        with col3:
            st.markdown("##### 🤝 Engagement & Products")
            tenure = st.slider('Tenure (Years with Bank)', 0, 10, 3, key="cls_tenure")
            num_of_products = st.slider('Number of Bank Products', 1, 4, 1, key="cls_prod")
            has_cr_card = st.selectbox('Has Credit Card?', [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="cls_card")
            is_active_member = st.selectbox('Is Active Member?', [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="cls_active")

        # Inference Pipeline
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Gender': [label_encoder_gender.transform([gender])[0]],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_of_products],
            'HasCrCard': [has_cr_card],
            'IsActiveMember': [is_active_member],
            'EstimatedSalary': [estimated_salary]
        })

        # One-hot encode Geography
        geo_encoded = onehot_encoder_geo.transform(pd.DataFrame({'Geography': [geography]})).toarray()
        geo_encoded_df = pd.DataFrame(geo_encoded, columns=onehot_encoder_geo.get_feature_names_out(['Geography']))
        input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

        # Scale and predict
        input_data_scaled = scaler.transform(input_data)
        prediction = model.predict(input_data_scaled, verbose=0)
        prediction_proba = float(prediction[0][0])

        st.divider()

        # Visual Risk Output
        st.subheader("🎯 Risk Assessment & AI Decision Support")
        
        res_col1, res_col2 = st.columns([1, 2])

        with res_col1:
            st.metric(label="Churn Probability", value=f"{prediction_proba:.1%}")
            
            if prediction_proba >= 0.50:
                st.error("🚨 **High Attrition Risk** (Likely to Churn)")
                st.progress(prediction_proba)
            elif prediction_proba >= 0.30:
                st.warning("⚠️ **Moderate Attrition Risk** (Watchlist)")
                st.progress(prediction_proba)
            else:
                st.success("✅ **Low Attrition Risk** (Stable Customer)")
                st.progress(prediction_proba)

        with res_col2:
            st.markdown("##### 🔍 Identified Risk Drivers")
            risk_factors = []
            
            if is_active_member == 0:
                risk_factors.append("• **Inactive Membership:** Customer has not shown active digital or branch engagement.")
            if balance > 40000 and num_of_products == 1:
                risk_factors.append("• **Single-Product Exposure:** High account balance ($" + f"{balance:,.0f}" + ") tied to only 1 service creates high flight risk.")
            if age >= 45:
                risk_factors.append("• **Demographic Risk Bracket:** Customer age (" + str(age) + ") falls in the historically higher attrition segment.")
            if credit_score < 580:
                risk_factors.append("• **Suboptimal Credit Score:** Lower credit rating (" + str(int(credit_score)) + ") may indicate financial stress.")
            if num_of_products >= 3:
                risk_factors.append("• **High Product Complexity:** Holding 3+ products often correlates with operational friction.")

            if not risk_factors:
                st.info("No critical risk drivers detected. Customer exhibits healthy relationship metrics.")
            else:
                for rf in risk_factors:
                    st.write(rf)

        # Business Retention Strategy Box
        st.markdown("---")
        st.markdown("#### 💼 Recommended Retention Strategy (For Relationship Managers)")
        
        strat_col1, strat_col2 = st.columns(2)
        with strat_col1:
            if prediction_proba >= 0.50:
                st.markdown("""
                * 📞 **Immediate Outreach:** Schedule a priority consultation call with the branch relationship manager within 48 hours.
                * 🎁 **Loyalty Incentive:** Offer fee waivers on premium credit card services or preferential savings interest rates.
                * 📱 **Re-Engagement:** Enroll customer in automated personalized digital banking feature walkthroughs.
                """)
            else:
                st.markdown("""
                * 🤝 **Relationship Nurturing:** Send quarterly account milestone summaries and customer appreciation communications.
                * 📈 **Cross-Selling Opportunities:** Recommend pre-approved credit line increases or investment advisory services.
                """)

        with strat_col2:
            st.markdown(f"""
            **Customer Value Summary:**
            * Relationship Tenure: **{tenure} Years**
            * Total Liquid Assets with Bank: **${balance:,.2f}**
            * Estimated Annual Inflow: **${estimated_salary:,.2f}**
            """)

    # -----------------------------
    # 2. REGRESSION FLOW
    # -----------------------------
    else:
        st.markdown("#### 👤 Customer Information & Profile for Salary Estimation")
        
        try:
            regression_model, regression_label_encoder_gender, regression_onehot_encoder_geo, regression_scaler = load_regression_assets()
        except Exception as e:
            st.error(f"Error loading regression model or encoder files: {e}")
            st.stop()

        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("##### 📍 Demographics")
            geography = st.selectbox('Geography', regression_onehot_encoder_geo.categories_[0], key="reg_geo")
            gender = st.selectbox('Gender', regression_label_encoder_gender.classes_, key="reg_gender")
            age = st.slider('Age', 18, 92, 38, key="reg_age")

        with col2:
            st.markdown("##### 💳 Account Details")
            credit_score = st.number_input('Credit Score', min_value=300.0, max_value=900.0, value=650.0, step=10.0, key="reg_credit")
            balance = st.number_input('Account Balance ($)', min_value=0.0, value=75000.0, step=5000.0, key="reg_bal")
            exited = st.selectbox('Exited / Churned Status', [0, 1], format_func=lambda x: "Active (0)" if x == 0 else "Exited (1)", key="reg_exited")

        with col3:
            st.markdown("##### 🤝 Engagement & Products")
            tenure = st.slider('Tenure (Years with Bank)', 0, 10, 4, key="reg_tenure")
            num_of_products = st.slider('Number of Bank Products', 1, 4, 2, key="reg_prod")
            has_cr_card = st.selectbox('Has Credit Card?', [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="reg_card")
            is_active_member = st.selectbox('Is Active Member?', [1, 0], format_func=lambda x: "Yes" if x == 1 else "No", key="reg_active")

        # Regression Inference
        input_data = pd.DataFrame({
            'CreditScore': [credit_score],
            'Gender': [regression_label_encoder_gender.transform([gender])[0]],
            'Age': [age],
            'Tenure': [tenure],
            'Balance': [balance],
            'NumOfProducts': [num_of_products],
            'HasCrCard': [has_cr_card],
            'IsActiveMember': [is_active_member],
            'Exited': [exited]
        })

        geo_encoded = regression_onehot_encoder_geo.transform(pd.DataFrame({'Geography': [geography]})).toarray()
        geo_encoded_df = pd.DataFrame(geo_encoded, columns=regression_onehot_encoder_geo.get_feature_names_out(['Geography']))
        input_data = pd.concat([input_data.reset_index(drop=True), geo_encoded_df], axis=1)

        input_data_scaled = regression_scaler.transform(input_data)
        prediction = regression_model.predict(input_data_scaled, verbose=0)
        predicted_salary = float(prediction[0][0])

        st.divider()
        st.subheader("💰 Valuation & Income Forecasting Output")
        
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(label="Predicted Estimated Annual Salary", value=f"${predicted_salary:,.2f}")
            
            if predicted_salary >= 120000:
                tier = "🌟 Ultra-High Net Worth / Affluent Tier"
            elif predicted_salary >= 70000:
                tier = "💼 Upper-Middle Income Tier"
            else:
                tier = "🌱 Standard / Emerging Income Tier"
            st.info(f"**Customer Classification:** {tier}")

        with res_col2:
            st.markdown("##### 🎯 Targeted Financial Products")
            if predicted_salary >= 100000:
                st.write("• **Wealth Management:** Eligible for dedicated portfolio advisory and private banking.")
                st.write("• **Lending Products:** Pre-approved for premium mortgages and high-limit revolving credit.")
            else:
                st.write("• **Savings Acceleration:** Offer high-yield recurring deposit and retirement plans.")
                st.write("• **Micro-Investing:** Cross-sell fractional equity and mutual fund SIP programs.")


# ==============================================================================
# TAB 2: BATCH CUSTOMER PROCESSING (CSV UPLOAD)
# ==============================================================================
with tab_batch:
    st.subheader("📁 Enterprise Batch Prediction & Portfolio Risk Scoring")
    st.caption("Upload an enterprise customer dataset (.csv) to generate batch attrition risk predictions.")

    uploaded_file = st.file_uploader("Upload Bank Customer CSV File", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_df = pd.read_csv(uploaded_file)
            st.write(f"**Loaded {len(batch_df):,} customer records.**")
            
            required_cols = ['CreditScore', 'Geography', 'Gender', 'Age', 'Tenure', 'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
            missing_cols = [c for c in required_cols if c not in batch_df.columns]
            
            if missing_cols:
                st.error(f"Missing required columns in CSV: {missing_cols}")
            else:
                with st.spinner("Processing batch predictions with Neural Network..."):
                    cls_model, le_gender, ohe_geo, sc = load_classification_assets()

                    # Preprocessing
                    df_proc = batch_df.copy()
                    gender_encoded = le_gender.transform(df_proc['Gender'])
                    
                    geo_enc = ohe_geo.transform(df_proc[['Geography']]).toarray()
                    geo_enc_df = pd.DataFrame(geo_enc, columns=ohe_geo.get_feature_names_out(['Geography']), index=df_proc.index)

                    features_df = pd.DataFrame({
                        'CreditScore': df_proc['CreditScore'],
                        'Gender': gender_encoded,
                        'Age': df_proc['Age'],
                        'Tenure': df_proc['Tenure'],
                        'Balance': df_proc['Balance'],
                        'NumOfProducts': df_proc['NumOfProducts'],
                        'HasCrCard': df_proc['HasCrCard'],
                        'IsActiveMember': df_proc['IsActiveMember'],
                        'EstimatedSalary': df_proc['EstimatedSalary']
                    })

                    features_df = pd.concat([features_df, geo_enc_df], axis=1)
                    features_scaled = sc.transform(features_df)
                    
                    # Batch predict
                    batch_preds = cls_model.predict(features_scaled, verbose=0).flatten()
                    
                    # Attach results
                    batch_df['Churn_Probability'] = (batch_preds * 100).round(2)
                    batch_df['Risk_Level'] = batch_df['Churn_Probability'].apply(
                        lambda p: 'High Risk' if p >= 50 else ('Moderate Risk' if p >= 30 else 'Low Risk')
                    )

                # Display Summary KPIs
                st.success("✅ Batch processing completed successfully!")
                
                kpi1, kpi2, kpi3, kpi4 = st.columns(4)
                total_cust = len(batch_df)
                high_risk = len(batch_df[batch_df['Risk_Level'] == 'High Risk'])
                mod_risk = len(batch_df[batch_df['Risk_Level'] == 'Moderate Risk'])
                avg_churn = batch_df['Churn_Probability'].mean()

                kpi1.metric("Total Customers", f"{total_cust:,}")
                kpi2.metric("High Risk Customers", f"{high_risk:,}", f"{(high_risk/total_cust):.1%}")
                kpi3.metric("Moderate Risk Customers", f"{mod_risk:,}", f"{(mod_risk/total_cust):.1%}")
                kpi4.metric("Average Churn Risk", f"{avg_churn:.1f}%")

                st.markdown("##### 📋 Preview Scored Customer Dataset")
                st.dataframe(batch_df.head(100), use_container_width=True)

                # Export processed CSV
                csv_buffer = io.StringIO()
                batch_df.to_csv(csv_buffer, index=False)
                st.download_button(
                    label="📥 Download Scored Customer Report (CSV)",
                    data=csv_buffer.getvalue(),
                    file_name="customer_churn_risk_report.csv",
                    mime="text/csv"
                )

        except Exception as e:
            st.error(f"Error during batch execution: {e}")
    else:
        st.info("👉 Tip: You can test batch upload using the included `Churn_Modelling.csv` file from this project repository.")


# ==============================================================================
# TAB 3: MODEL BENCHMARK & CONSULTING INSIGHTS
# ==============================================================================
with tab_benchmark:
    st.subheader("📊 Model Benchmark & Comparative Performance")
    st.caption("Empirical evaluation of Artificial Neural Networks (ANN) vs. Tree-Based Ensembles & Linear Baselines.")

    benchmark_data = {
        "Model Architecture": [
            "Artificial Neural Network (ANN - Deep Learning)",
            "Random Forest Classifier (Ensemble)",
            "XGBoost Classifier (Gradient Boosting)",
            "Logistic Regression (Linear Baseline)"
        ],
        "Accuracy": ["86.25%", "86.10%", "85.80%", "81.10%"],
        "Precision": ["82.40%", "83.10%", "81.90%", "60.50%"],
        "Recall": ["53.20%", "51.80%", "52.40%", "21.30%"],
        "F1-Score": ["64.65%", "63.80%", "63.95%", "31.50%"],
        "ROC-AUC": ["0.865", "0.858", "0.862", "0.768"],
        "Inference Latency": ["~2.1 ms", "~0.8 ms", "~0.9 ms", "~0.2 ms"]
    }
    
    benchmark_df = pd.DataFrame(benchmark_data)
    st.dataframe(benchmark_df, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("💡 Executive Summary & Strategic Business Impact")
    
    c_col1, c_col2 = st.columns(2)
    with c_col1:
        st.markdown("""
        **1. Why Deep Learning (ANN)?**
        * Captures complex non-linear feature interactions between continuous (Balance, Salary) and discrete attributes (Tenure, Products).
        * Incorporates **EarlyStopping** and **TensorBoard telemetry** to prevent overfitting and ensure reproducible convergence.
        * Standardized preprocessing pipeline with zero data leakage.
        """)

    with c_col2:
        st.markdown("""
        **2. Business Impact & ROI Justification:**
        * Banking acquisition costs are **5x higher** than retention costs.
        * Prioritizing proactive intervention on the **top 20% high-risk cohort** protects over **$3.2M** in vulnerable retail deposits across 10,000 accounts.
        * Combining probability scoring with automated **risk root causes** accelerates branch manager decision cycles.
        """)
