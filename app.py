import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import os
from sklearn.metrics import confusion_matrix, classification_report
from ml_models import BankMarketingClassifier

# Page configuration
st.set_page_config(
    page_title="Bank Marketing Classification",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem;
        border-radius: 10px;
        color: white;
        margin: 0.5rem 0;
    }
    .success-box {
        background-color: #d4edda;
        border: 1px solid #c3e6cb;
        color: #155724;
        padding: 1rem;
        border-radius: 5px;
        margin: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">🏦 Bank Marketing Classification</h1>', unsafe_allow_html=True)

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page", [
    "📊 Data Overview",
    "🤖 Model Training",
    "📈 Model Comparison",
    "🔮 Predictions",
    "📋 About"
])

# Initialize session state
if 'classifier' not in st.session_state:
    st.session_state.classifier = None
if 'results_df' not in st.session_state:
    st.session_state.results_df = None
if 'models_trained' not in st.session_state:
    st.session_state.models_trained = False

# Data Overview Page
if page == "📊 Data Overview":
    st.header("Dataset Overview")
    
    # Load data
    @st.cache_data
    def load_data():
        # Read and parse the CSV file manually to handle the unusual quoting
        data_rows = []
        with open('Bank-Data.csv', 'r', encoding='utf-8') as f:
            # Read the first line to get headers
            header_line = f.readline().strip()
            # Remove outer quotes and split by semicolon
            header_line = header_line.strip('"')
            headers = [h.strip('"') for h in header_line.split(';')]
            
            # Read the rest of the data
            for line in f:
                line = line.strip()
                if line:
                    # Remove outer quotes
                    line = line.strip('"')
                    # Split by semicolon
                    row = line.split(';')
                    # Remove quotes from each field
                    row = [field.strip('"') for field in row]
                    data_rows.append(row)
        
        # Create DataFrame
        data = pd.DataFrame(data_rows, columns=headers)
        
        # Clean column names (remove BOM and quotes)
        data.columns = data.columns.str.replace('\ufeff', '').str.replace('"', '').str.strip()
        
        return data
    
    try:
        df = load_data()
        
        # Dataset info
        col1, col2, col3 = st.columns(3)
        col1.metric("Total Records", f"{len(df):,}")
        col2.metric("Total Features", f"{df.shape[1]}")
        col3.metric("Target Variable", "y (Term Deposit Subscription)")
        
        st.subheader("Dataset Preview")
        st.dataframe(df.head(10), use_container_width=True)
        
        # Data statistics
        st.subheader("Data Statistics")
        tab1, tab2, tab3 = st.tabs("Numerical Features", "Categorical Features", "Target Distribution")
        
        with tab1:
            numerical_cols = df.select_dtypes(include=[np.number]).columns
            st.write(df[numerical_cols].describe())
            
        with tab2:
            categorical_cols = df.select_dtypes(include=['object']).columns
            for col in categorical_cols:
                st.write(f"**{col}**:")
                st.write(df[col].value_counts())
                st.write("---")
                
        with tab3:
            fig = px.pie(df, names='y', title='Target Variable Distribution (Term Deposit Subscription)')
            st.plotly_chart(fig, use_container_width=True)
            
        # Correlation heatmap
        st.subheader("Correlation Heatmap (Numerical Features)")
        numerical_df = df.select_dtypes(include=[np.number])
        if len(numerical_df.columns) > 1:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(numerical_df.corr(), annot=True, cmap='coolwarm', center=0, ax=ax)
            st.pyplot(fig)
        else:
            st.info("Not enough numerical features for correlation heatmap")
            
    except FileNotFoundError:
        st.error("Bank-Data.csv file not found. Please ensure the dataset is in the current directory.")

# Model Training Page
elif page == "🤖 Model Training":
    st.header("Train Classification Models")
    
    st.write("""
    This page allows you to train all 5 classification models on the bank marketing dataset.
    The models will be evaluated using the following metrics:
    - Accuracy
    - AUC Score
    - Precision
    - Recall
    - F1 Score
    - Matthews Correlation Coefficient (MCC)
    """)
    
    if st.button("🚀 Train All Models", type="primary"):
        with st.spinner("Training models... This may take a few minutes."):
            try:
                # Initialize classifier
                classifier = BankMarketingClassifier('Bank-Data.csv')
                
                # Load and preprocess data
                with st.expander("Data Preprocessing"):
                    classifier.load_data()
                    classifier.preprocess_data()
                    st.success("Data loaded and preprocessed successfully!")
                
                # Train all models
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                models = [
                    ("Logistic Regression", classifier.train_logistic_regression),
                    ("Decision Tree", classifier.train_decision_tree),
                    ("KNN", classifier.train_knn),
                    ("Naive Bayes", classifier.train_naive_bayes),
                    ("Random Forest", classifier.train_random_forest)
                ]
                
                for i, (model_name, train_func) in enumerate(models):
                    status_text.text(f"Training {model_name}...")
                    train_func()
                    progress_bar.progress((i + 1) / len(models))
                
                status_text.text("Training completed!")
                
                # Save models
                classifier.save_models()
                
                # Store in session state
                st.session_state.classifier = classifier
                st.session_state.results_df = pd.DataFrame(classifier.results).T
                st.session_state.models_trained = True
                
                st.success("All models trained successfully!")
                
            except Exception as e:
                st.error(f"Error during training: {str(e)}")
    
    # Show results if models are trained
    if st.session_state.models_trained and st.session_state.results_df is not None:
        st.subheader("Training Results")
        st.dataframe(st.session_state.results_df.style.format("{:.4f}"), use_container_width=True)
        
        # Save results
        csv = st.session_state.results_df.to_csv()
        st.download_button(
            label="Download Results as CSV",
            data=csv,
            file_name='model_results.csv',
            mime='text/csv'
        )

# Model Comparison Page
elif page == "📈 Model Comparison":
    st.header("Model Performance Comparison")
    
    if not st.session_state.models_trained:
        st.warning("Please train the models first in the Model Training page.")
    else:
        results_df = st.session_state.results_df
        
        # Overall comparison
        st.subheader("Overall Model Comparison")
        
        # Create comparison charts
        metrics = results_df.columns.tolist()
        
        # Radar chart for overall comparison
        fig_radar = go.Figure()
        
        for model in results_df.index:
            fig_radar.add_trace(go.Scatterpolar(
                r=results_df.loc[model].values,
                theta=metrics,
                fill='toself',
                name=model
            ))
        
        fig_radar.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            showlegend=True,
            title="Model Performance Radar Chart"
        )
        
        st.plotly_chart(fig_radar, use_container_width=True)
        
        # Individual metric comparisons
        st.subheader("Metric-wise Comparison")
        
        for metric in metrics:
            fig = px.bar(
                results_df,
                x=results_df.index,
                y=metric,
                title=f"{metric} Comparison",
                color=metric,
                color_continuous_scale='viridis'
            )
            fig.update_layout(xaxis_title="Model", yaxis_title=metric)
            st.plotly_chart(fig, use_container_width=True)
        
        # Best model for each metric
        st.subheader("Best Models by Metric")
        best_models = {}
        for metric in metrics:
            best_model = results_df[metric].idxmax()
            best_value = results_df[metric].max()
            best_models[metric] = (best_model, best_value)
        
        for metric, (model, value) in best_models.items():
            st.markdown(f"**{metric}**: {model} ({value:.4f})")

# Predictions Page
elif page == "🔮 Predictions":
    st.header("Make Predictions")
    
    if not st.session_state.models_trained:
        st.warning("Please train the models first in the Model Training page.")
    else:
        st.write("Select a model and enter client details to predict term deposit subscription.")
        
        # Model selection
        model_options = list(st.session_state.classifier.models.keys())
        selected_model = st.selectbox("Select Model", model_options)
        
        # Prediction mode selection
        prediction_mode = st.radio("Prediction Mode", ["Single Client", "Upload Test Data (CSV)"])
        
        if prediction_mode == "Single Client":
            # Input form
            st.subheader("Client Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                age = st.number_input("Age", min_value=18, max_value=100, value=35)
                job = st.selectbox("Job", ["admin.", "unknown", "unemployed", "management", "housemaid", 
                                           "entrepreneur", "student", "blue-collar", "self-employed", 
                                           "retired", "technician", "services"])
                marital = st.selectbox("Marital Status", ["married", "divorced", "single"])
                education = st.selectbox("Education", ["unknown", "secondary", "primary", "tertiary"])
                default = st.selectbox("Credit in Default", ["no", "yes"])
                balance = st.number_input("Average Yearly Balance (Euros)", value=1000)
                housing = st.selectbox("Housing Loan", ["no", "yes"])
                loan = st.selectbox("Personal Loan", ["no", "yes"])
                
            with col2:
                contact = st.selectbox("Contact Type", ["unknown", "telephone", "cellular"])
                day = st.number_input("Last Contact Day", min_value=1, max_value=31, value=15)
                month = st.selectbox("Last Contact Month", ["jan", "feb", "mar", "apr", "may", "jun", 
                                                            "jul", "aug", "sep", "oct", "nov", "dec"])
                duration = st.number_input("Last Contact Duration (seconds)", min_value=0, value=100)
                campaign = st.number_input("Number of Contacts in Campaign", min_value=1, value=1)
                pdays = st.number_input("Days Since Last Contact (-1 if not contacted)", value=-1)
                previous = st.number_input("Previous Contacts", min_value=0, value=0)
                poutcome = st.selectbox("Previous Campaign Outcome", ["unknown", "other", "failure", "success"])
            
            # Make prediction
            if st.button("Predict", type="primary"):
                try:
                    # Create input dataframe
                    input_data = pd.DataFrame({
                        'age': [age],
                        'job': [job],
                        'marital': [marital],
                        'education': [education],
                        'default': [default],
                        'balance': [balance],
                        'housing': [housing],
                        'loan': [loan],
                        'contact': [contact],
                        'day': [day],
                        'month': [month],
                        'duration': [duration],
                        'campaign': [campaign],
                        'pdays': [pdays],
                        'previous': [previous],
                        'poutcome': [poutcome]
                    })
                    
                    # Preprocess input
                    classifier = st.session_state.classifier
                    
                    # Encode categorical features
                    for col in input_data.select_dtypes(include=['object']).columns:
                        if col in classifier.label_encoders:
                            input_data[col] = classifier.label_encoders[col].transform(input_data[col].astype(str))
                    
                    # Scale numerical features
                    numerical_cols = input_data.select_dtypes(include=['int64', 'float64']).columns
                    input_data[numerical_cols] = classifier.scaler.transform(input_data[numerical_cols])
                    
                    # Make prediction
                    model = classifier.models[selected_model]
                    prediction = model.predict(input_data)[0]
                    probability = model.predict_proba(input_data)[0][1]
                    
                    # Display result
                    st.subheader("Prediction Result")
                    
                    if prediction == 1:
                        st.markdown('<div class="success-box">✅ The client is LIKELY to subscribe to a term deposit</div>', 
                                  unsafe_allow_html=True)
                    else:
                        st.markdown('<div class="success-box">❌ The client is UNLIKELY to subscribe to a term deposit</div>', 
                                  unsafe_allow_html=True)
                    
                    col1, col2 = st.columns(2)
                    col1.metric("Prediction", "Yes" if prediction == 1 else "No")
                    col2.metric("Probability (Yes)", f"{probability:.2%}")
                    
                    # Probability gauge
                    fig = go.Figure(go.Indicator(
                        mode = "gauge+number",
                        value = probability * 100,
                        title = {'text': "Probability of Subscription (%)"},
                        gauge = {
                            'axis': {'range': [0, 100]},
                            'bar': {'color': "darkblue"},
                            'steps': [
                                {'range': [0, 50], 'color': "lightgray"},
                                {'range': [50, 75], 'color': "gray"},
                                {'range': [75, 100], 'color': "lightgreen"}
                            ],
                            'threshold': {
                                'line': {'color': "red", 'width': 4},
                                'thickness': 0.75,
                                'value': 50
                            }
                        }
                    ))
                    
                    st.plotly_chart(fig, use_container_width=True)
                    
                except Exception as e:
                    st.error(f"Error making prediction: {str(e)}")
        
        elif prediction_mode == "Upload Test Data (CSV)":
            st.subheader("Upload Test Data (CSV)")
            st.write("Upload a CSV file with test data to make batch predictions. The CSV should have the same structure as the training data.")
            
            uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
            
            if uploaded_file is not None:
                try:
                    # Read uploaded CSV
                    test_data = pd.read_csv(uploaded_file)
                    
                    st.write("Uploaded Data Preview:")
                    st.dataframe(test_data.head(), use_container_width=True)
                    
                    # Check if target column exists
                    if 'y' in test_data.columns:
                        st.info("Target column 'y' found in the data. Evaluation metrics will be calculated.")
                        has_target = True
                        y_true = test_data['y']
                        test_data = test_data.drop('y', axis=1)
                    else:
                        st.warning("Target column 'y' not found. Only predictions will be made.")
                        has_target = False
                    
                    if st.button("Make Predictions on Test Data", type="primary"):
                        try:
                            classifier = st.session_state.classifier
                            model = classifier.models[selected_model]
                            
                            # Preprocess test data
                            test_data_processed = test_data.copy()
                            
                            # Encode categorical features
                            for col in test_data_processed.select_dtypes(include=['object']).columns:
                                if col in classifier.label_encoders:
                                    test_data_processed[col] = classifier.label_encoders[col].transform(test_data_processed[col].astype(str))
                            
                            # Scale numerical features
                            numerical_cols = test_data_processed.select_dtypes(include=['int64', 'float64']).columns
                            test_data_processed[numerical_cols] = classifier.scaler.transform(test_data_processed[numerical_cols])
                            
                            # Make predictions
                            predictions = model.predict(test_data_processed)
                            probabilities = model.predict_proba(test_data_processed)[:, 1]
                            
                            # Display results
                            st.subheader("Prediction Results")
                            
                            results_df = test_data.copy()
                            results_df['Prediction'] = ['Yes' if pred == 1 else 'No' for pred in predictions]
                            results_df['Probability (Yes)'] = probabilities
                            
                            if has_target:
                                results_df['Actual'] = y_true
                                results_df['Correct'] = results_df['Prediction'] == results_df['Actual']
                            
                            st.dataframe(results_df, use_container_width=True)
                            
                            # Download results
                            csv = results_df.to_csv(index=False)
                            st.download_button(
                                label="Download Prediction Results",
                                data=csv,
                                file_name='prediction_results.csv',
                                mime='text/csv'
                            )
                            
                            # Display evaluation metrics if target is available
                            if has_target:
                                st.subheader("Evaluation Metrics")
                                
                                # Convert actual labels to binary
                                y_true_binary = (y_true == 'yes').astype(int)
                                
                                # Calculate metrics
                                from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
                                
                                accuracy = accuracy_score(y_true_binary, predictions)
                                precision = precision_score(y_true_binary, predictions)
                                recall = recall_score(y_true_binary, predictions)
                                f1 = f1_score(y_true_binary, predictions)
                                
                                try:
                                    auc = roc_auc_score(y_true_binary, probabilities)
                                except:
                                    auc = "N/A"
                                
                                col1, col2, col3, col4, col5 = st.columns(5)
                                col1.metric("Accuracy", f"{accuracy:.4f}")
                                col2.metric("Precision", f"{precision:.4f}")
                                col3.metric("Recall", f"{recall:.4f}")
                                col4.metric("F1 Score", f"{f1:.4f}")
                                col5.metric("AUC", f"{auc}" if auc != "N/A" else auc)
                                
                                # Confusion Matrix
                                st.subheader("Confusion Matrix")
                                cm = confusion_matrix(y_true_binary, predictions)
                                
                                fig, ax = plt.subplots(figsize=(8, 6))
                                sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                                           xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
                                ax.set_xlabel('Predicted')
                                ax.set_ylabel('Actual')
                                ax.set_title('Confusion Matrix')
                                st.pyplot(fig)
                                
                                # Classification Report
                                st.subheader("Classification Report")
                                report = classification_report(y_true_binary, predictions, output_dict=True)
                                report_df = pd.DataFrame(report).transpose()
                                st.dataframe(report_df.style.format("{:.4f}"), use_container_width=True)
                                
                        except Exception as e:
                            st.error(f"Error making predictions: {str(e)}")
                    
                except Exception as e:
                    st.error(f"Error reading CSV file: {str(e)}")

# About Page
elif page == "📋 About":
    st.header("About This Project")
    
    st.markdown("""
    ## Project Overview
    
    This project implements multiple machine learning classification models to predict whether a client will subscribe to a term deposit based on bank marketing data.
    
    ## Models Implemented
    
    1. **Logistic Regression** - Linear classification algorithm
    2. **Decision Tree Classifier** - Tree-based classification
    3. **K-Nearest Neighbors (KNN)** - Instance-based learning
    4. **Naive Bayes Classifier (Gaussian)** - Probabilistic classification
    5. **Random Forest Classifier** - Ensemble learning
    
    ## Evaluation Metrics
    
    All models are evaluated using:
    - Accuracy
    - AUC Score
    - Precision
    - Recall
    - F1 Score
    - Matthews Correlation Coefficient (MCC)
    
    ## Dataset Information
    
    - **Source**: Bank Marketing Dataset
    - **Records**: 45,211
    - **Features**: 16 input variables + 1 target variable
    - **Task**: Binary classification (Yes/No for term deposit subscription)
    
    ## Technology Stack
    
    - **Python** - Programming language
    - **Pandas** - Data manipulation
    - **Scikit-learn** - Machine learning algorithms
    - **Streamlit** - Web application framework
    - **Plotly** - Interactive visualizations
    
    ## How to Use
    
    1. **Data Overview**: Explore the dataset and understand the features
    2. **Model Training**: Train all 5 classification models
    3. **Model Comparison**: Compare model performance using various metrics
    4. **Predictions**: Make predictions on new client data
    
    ## Deployment
    
    This application is deployed on Streamlit Community Cloud for live access.
    
    ---
    
    **Machine Learning Assignment 2 - Bank Marketing Classification**
    """)
    
    st.subheader("Project Structure")
    st.code("""
    .
    ├── Bank-Data.csv              # Dataset file
    ├── ml_models.py              # ML models implementation
    ├── app.py                    # Streamlit web application
    ├── requirements.txt          # Python dependencies
    ├── README.md                # Project documentation
    ├── models/                  # Saved models directory
    └── model_results.csv        # Model comparison results
    """, language='text')

# Footer
st.markdown("---")
st.markdown("Built with ❤️ using Streamlit | Machine Learning Assignment 2")
