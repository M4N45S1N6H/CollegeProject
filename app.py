import streamlit as st
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Set page configuration
st.set_page_config(
    page_title="Breast Cancer Prediction",
    page_icon="🧬",
    layout="wide"
)

# Title and description
st.title("🧬 Breast Cancer Classification App")
st.markdown("""
This app predicts whether a breast cancer tumor is **benign** or **malignant** using a Machine Learning model.
""")

# Load and train model (cached to avoid retraining)
@st.cache_resource
def load_model():
    # Load dataset
    cancer_dataset = load_breast_cancer()
    
    # Create DataFrame
    data_frame = pd.DataFrame(cancer_dataset.data, columns=cancer_dataset.feature_names)
    data_frame['Label'] = cancer_dataset.target
    
    # Prepare features and target
    X = data_frame.drop(columns='Label', axis=1)
    Y = data_frame['Label']
    
    # Split data
    X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=2)
    
    # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, Y_train)
    
    # Calculate accuracy
    train_accuracy = accuracy_score(Y_train, model.predict(X_train))
    test_accuracy = accuracy_score(Y_test, model.predict(X_test))
    
    return model, cancer_dataset.feature_names, train_accuracy, test_accuracy

# Load the model
model, feature_names, train_acc, test_acc = load_model()

# Display model info in sidebar
st.sidebar.header("Model Information")
st.sidebar.metric("Training Accuracy", f"{train_acc:.2%}")
st.sidebar.metric("Test Accuracy", f"{test_acc:.2%}")
st.sidebar.markdown("---")
st.sidebar.info("""
**Legend:**
- **Benign**: Non-cancerous tumor (Label: 1)
- **Malignant**: Cancerous tumor (Label: 0)
""")

# Main input section
st.header("🔍 Make a Prediction")

# Option 1: Text area for bulk input
st.subheader("Option 1: Paste All Values at Once")
st.markdown("Enter 30 comma-separated values in the correct order:")

# Show feature names for reference
with st.expander("📋 Click to see the 30 feature names (in order)"):
    st.write("The 30 features you need to provide (in this exact order):")
    for i, feature in enumerate(feature_names, 1):
        st.write(f"{i:2d}. {feature}")

user_input = st.text_area(
    "Paste 30 comma-separated values below:",
    height=120,
    placeholder="Example: 17.99,10.38,122.8,1001.0,0.1184,0.2776,0.3001,0.1471,0.2419,0.07871,1.095,0.9053,8.589,153.4,0.006399,0.04904,0.05373,0.01587,0.03003,0.006193,25.38,17.33,184.6,2019.0,0.1622,0.6656,0.7119,0.2654,0.4601,0.1189",
    help="Copy and paste all 30 feature values separated by commas"
)

# Option 2: Individual inputs for each feature
st.subheader("Option 2: Enter Features Individually")
st.write("Or enter each feature value manually:")

# Create columns for better layout
col1, col2, col3 = st.columns(3)

input_data_manual = []
feature_groups = [
    feature_names[:10],   # First 10 features
    feature_names[10:20], # Next 10 features  
    feature_names[20:]    # Last 10 features
]

for col_idx, (col, features) in enumerate(zip([col1, col2, col3], feature_groups)):
    with col:
        for feature in features:
            # Get reasonable default values based on feature type
            if "radius" in feature or "perimeter" in feature or "area" in feature:
                default_val = 50.0
                step = 1.0
            elif "texture" in feature:
                default_val = 20.0
                step = 1.0
            else:  # smoothness, compactness, etc.
                default_val = 0.1
                step = 0.01
                
            value = st.number_input(
                f"{feature}:",
                min_value=0.0,
                value=default_val,
                step=step,
                key=f"manual_{feature}"
            )
            input_data_manual.append(value)

# Prediction logic
if st.button("🔮 Predict Diagnosis", type="primary"):
    # Use bulk input if provided, otherwise use manual inputs
    if user_input.strip():
        try:
            input_data = list(map(float, user_input.strip().split(',')))
            if len(input_data) == 30:
                st.success("✅ Bulk input loaded successfully!")
            else:
                st.error(f"❌ Expected 30 values, but got {len(input_data)}. Using manual inputs instead.")
                input_data = input_data_manual
        except ValueError as e:
            st.error(f"❌ Invalid input format! Please check your numbers. Error: {e}")
            input_data = input_data_manual
    else:
        input_data = input_data_manual
        st.info("ℹ️ Using manually entered values.")

    # Make prediction
    if len(input_data) == 30:
        try:
            # Convert to numpy array and reshape
            input_array = np.array(input_data).reshape(1, -1)
            
            # Make prediction
            prediction = model.predict(input_array)[0]
            probability = model.predict_proba(input_array)[0]
            
            # Display results
            st.markdown("---")
            st.header("📊 Prediction Results")
            
            if prediction == 0:
                st.error(f"## 🚨 Malignant Tumor")
                st.write(f"**Probability of Malignant**: {probability[0]:.2%}")
                st.write(f"**Probability of Benign**: {probability[1]:.2%}")
                st.warning("""
                **This indicates a potentially cancerous tumor.** 
                
                Please consult with a healthcare professional for proper diagnosis and treatment.
                This prediction is for educational purposes only.
                """)
            else:
                st.success(f"## ✅ Benign Tumor")
                st.write(f"**Probability of Benign**: {probability[1]:.2%}")
                st.write(f"**Probability of Malignant**: {probability[0]:.2%}")
                st.info("""
                **This indicates a non-cancerous tumor.**
                
                However, regular medical checkups are still recommended.
                This prediction is for educational purposes only.
                """)
            
            # Show confidence level
            confidence = max(probability)
            st.metric("Model Confidence", f"{confidence:.2%}")
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {str(e)}")
    else:
        st.error("❌ Please provide exactly 30 feature values.")

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p><em>This app uses a Random Forest Classifier trained on the Breast Cancer Wisconsin dataset.</em></p>
    <p><em>For educational purposes only. Always consult healthcare professionals for medical diagnoses.</em></p>
</div>
""", unsafe_allow_html=True)