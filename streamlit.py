import streamlit as st
import pandas as pd
import time
from datetime import datetime
from PIL import Image
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models 

# --- Configuration & UI Setup ---
st.set_page_config(
    page_title="Chest X-Ray AI Assistant",
    page_icon="🩻",
    layout="wide"
)

# --- File Paths ---
HISTORY_FILE = "patient_history.csv"
LOGO_PATH = "mylogo.png" 
MODEL_PATH = "best_resnet50.pth"

# --- Helper Functions ---

def load_history():
    """Loads patient history from a CSV file."""
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=["Date", "Patient ID", "Prediction", "Confidence", "Notes"])

def save_to_history(patient_id, prediction, confidence, notes):
    """Saves a new record to the CSV file."""
    new_data = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Patient ID": patient_id,
        "Prediction": prediction,
        "Confidence": confidence / 100,  # Save as decimal for the ProgressColumn
        "Notes": notes
    }
    df = load_history()
    df = pd.concat([pd.DataFrame([new_data]), df], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)
    return df

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        model = models.resnet50(weights=None)

        # 🔴 ต้องเหมือนตอน train เป๊ะ
        model.fc = torch.nn.Sequential(
            torch.nn.Dropout(0.3),
            torch.nn.Linear(2048, 4)
        )

        state_dict = torch.load(MODEL_PATH, map_location=device)
        model.load_state_dict(state_dict)

        model.to(device)
        model.eval()
        return model

    except Exception as e:
        st.error(f"Failed to load model from {MODEL_PATH}. Error: {e}")
        return None

    
    try:
        # Load the .pth file
        checkpoint = torch.load(MODEL_PATH, map_location=device)
        
        # Check if we loaded a dictionary (weights) or the full model object
        if isinstance(checkpoint, dict):
            # It's likely a state_dict, so we need to rebuild the architecture
            # Assuming 2 classes (Normal vs Pneumonia). Change num_classes if different.
            model = models.resnet50(weights=None)
            num_ftrs = model.fc.in_features
            model.fc = torch.nn.Linear(num_ftrs, 4) 
            
            # Handle potential key mismatch if model was trained with DataParallel ('module.' prefix)
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # Clean keys if necessary
            new_state_dict = {}
            for k, v in state_dict.items():
                name = k.replace("module.", "") # remove `module.`
                new_state_dict[name] = v
                
            model.load_state_dict(new_state_dict)
        else:
            # It's the full model object
            model = checkpoint
            
        model.eval()
        return model
    except Exception as e:
        st.error(f"Failed to load model from {MODEL_PATH}. Error: {e}")
        return None

def process_image(image):
    """
    Preprocesses the image to match ResNet training requirements.
    """
    # 1. Ensure image is RGB (converts grayscale X-rays to 3 channels)
    image = image.convert('RGB')
    
    # 2. Define Transforms (Resize, Normalize)
    transform_pipeline = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 3. Apply transforms and add batch dimension (1, 3, 224, 224)
    return transform_pipeline(image).unsqueeze(0)

def predict_image(image, model):
    # 🔴 ต้องตรงกับ class_to_idx ตอน train
    CLASS_NAMES = ["Emphysema", "Fibrosis", "Normal", "Pneumonia"]

    device = next(model.parameters()).device
    input_tensor = process_image(image).to(device)

    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = F.softmax(outputs, dim=1)

        confidence, predicted_class = torch.max(probabilities, 1)

    idx = predicted_class.item()
    label = CLASS_NAMES[idx]
    score = confidence.item() * 100

    return label, score

# --- Main App Logic ---

def main():
    # Load model once at startup
    model = load_model()
    if model is None:
        st.warning("⚠️ Model failed to load. Please check the path.")
        st.stop() # Stop execution if model isn't there

    # --- Header Section ---
    col_logo, col_text = st.columns([1, 5])
    with col_logo:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=100)
        else:
            st.title("🏥")
    with col_text:
        st.title("MedView AI Assistant")
        st.markdown("Automated Chest X-Ray Analysis & Patient Record Management")

    # --- Tabs Interface ---
    tab1, tab2 = st.tabs(["🔍 New Analysis", "📋 Patient Records"])

    # --- Tab 1: Analysis ---
    with tab1:
        st.subheader("Run Diagnostic Scan")
        col1, col2 = st.columns([1, 1], gap="large")

        with col1:
            st.markdown("### 1. Patient Info")
            patient_id = st.text_input("Patient ID / Name", placeholder="e.g. PX-99281")
            uploaded_file = st.file_uploader("Upload X-Ray image", type=["jpg", "png", "jpeg"])
            
            if uploaded_file:
                image = Image.open(uploaded_file)
                st.image(image, caption="Uploaded Scan", use_container_width=True)

        with col2:
            st.markdown("### 2. AI Results")
            if uploaded_file and patient_id:
                if st.button("Run AI Analysis", type="primary", use_container_width=True):
                    with st.spinner(f"Analyzing scan for Patient {patient_id}..."):
                        # CALLING THE REAL PREDICTION FUNCTION
                        diagnosis, confidence = predict_image(image, model)
                    
                    st.success("Analysis Complete")
                    m_col1, m_col2 = st.columns(2)
                    m_col1.metric("Prediction", diagnosis)
                    m_col2.metric("Confidence", f"{confidence:.2f}%")
                    
                    st.progress(confidence / 100)
                    
                    # Store results in session state to persist through note-taking
                    st.session_state['current_diagnosis'] = diagnosis
                    st.session_state['current_confidence'] = confidence

                # Show saving options if analysis has been run
                if 'current_diagnosis' in st.session_state:
                    notes = st.text_area("Doctor's Notes", placeholder="Add clinical observations...")
                    if st.button("Save to Patient History"):
                        save_to_history(
                            patient_id, 
                            st.session_state['current_diagnosis'], 
                            st.session_state['current_confidence'], 
                            notes
                        )
                        st.toast("Record saved successfully!", icon="✅")
                        # Clear session state for next patient
                        del st.session_state['current_diagnosis']
                        if 'current_confidence' in st.session_state:
                            del st.session_state['current_confidence']
                        st.rerun()

            elif not uploaded_file:
                st.info("Please upload an X-ray image and provide a Patient ID to begin.")

    # --- Tab 2: Records ---
    with tab2:
        st.subheader("Historical Database")
        df = load_history()
        
        if not df.empty:
            search_term = st.text_input("🔍 Search by Patient ID", "")
            if search_term:
                df = df[df["Patient ID"].astype(str).str.contains(search_term, case=False)]
                
            st.dataframe(
                df, 
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Date": st.column_config.DatetimeColumn("Analysis Date", format="D MMM YYYY, h:mm a"),
                    "Confidence": st.column_config.ProgressColumn("Model Confidence", min_value=0, max_value=1, format="%.2f")
                }
            )
            
            if st.button("Clear All Records"):
                if os.path.exists(HISTORY_FILE):
                    os.remove(HISTORY_FILE)
                    st.rerun()
        else:
            st.info("No records found in the database.")

if __name__ == "__main__":
    main()