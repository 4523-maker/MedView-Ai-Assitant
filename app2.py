import streamlit as st
import pandas as pd
from datetime import datetime
from PIL import Image
import os
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import torchvision.models as models

# ---------------- CONFIG ----------------
st.set_page_config(
    page_title="Chest X-Ray AI Assistant",
    page_icon="🩻",
    layout="wide"
)

MODEL_PATH = "best_resnet50.pth"
HISTORY_FILE = "patient_history.csv"
LOGO_PATH = "mylogo.png"

CLASS_NAMES = ["Emphysema", "Fibrosis", "Normal", "Pneumonia"]

# ---------------- UTILITIES ----------------
def load_history():
    if os.path.exists(HISTORY_FILE):
        return pd.read_csv(HISTORY_FILE)
    return pd.DataFrame(columns=["Date", "Patient ID", "Prediction", "Confidence", "Notes"])


def save_to_history(patient_id, prediction, confidence, notes):
    df = load_history()
    new_row = {
        "Date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "Patient ID": patient_id,
        "Prediction": prediction,
        "Confidence": confidence / 100,
        "Notes": notes
    }
    df = pd.concat([pd.DataFrame([new_row]), df], ignore_index=True)
    df.to_csv(HISTORY_FILE, index=False)


@st.cache_resource
def load_model():
    device = torch.device("cpu")

    try:
        model = models.resnet50(weights=None)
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
        st.error(f"❌ Model loading failed: {e}")
        return None


def process_image(image):
    image = image.convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image).unsqueeze(0)


def predict_image(image, model):
    device = next(model.parameters()).device
    tensor = process_image(image).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        conf, idx = torch.max(probs, 1)

    return CLASS_NAMES[idx.item()], conf.item() * 100


# ---------------- APP ----------------
def main():
    model = load_model()
    if model is None:
        st.stop()

    col_logo, col_title = st.columns([1, 6])
    with col_logo:
        if os.path.exists(LOGO_PATH):
            st.image(LOGO_PATH, width=90)
        else:
            st.markdown("🏥")
    with col_title:
        st.title("MedView AI Assistant")
        st.caption("Automated Chest X-Ray Diagnosis")

    tab1, tab2 = st.tabs(["🔍 New Analysis", "📋 Records"])

    # -------- TAB 1 --------
    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            patient_id = st.text_input("Patient ID")
            uploaded = st.file_uploader("Upload X-Ray", ["jpg", "png", "jpeg"])

            if uploaded:
                image = Image.open(uploaded)
                st.image(image, use_container_width=True)

        with col2:
            if uploaded and patient_id:
                if st.button("Run AI Analysis", type="primary"):
                    with st.spinner("Analyzing..."):
                        diagnosis, confidence = predict_image(image, model)

                    st.success("Analysis complete")
                    st.metric("Prediction", diagnosis)
                    st.metric("Confidence", f"{confidence:.2f}%")
                    st.progress(confidence / 100)

                    st.session_state.result = (diagnosis, confidence)

                if "result" in st.session_state:
                    notes = st.text_area("Doctor Notes")
                    if st.button("Save Record"):
                        d, c = st.session_state.result
                        save_to_history(patient_id, d, c, notes)
                        del st.session_state.result
                        st.toast("Saved ✔")
                        st.rerun()

            else:
                st.info("Upload an image and enter Patient ID")

    # -------- TAB 2 --------
    with tab2:
        df = load_history()
        if df.empty:
            st.info("No records yet")
        else:
            st.dataframe(
                df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "Confidence": st.column_config.ProgressColumn(
                        "Confidence", min_value=0, max_value=1
                    )
                }
            )


if __name__ == "__main__":
    main()
