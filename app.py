import streamlit as st
import numpy as np
import pandas as pd
import json
from datetime import datetime
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Smart Agri AI | Disease Detection & IoT Monitor",
    page_icon="🌿",
    layout="wide"
)

st.markdown("""
<style>
.main-header {
    background: linear-gradient(90deg, #1b4332 0%, #2d6a4f 100%);
    padding: 20px;
    border-radius: 12px;
    color: white;
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Loading AI Model...")
def load_ai_assets():
    import tensorflow as tf
    model = tf.keras.models.load_model("plant_disease_model.keras")
    with open("class_names.json", "r") as f:
        class_names = json.load(f)
    return model, class_names

if "diagnosis_history" not in st.session_state:
    st.session_state.diagnosis_history = []

def get_detailed_treatment(disease_label):
    label_lower = disease_label.lower()
    if "healthy" in label_lower:
        return {
            "status": "Healthy",
            "severity": "None (0%)",
            "organic": "Continue regular compost tea, balanced NPK nutrition, and proper morning watering.",
            "chemical": "No chemical spray required.",
            "prevention": "Maintain good spacing between plants for airflow and inspect leaves weekly."
        }
    elif "blight" in label_lower:
        return {
            "status": "Fungal / Oomycete Infection (Blight)",
            "severity": "High - Immediate Action Required",
            "organic": "Prune and burn infected lower leaves immediately. Apply Copper soap or Bacillus subtilis bio-fungicide.",
            "chemical": "Spray Mancozeb 75% WP (2g/liter) or Chlorothalonil / Metalaxyl-M every 7-10 days.",
            "prevention": "Avoid overhead sprinkler watering; water strictly at the base of roots in the morning."
        }
    elif "rust" in label_lower:
        return {
            "status": "Fungal Rust Infection",
            "severity": "Moderate to High",
            "organic": "Remove rust-spotted leaves and apply wettable Sulfur dust or Neem oil spray.",
            "chemical": "Apply Propiconazole or Myclobutanil fungicide as per label dosage.",
            "prevention": "Reduce leaf wetness duration and remove weed hosts around the crop."
        }
    elif "spot" in label_lower or "scab" in label_lower:
        return {
            "status": "Bacterial / Fungal Leaf Spot",
            "severity": "Moderate",
            "organic": "Remove fallen debris around plant base; spray Copper hydroxide or Neem oil.",
            "chemical": "Apply Copper oxychloride (2.5g/liter) or Captan / Chlorothalonil fungicide.",
            "prevention": "Use disease-free seeds, disinfect pruning shears, and practice crop rotation."
        }
    elif "mildew" in label_lower:
        return {
            "status": "Powdery / Downy Mildew",
            "severity": "Moderate",
            "organic": "Mix 1 tbsp Potassium bicarbonate + 1 tsp Neem oil in 1 liter water and spray on both leaf surfaces.",
            "chemical": "Apply Sulfur-based fungicide, Azoxystrobin, or Trifloxystrobin.",
            "prevention": "Avoid excessive nitrogen fertilizer and prune dense canopy to improve sunlight penetration."
        }
    elif "virus" in label_lower or "curl" in label_lower or "mosaic" in label_lower:
        return {
            "status": "Viral Disease",
            "severity": "Critical - Contagious",
            "organic": "Uproot and destroy infected plants immediately. Use yellow sticky traps and Neem oil against whiteflies/aphids.",
            "chemical": "No chemical cures a plant virus. Control insect vectors using Imidacloprid or Thiamethoxam.",
            "prevention": "Plant virus-resistant varieties and control sap-sucking insects early."
        }
    elif "mite" in label_lower:
        return {
            "status": "Pest Infestation (Spider Mites)",
            "severity": "Moderate to High",
            "organic": "Spray strong water jet under leaves to dislodge mites, followed by Neem oil or insecticidal soap.",
            "chemical": "Apply Abamectin or Spiromesifen miticide focusing on the underside of leaves.",
            "prevention": "Avoid dusty, overly dry field conditions and maintain adequate irrigation."
        }
    else:
        return {
            "status": "Plant Stress / Foliar Disease",
            "severity": "Moderate",
            "organic": "Isolate affected plant, prune damaged leaves, and apply Neem oil + bio-fungicide.",
            "chemical": "Consult local agronomist for targeted fungicide/bactericide application.",
            "prevention": "Ensure balanced soil pH (6.0-7.0) and proper drainage."
        }

def analyze_environment(temp, humidity, soil_moisture, soil_ph):
    alerts = []
    risk_score = 10
    if humidity > 80 and 18 <= temp <= 26:
        risk_score += 55
        alerts.append(("error", "High Fungal & Late Blight Risk: High humidity (>80%) + moderate temperature (18-26 C) favors fungal spores."))
    elif temp > 33 and humidity < 40:
        risk_score += 45
        alerts.append(("error", "Spider Mite & Heat Stress Alert: Hot and dry air (>33 C, <40% humidity) triggers spider mite outbreaks."))
    elif humidity > 75 and temp > 27:
        risk_score += 40
        alerts.append(("warning", "Bacterial Spot & Mildew Warning: Warm and humid microclimate accelerates bacterial spread."))
    else:
        alerts.append(("success", "Optimal Microclimate: Temperature and air humidity are balanced with low pathogen risk."))

        if soil_moisture < 30:
            risk_score += 15
            alerts.append(("warning", "Low Soil Moisture (<30%): Crop water stress detected. Activate drip irrigation."))
        elif soil_moisture > 78:
            risk_score += 20
            alerts.append(("error", "Waterlogging / Root Rot Risk (>78%): Excess soil moisture suffocates roots. Stop irrigation."))
        else:
            alerts.append(("success", "Ideal Soil Moisture (30-78%): Optimal water availability for roots."))

            if soil_ph < 5.8:
                risk_score += 10
                alerts.append(("warning", f"Acidic Soil (pH {soil_ph}): Nutrient lockup possible. Apply agricultural lime."))
            elif soil_ph > 7.5:
                risk_score += 10
                alerts.append(("warning", f"Alkaline Soil (pH {soil_ph}): Iron/Zinc deficiency risk. Add organic compost or sulfur."))
            else:
                alerts.append(("success", f"Optimal Soil pH ({soil_ph}): Balanced range (5.8-7.5) for nutrient absorption."))

                return min(risk_score, 100), alerts

            with st.sidebar:
                st.title("Smart Agri AI")
                st.success("System Online")
                st.markdown("---")
                st.subheader("Field Sensor Simulator")
                sb_temp = st.slider("Temperature (C)", 5.0, 48.0, 24.5, 0.5)
                sb_humidity = st.slider("Air Humidity (%)", 10, 100, 68)
                sb_moisture = st.slider("Soil Moisture (%)", 0, 100, 52)
                sb_ph = st.slider("Soil pH", 4.0, 9.0, 6.5, 0.1)

                st.markdown("""
                <div class="main-header">
                <h1 style="margin:0;">Smart Agri AI: Plant Disease & IoT Dashboard</h1>
                <p style="margin:5px 0 0 0; opacity:0.9;">Computer Vision Leaf Diagnosis + Environmental Risk Forecasting</p>
                </div>
                """, unsafe_allow_html=True)

                tab1, tab2, tab3 = st.tabs([
                    "Leaf Disease Diagnosis",
                    "Soil & Environment Monitor",
                    "Diagnosis History"
                ])

                with tab1:
                    col1, col2 = st.columns([1, 1.2], gap="large")
                    with col1:
                        st.subheader("1. Input Leaf Image")
                        input_mode = st.radio("Capture Method:", ["Upload Leaf Photo", "Live Camera"], horizontal=True)
                        if input_mode == "Upload Leaf Photo":
                            image_source = st.file_uploader("Upload leaf image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
                        else:
                            image_source = st.camera_input("Take a photo of the leaf")

                            processed_img = None
                            if image_source is not None:
                                try:
                                    raw_img = Image.open(image_source)
                                    processed_img = ImageOps.exif_transpose(raw_img).convert("RGB")
                                    st.image(processed_img, caption="Verified Leaf Image", use_container_width=True)
                                except Exception as e:
                                    st.error(f"Error reading image: {e}")

                                    with col2:
                                        st.subheader("2. AI Diagnostic Results")
                                        if processed_img is not None:
                                            try:
                                                model, class_names = load_ai_assets()
                                                with st.spinner("Analyzing leaf..."):
                                                    img_resized = processed_img.resize((224, 224), Image.Resampling.LANCZOS)
                                                    img_array = np.asarray(img_resized, dtype=np.float32)
                                                    img_batch = np.expand_dims(img_array, axis=0)

                                                    predictions = model.predict(img_batch, verbose=0)[0]
                                                    top_3_indices = np.argsort(predictions)[::-1][:3]
                                                    top_idx = top_3_indices[0]
                                                    top_label = class_names[top_idx]
                                                    top_conf = float(predictions[top_idx] * 100)

                                                    parts = top_label.split("___")
                                                    plant_name = parts[0].replace("_", " ")
                                                    condition_name = parts[1].replace("_", " ") if len(parts) > 1 else top_label

                                                    m1, m2, m3 = st.columns(3)
                                                    m1.metric("Plant", plant_name)
                                                    m2.metric("Condition", condition_name)
                                                    m3.metric("Confidence", f"{top_conf:.2f}%")

                                                    treatment_info = get_detailed_treatment(top_label)
                                                    st.markdown(f"**Category:** `{treatment_info['status']}` | **Severity:** `{treatment_info['severity']}`")

                                                    with st.expander("Treatment & Prevention Protocol", expanded=True):
                                                        st.success(f"**Organic:** {treatment_info['organic']}")
                                                        st.info(f"**Chemical:** {treatment_info['chemical']}")
                                                        st.warning(f"**Prevention:** {treatment_info['prevention']}")

                                                        st.markdown("#### Top 3 Predictions")
                                                        top_3_df = pd.DataFrame({
                                                            "Condition": [class_names[i].replace("___", " - ").replace("_", " ") for i in top_3_indices],
                                                            "Confidence (%)": [round(float(predictions[i] * 100), 2) for i in top_3_indices]
                                                        })
                                                        st.bar_chart(top_3_df.set_index("Condition"), height=200)

                                                        record_key = f"{plant_name}_{condition_name}_{round(top_conf, 2)}"
                                                        if not st.session_state.diagnosis_history or st.session_state.diagnosis_history[-1]["id"] != record_key:
                                                            st.session_state.diagnosis_history.append({
                                                                "id": record_key,
                                                                "Time": datetime.now().strftime("%H:%M:%S"),
                                                                "Plant": plant_name,
                                                                "Condition": condition_name,
                                                                "Confidence (%)": round(top_conf, 2),
                                                                "Severity": treatment_info["severity"]
                                                            })
                                            except Exception as err:
                                                st.error(f"Prediction Error: {err}")
                                        else:
                                            st.info("Upload a leaf photo or use your camera on the left to start AI diagnosis.")

                                            with tab2:
                                                st.subheader("Field Environment & Disease Outbreak Risk")
                                                risk_score, env_alerts = analyze_environment(sb_temp, sb_humidity, sb_moisture, sb_ph)
                                                k1, k2, k3, k4, k5 = st.columns(5)
                                                k1.metric("Temp", f"{sb_temp} C")
                                                k2.metric("Humidity", f"{sb_humidity} %")
                                                k3.metric("Moisture", f"{sb_moisture} %")
                                                k4.metric("Soil pH", f"{sb_ph}")
                                                k5.metric("Risk Score", f"{risk_score}/100")

                                                st.progress(risk_score / 100)
                                                for level, msg in env_alerts:
                                                    if level == "error":
                                                        st.error(msg)
                                                    elif level == "warning":
                                                        st.warning(msg)
                                                    else:
                                                        st.success(msg)

                                                        with tab3:
                                                            st.subheader("Session Diagnosis Log")
                                                            if st.session_state.diagnosis_history:
                                                                hist_df = pd.DataFrame(st.session_state.diagnosis_history).drop(columns=["id"])
                                                                st.dataframe(hist_df, use_container_width=True)
                                                                st.download_button(
                                                                    "Download CSV Report",
                                                                    hist_df.to_csv(index=False).encode("utf-8"),
                                                                    "smart_agri_report.csv",
                                                                    "text/csv"
                                                                )
                                                            else:
                                                                st.info("No leaves analyzed yet. Upload a leaf in Tab 1 to generate records.")