import streamlit as st
import numpy as np
import json
import csv
import io
import requests
from datetime import datetime
from pathlib import Path
from PIL import Image, ImageOps

st.set_page_config(
    page_title="Smart Agri AI | Disease Detection & IoT Monitor",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.main-header {
    background: linear-gradient(90deg, #1b4332 0%, #2d6a4f 100%);
    padding: 20px;
    border-radius: 12px;
    color: white;
    margin-bottom: 20px;
}
.metric-card {
    background: #f0fdf4;
    border: 1px solid #bbf7d0;
    border-radius: 8px;
    padding: 12px;
    margin-bottom: 8px;
}
.risk-high { background: #fef2f2; border-color: #fecaca; }
.risk-med { background: #fffbeb; border-color: #fde68a; }
.risk-low { background: #f0fdf4; border-color: #bbf7d0; }
.advisory-card {
    background: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 16px;
    margin: 12px 0;
}
.advisory-section {
    margin: 10px 0;
    padding: 10px;
    background: white;
    border-radius: 8px;
    border-left: 4px solid #2d6a4f;
}
.urdu-text {
    direction: rtl;
    text-align: right;
    font-family: 'Noto Nastaliq Urdu', 'Jameel Noori Nastaleeq', 'Arial', sans-serif;
    line-height: 1.8;
}
</style>
""",
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Loading AI Model...")
def load_ai_assets():
    import tensorflow as tf

    model_path = Path("plant_disease_model.keras")
    class_path = Path("class_names.json")

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not class_path.exists():
        raise FileNotFoundError(f"Class names file not found: {class_path}")

    model = tf.keras.models.load_model(str(model_path))
    with open(class_path, "r") as f:
        class_names = json.load(f)
    return model, class_names


if "diagnosis_history" not in st.session_state:
    st.session_state.diagnosis_history = []

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None


DISEASE_ADVISORY = {
    "healthy": {
        "category": "Healthy",
        "chemical_formula": None,
        "active_ingredient": None,
        "dosage_per_liter": "0 g / 0 ml",
        "dosage_per_20l_tank": "0 g / 0 ml",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "No spray required - plant is healthy",
            "Continue routine monitoring",
            "Maintain balanced nutrition and proper watering",
        ],
        "spray_interval_days": 0,
        "best_spray_time": "N/A",
        "organic_alternative": "Compost tea, neem cake, balanced NPK",
        "prevention_rules": [
            "Weekly leaf inspection for early detection",
            "Maintain plant spacing for airflow",
            "Morning-only watering at root zone",
            "Crop rotation every season",
        ],
    },
    "blight": {
        "category": "Blight / Fungal (Late Blight, Early Blight)",
        "chemical_formula": "Mancozeb 75% WP",
        "active_ingredient": "Mancozeb (Dithiocarbamate group)",
        "dosage_per_liter": "2.0 - 2.5 g",
        "dosage_per_20l_tank": "40 - 50 g",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "Step 1: Prune and remove all infected lower leaves; destroy/burn them away from field",
            "Step 2: Prepare spray mixture - dissolve Mancozeb 75% WP thoroughly in 20L water with constant stirring",
            "Step 3: Spray both upper and lower leaf surfaces thoroughly until runoff",
            "Step 4: Apply during early morning (6-9 AM) or late evening (5-7 PM) to avoid leaf burn",
            "Step 5: Repeat spray every 7-10 days until disease is controlled",
            "Step 6: Rotate with Chlorothalonil or Metalaxyl-M after 2 applications to prevent resistance",
        ],
        "spray_interval_days": 7,
        "best_spray_time": "Early Morning (6-9 AM) or Late Evening (5-7 PM)",
        "organic_alternative": "Copper soap (1.5-2 ml/L), Bacillus subtilis bio-fungicide (2 g/L), Neem oil (5 ml/L)",
        "prevention_rules": [
            "Avoid overhead sprinkler irrigation - water strictly at root base in morning",
            "Remove and destroy crop debris after harvest",
            "Maintain 60-70 cm row spacing for airflow",
            "Apply preventive copper spray at first sign of humidity >80%",
            "Use certified disease-free seeds",
        ],
    },
    "powdery_mildew": {
        "category": "Powdery Mildew / Downy Mildew",
        "chemical_formula": "Sulfur 80% WP / Azoxystrobin 23% SC",
        "active_ingredient": "Sulfur (contact) / Azoxystrobin (strobilurin, systemic)",
        "dosage_per_liter": "Sulfur: 2.5 - 3.0 g  |  Azoxystrobin: 0.5 - 1.0 ml",
        "dosage_per_20l_tank": "Sulfur: 50 - 60 g  |  Azoxystrobin: 10 - 20 ml",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "Step 1: Prune dense canopy to improve sunlight penetration and airflow",
            "Step 2: Prepare mixture - Sulfur 80% WP (3g/L) OR Azoxystrobin 23% SC (1ml/L) in 20L water",
            "Step 3: Spray both leaf surfaces completely - mildew grows on both sides",
            "Step 4: Apply in early morning (6-9 AM) when leaves are dry",
            "Step 5: Repeat at 10-14 day intervals; alternate Sulfur and Azoxystrobin to prevent resistance",
            "Step 6: Stop sulfur application if temperature >32°C to avoid phytotoxicity",
        ],
        "spray_interval_days": 10,
        "best_spray_time": "Early Morning (6-9 AM) on dry leaves",
        "organic_alternative": "Potassium bicarbonate (5 g/L) + Neem oil (3 ml/L) + liquid soap (1 ml/L)",
        "prevention_rules": [
            "Avoid excessive nitrogen fertilizer - promotes soft growth susceptible to mildew",
            "Prune regularly for sunlight penetration and air circulation",
            "Water at root zone only - avoid wetting foliage",
            "Plant resistant varieties where available",
            "Monitor humidity - keep <70% in greenhouse/polyhouse",
        ],
    },
    "bacterial_spot": {
        "category": "Bacterial Spot / Bacterial Leaf Spot",
        "chemical_formula": "Copper Oxychloride 50% WP",
        "active_ingredient": "Copper Oxychloride (Copper-based bactericide)",
        "dosage_per_liter": "2.5 - 3.0 g",
        "dosage_per_20l_tank": "50 - 60 g",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "Step 1: Remove and destroy all infected leaves and plant debris from field",
            "Step 2: Disinfect pruning tools with 10% bleach solution between plants",
            "Step 3: Prepare Copper Oxychloride 50% WP at 3g per liter in 20L tank with agitation",
            "Step 4: Spray both leaf surfaces to complete coverage during dry weather window",
            "Step 5: Apply in early morning (6-9 AM) - avoid spraying before rain",
            "Step 6: Repeat every 7-10 days; maximum 4-5 applications per season",
        ],
        "spray_interval_days": 7,
        "best_spray_time": "Early Morning (6-9 AM), no rain forecast for 24h",
        "organic_alternative": "Copper hydroxide (2 g/L), Neem oil (5 ml/L), Streptomycin (agri-grade, restricted use)",
        "prevention_rules": [
            "Use certified disease-free seeds and transplants",
            "Practice 2-3 year crop rotation with non-host crops",
            "Avoid working in fields when foliage is wet",
            "Drip irrigation only - no overhead watering",
            "Sanitize tools, stakes, and equipment between uses",
        ],
    },
    "viral_leaf_curl": {
        "category": "Viral Disease / Leaf Curl / Mosaic Virus",
        "chemical_formula": "Imidacloprid 17.8% SL (for vector control only)",
        "active_ingredient": "Imidacloprid (Neonicotinoid - controls whitefly/aphid vectors)",
        "dosage_per_liter": "0.3 - 0.5 ml",
        "dosage_per_20l_tank": "6 - 10 ml",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "Step 1: IMMEDIATELY uproot and destroy (burn) all virus-infected plants - NO CURE EXISTS",
            "Step 2: Apply Imidacloprid 17.8% SL at 0.5 ml/L to control whitefly/aphid vectors",
            "Step 3: Spray undersides of leaves thoroughly where vectors congregate",
            "Step 4: Apply in early morning (6-8 AM) before vector activity peaks",
            "Step 5: Repeat vector control spray every 10-14 days",
            "Step 6: Install yellow sticky traps (1 trap per 50 sq m) and reflective mulch",
        ],
        "spray_interval_days": 10,
        "best_spray_time": "Early Morning (6-8 AM) before vector flight",
        "organic_alternative": "Neem oil (5 ml/L) + Yellow sticky traps + Reflective silver mulch + Insecticidal soap (2 ml/L)",
        "prevention_rules": [
            "Plant virus-resistant/tolerant varieties only",
            "Control weeds that host viruses and vectors",
            "Use insect-proof nets (40-50 mesh) for nursery/seedlings",
            "Remove infected plants immediately (rogueing)",
            "Rotate crops - avoid planting same family consecutively",
        ],
    },
    "rust_scab": {
        "category": "Rust / Scab Fungal Disease",
        "chemical_formula": "Propiconazole 25% EC / Myclobutanil 10% WP",
        "active_ingredient": "Propiconazole (Triazole, systemic) / Myclobutanil (DMI fungicide)",
        "dosage_per_liter": "Propiconazole: 0.5 - 1.0 ml  |  Myclobutanil: 0.4 - 0.6 g",
        "dosage_per_20l_tank": "Propiconazole: 10 - 20 ml  |  Myclobutanil: 8 - 12 g",
        "water_per_kanal_liters": 12.5,
        "water_per_acre_liters": 100.0,
        "spray_sequence": [
            "Step 1: Remove and destroy all rust-infected leaves and alternate host weeds",
            "Step 2: Prepare systemic fungicide - Propiconazole 25% EC (1ml/L) OR Myclobutanil 10% WP (0.5g/L)",
            "Step 3: Spray both leaf surfaces to full coverage - systemic action protects new growth",
            "Step 4: Apply during early morning (6-9 AM) on dry foliage",
            "Step 5: Repeat at 14-day intervals; alternate with different FRAC group after 2 sprays",
            "Step 6: Add sticker/spreader adjuvant for better rainfastness",
        ],
        "spray_interval_days": 14,
        "best_spray_time": "Early Morning (6-9 AM), dry conditions",
        "organic_alternative": "Wettable Sulfur (3 g/L), Neem oil (5 ml/L), Potassium bicarbonate (5 g/L)",
        "prevention_rules": [
            "Reduce leaf wetness duration - morning-only irrigation",
            "Remove alternate host plants (weeds, volunteer crops)",
            "Ensure good drainage to reduce humidity at canopy level",
            "Space plants for maximum air circulation",
            "Apply preventive sulfur at first sign of cool, humid weather",
        ],
    },
}


def get_disease_key(disease_label: str) -> str:
    label_lower = disease_label.lower()
    if "healthy" in label_lower:
        return "healthy"
    elif "blight" in label_lower:
        return "blight"
    elif "mildew" in label_lower:
        return "powdery_mildew"
    elif "spot" in label_lower or "scab" in label_lower:
        return "bacterial_spot"
    elif "virus" in label_lower or "curl" in label_lower or "mosaic" in label_lower:
        return "viral_leaf_curl"
    elif "rust" in label_lower:
        return "rust_scab"
    elif "mite" in label_lower or "spider_mite" in label_lower:
        return "bacterial_spot"
    else:
        return "bacterial_spot"


def get_detailed_treatment(disease_label: str) -> dict:
    key = get_disease_key(disease_label)
    advisory = DISEASE_ADVISORY[key]
    return {
        "status": advisory["category"],
        "severity": "High - Immediate Action Required" if key != "healthy" else "None (0%)",
        "organic": advisory["organic_alternative"],
        "chemical": f"{advisory['chemical_formula']} - {advisory['active_ingredient']}" if advisory["chemical_formula"] else "No chemical spray required.",
        "prevention": "; ".join(advisory["prevention_rules"][:3]),
    }


def analyze_environment(temp: float, humidity: int, soil_moisture: int, soil_ph: float) -> tuple[int, list]:
    # Safe numeric coercion with defaults
    try:
        temp = float(temp)
    except (ValueError, TypeError):
        temp = 25.0
    try:
        humidity = float(humidity)
    except (ValueError, TypeError):
        humidity = 60.0
    try:
        moisture = float(soil_moisture)
    except (ValueError, TypeError):
        moisture = 45.0
    try:
        soil_ph = float(soil_ph)
    except (ValueError, TypeError):
        soil_ph = 6.5

    alerts = []
    risk_score = 10

    if humidity > 80 and 18 <= temp <= 28:
        risk_score += 55
        alerts.append(
            (
                "error",
                "🚨 HIGH FUNGAL & BLIGHT OUTBREAK RISK: Humidity >80% + Temperature 18-28°C creates ideal conditions for Late Blight, Downy Mildew, and fungal spore germination. Apply preventive fungicide immediately.",
            )
        )
    elif temp > 33 and humidity < 40:
        risk_score += 45
        alerts.append(
            (
                "error",
                "🕷️ SPIDER MITE & HEAT STRESS ALERT: Hot and dry air (>33°C, <40% humidity) triggers rapid spider mite reproduction and heat stress. Increase humidity, apply miticide if needed.",
            )
        )
    elif humidity > 75 and temp > 27:
        risk_score += 40
        alerts.append(
            (
                "warning",
                "⚠️ Bacterial Spot & Mildew Warning: Warm and humid microclimate accelerates bacterial spread and powdery mildew. Monitor closely, improve airflow.",
            )
        )
    else:
        alerts.append(
            (
                "success",
                "✅ Optimal Microclimate: Temperature and air humidity are balanced with low pathogen risk.",
            )
        )

    if moisture < 30:
        risk_score += 15
        alerts.append(("warning", "💧 Low Soil Moisture (<30%): Crop water stress detected. Activate drip irrigation immediately."))
    elif moisture > 78:
        risk_score += 20
        alerts.append(("error", "🌊 Waterlogging / Root Rot Risk (>78%): Excess soil moisture suffocates roots. Stop irrigation and improve drainage."))
    else:
        alerts.append(("success", "🌱 Ideal Soil Moisture (30-78%): Optimal water availability for roots."))

    if soil_ph < 5.8:
        risk_score += 10
        alerts.append(("warning", f"⚗️ Acidic Soil (pH {soil_ph}): Nutrient lockup possible (P, Ca, Mg). Apply agricultural lime at 2-3 tons/acre."))
    elif soil_ph > 7.5:
        risk_score += 10
        alerts.append(("warning", f"⚗️ Alkaline Soil (pH {soil_ph}): Iron/Zinc/Manganese deficiency risk. Add organic compost, elemental sulfur, or chelated micronutrients."))
    else:
        alerts.append(("success", f"⚗️ Optimal Soil pH ({soil_ph}): Balanced range (5.8-7.5) for nutrient absorption."))

    return min(risk_score, 100), alerts


def calculate_area_requirements(advisory: dict, area_choice: str) -> dict:
    area_map = {
        "1 Kanal": 1,
        "2 Kanal": 2,
        "4 Kanal (Half Acre)": 4,
        "1 Acre": 8,
    }
    kanals = area_map.get(area_choice, 1)
    water_liters = kanals * advisory["water_per_kanal_liters"]
    tanks_20l = water_liters / 20.0
    
    if advisory["dosage_per_20l_tank"] == "0 g / 0 ml":
        total_chemical = "0 g / 0 ml"
    else:
        try:
            if "g" in advisory["dosage_per_20l_tank"]:
                parts = advisory["dosage_per_20l_tank"].split("g")
                g_per_tank = float(parts[0].split("-")[-1].strip())
                total_g = g_per_tank * tanks_20l
                if "ml" in advisory["dosage_per_20l_tank"]:
                    ml_parts = advisory["dosage_per_20l_tank"].split("ml")
                    ml_per_tank = float(ml_parts[0].split("-")[-1].strip())
                    total_ml = ml_per_tank * tanks_20l
                    total_chemical = f"{total_g:.1f} g / {total_ml:.1f} ml"
                else:
                    total_chemical = f"{total_g:.1f} g"
            else:
                ml_per_tank = float(advisory["dosage_per_20l_tank"].split("ml")[0].split("-")[-1].strip())
                total_ml = ml_per_tank * tanks_20l
                total_chemical = f"{total_ml:.1f} ml"
        except:
            total_chemical = "Calculate manually"
    
    return {
        "kanals": kanals,
        "total_water_liters": water_liters,
        "tanks_20l": tanks_20l,
        "total_chemical": total_chemical,
    }


def format_advisory_english(advisory: dict, area_calc: dict, disease_label: str) -> str:
    lines = []
    lines.append("═══════════════════════════════════════")
    lines.append("      FARMER ADVISORY SUMMARY CARD")
    lines.append("═══════════════════════════════════════")
    lines.append(f"Disease Detected: {advisory['category']}")
    lines.append(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("── CHEMICAL RECOMMENDATION ──")
    if advisory["chemical_formula"]:
        lines.append(f"Chemical Formula: {advisory['chemical_formula']}")
        lines.append(f"Active Ingredient: {advisory['active_ingredient']}")
        lines.append(f"Dosage per 1 Liter Water: {advisory['dosage_per_liter']}")
        lines.append(f"Dosage per 20L Knapsack Tank: {advisory['dosage_per_20l_tank']}")
    else:
        lines.append("No chemical spray required - Plant is Healthy")
    lines.append("")
    lines.append("── AREA CALCULATION ──")
    lines.append(f"Selected Area: {area_calc['kanals']} Kanal ({area_calc['total_water_liters']:.1f} Liters water)")
    lines.append(f"Number of 20L Tanks Required: {area_calc['tanks_20l']:.1f} tanks")
    lines.append(f"Total Chemical Quantity: {area_calc['total_chemical']}")
    lines.append(f"Water per Kanal: {advisory['water_per_kanal_liters']} L")
    lines.append(f"Water per Acre (8 Kanal): {advisory['water_per_acre_liters']} L (5 tanks × 20L)")
    lines.append("")
    lines.append("── SPRAY SEQUENCE & INTERVAL ──")
    for i, step in enumerate(advisory["spray_sequence"], 1):
        lines.append(f"{step}")
    lines.append(f"")
    lines.append(f"Spray Interval: Every {advisory['spray_interval_days']} days")
    lines.append(f"Best Time of Day: {advisory['best_spray_time']}")
    lines.append("")
    lines.append("── ORGANIC ALTERNATIVE ──")
    lines.append(advisory["organic_alternative"])
    lines.append("")
    lines.append("── PREVENTION RULES ──")
    for rule in advisory["prevention_rules"]:
        lines.append(f"• {rule}")
    lines.append("")
    lines.append("═══════════════════════════════════════")
    lines.append("⚠️  Always follow label instructions & wear PPE")
    lines.append("═══════════════════════════════════════")
    return "\n".join(lines)


def format_advisory_urdu(advisory: dict, area_calc: dict, disease_label: str) -> str:
    lines = []
    lines.append("═══════════════════════════════════════")
    lines.append("      کسان مشورہ سمری کارڈ")
    lines.append("═══════════════════════════════════════")
    lines.append(f"پیدا ہونے والی بیماری: {advisory['category']}")
    lines.append(f"تاریخ: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    lines.append("")
    lines.append("── کیمیکل تجویز ──")
    if advisory["chemical_formula"]:
        lines.append(f"کیمیکل فارمولا: {advisory['chemical_formula']}")
        lines.append(f"فعال اجزاء: {advisory['active_ingredient']}")
        lines.append(f"ہر 1 لیٹر پانی میں مقدار: {advisory['dosage_per_liter']}")
        lines.append(f"20 لیٹر کینپسٹ ٹینک میں مقدار: {advisory['dosage_per_20l_tank']}")
    else:
        lines.append("کوئی کیمیکل سپرے درکار نہیں - پودہ صحت مند ہے")
    lines.append("")
    lines.append("── رقبے کا حساب ──")
    lines.append(f"منتخب رقبہ: {area_calc['kanals']} کانال ({area_calc['total_water_liters']:.1f} لیٹر پانی)")
    lines.append(f"درکار 20 لیٹر ٹینکوں کی تعداد: {area_calc['tanks_20l']:.1f} ٹینک")
    lines.append(f"کل کیمکلی مقدار: {area_calc['total_chemical']}")
    lines.append(f"ہر کانال پانی: {advisory['water_per_kanal_liters']} لیٹر")
    lines.append(f"ایک ایکڑ (8 کانال): {advisory['water_per_acre_liters']} لیٹر (5 ٹینک × 20لیٹر)")
    lines.append("")
    lines.append("── سپرے کا طریقہ اور وقفہ ──")
    for i, step in enumerate(advisory["spray_sequence"], 1):
        lines.append(f"{step}")
    lines.append(f"")
    lines.append(f"سپرے کا وقفہ: ہر {advisory['spray_interval_days']} دن بعد")
    lines.append(f"سب سے بہتر وقت: {advisory['best_spray_time']}")
    lines.append("")
    lines.append("── قیدی mutations ──")
    lines.append(advisory["organic_alternative"])
    lines.append("")
    lines.append("── پیشگی تدابیر ──")
    for rule in advisory["prevention_rules"]:
        lines.append(f"• {rule}")
    lines.append("")
    lines.append("═══════════════════════════════════════")
    lines.append("⚠️  لیبل ہدایات پر عمل کریں اور PPE پہننیں")
    lines.append("═══════════════════════════════════════")
    return "\n".join(lines)


with st.sidebar:
    st.title("Smart Agri AI")
    st.success("System Online")
    st.markdown("---")
    st.subheader("Field Sensor Simulator")
    sb_temp = st.slider("Temperature (°C)", 5.0, 48.0, 24.5, 0.5)
    sb_humidity = st.slider("Air Humidity (%)", 10, 100, 68)
    sb_moisture = st.slider("Soil Moisture (%)", 0, 100, 52)
    sb_ph = st.slider("Soil pH", 4.0, 9.0, 6.5, 0.1)

st.markdown(
    """
<div class="main-header">
<h1 style="margin:0;">Smart Agri AI: Plant Disease & IoT Dashboard</h1>
<p style="margin:5px 0 0 0; opacity:0.9;">Computer Vision Leaf Diagnosis + Environmental Risk Forecasting</p>
</div>
""",
    unsafe_allow_html=True,
)

tab1, tab2, tab3 = st.tabs(
    [
        "Leaf Disease Diagnosis",
        "Soil & Environment Monitor",
        "Diagnosis History",
    ]
)

with tab1:
    col1, col2 = st.columns([1, 1.2], gap="large")
    with col1:
        st.subheader("1. Input Leaf Image")
        input_mode = st.radio("Capture Method:", ["Upload Leaf Photo", "Live Camera"], horizontal=True)
        image_source = None
        if input_mode == "Upload Leaf Photo":
            image_source = st.file_uploader("Upload leaf image (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"], key=f"file_uploader_{st.session_state.uploader_key}")
        else:
            image_source = st.camera_input("Take a photo of the leaf", key=f"camera_input_{st.session_state.uploader_key}")

        processed_img = None
        current_image_hash = None
        if image_source is not None:
            try:
                raw_img = Image.open(image_source)
                processed_img = ImageOps.exif_transpose(raw_img).convert("RGB")
                st.image(processed_img, caption="Verified Leaf Image", use_column_width=True)

                # Compute image hash for duplicate detection
                import hashlib
                img_bytes = raw_img.tobytes()
                current_image_hash = hashlib.md5(img_bytes).hexdigest()

                # Clear / Scan New Leaf button
                if st.button("🧹 Clear Image / Scan New Leaf", type="secondary", use_container_width=False):
                    st.session_state.uploader_key += 1
                    st.session_state.last_image_hash = None
                    st.rerun()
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
                    top_3_conditions = [class_names[i].replace("___", " - ").replace("_", " ") for i in top_3_indices]
                    top_3_confidences = [round(float(predictions[i] * 100), 2) for i in top_3_indices]
                    
                    for cond, conf in zip(top_3_conditions, top_3_confidences):
                        st.progress(conf / 100, text=f"{cond}: {conf:.2f}%")

                    # Disease Advisory Card
                    disease_key = get_disease_key(top_label)
                    advisory = DISEASE_ADVISORY[disease_key]
                    
                    st.markdown("---")
                    st.subheader("📋 Farmer Advisory Summary Card")
                    
                    area_choice = st.selectbox(
                        "Select Field Area for Calculation:",
                        ["1 Kanal", "2 Kanal", "4 Kanal (Half Acre)", "1 Acre"],
                        index=0,
                    )
                    
                    area_calc = calculate_area_requirements(advisory, area_choice)
                    
                    # English Advisory Card
                    with st.container():
                        st.markdown('<div class="advisory-card">', unsafe_allow_html=True)
                        st.markdown(f"**Disease:** {advisory['category']}")
                        st.markdown(f"**Chemical:** {advisory['chemical_formula'] or 'None (Healthy)'}")
                        st.markdown(f"**Active Ingredient:** {advisory['active_ingredient'] or 'N/A'}")
                        st.markdown(f"**Dosage per 1L Water:** {advisory['dosage_per_liter']}")
                        st.markdown(f"**Dosage per 20L Tank:** {advisory['dosage_per_20l_tank']}")
                        st.markdown(f"**Selected Area:** {area_calc['kanals']} Kanal | **Water:** {area_calc['total_water_liters']:.1f} L | **Tanks:** {area_calc['tanks_20l']:.1f} × 20L")
                        st.markdown(f"**Total Chemical Needed:** {area_calc['total_chemical']}")
                        st.markdown(f"**Spray Interval:** Every {advisory['spray_interval_days']} days | **Best Time:** {advisory['best_spray_time']}")
                        
                        with st.expander("📋 Full Spray Sequence (Click to Expand)", expanded=False):
                            for step in advisory["spray_sequence"]:
                                st.markdown(f"• {step}")
                        
                        with st.expander("🌿 Organic Alternative", expanded=False):
                            st.markdown(advisory["organic_alternative"])
                        
                        with st.expander("🛡️ Prevention Rules", expanded=False):
                            for rule in advisory["prevention_rules"]:
                                st.markdown(f"• {rule}")
                        st.markdown('</div>', unsafe_allow_html=True)
                    
                    # Urdu Toggle
                    show_urdu = st.checkbox("اردو میں پڑھیں / Translate Advisory to Urdu", key="urdu_toggle")
                    
                    if show_urdu:
                        st.markdown('<div class="advisory-card urdu-text">', unsafe_allow_html=True)
                        urdu_text = format_advisory_urdu(advisory, area_calc, top_label)
                        st.text(urdu_text)
                        st.markdown('</div>', unsafe_allow_html=True)
                        
                        # Download Urdu Report
                        urdu_report = format_advisory_urdu(advisory, area_calc, top_label)
                        st.download_button(
                            "📥 Download Urdu Farmer Advisory Report (.txt)",
                            urdu_report.encode("utf-8"),
                            f"farmer_advisory_urdu_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                            "text/plain",
                        )
                    
                    # Download English Report
                    eng_report = format_advisory_english(advisory, area_calc, top_label)
                    st.download_button(
                        "📥 Download English Farmer Advisory Report (.txt)",
                        eng_report.encode("utf-8"),
                        f"farmer_advisory_eng_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                        "text/plain",
                    )

                    record_key = f"{plant_name}_{condition_name}_{round(top_conf, 2)}"
                    # Only log to history if this is a new image (not a widget rerun)
                    if current_image_hash and current_image_hash != st.session_state.last_image_hash:
                        st.session_state.last_image_hash = current_image_hash
                        if not st.session_state.diagnosis_history or st.session_state.diagnosis_history[-1]["id"] != record_key:
                            st.session_state.diagnosis_history.append(
                                {
                                    "id": record_key,
                                    "Time": datetime.now().strftime("%H:%M:%S"),
                                    "Plant": plant_name,
                                    "Condition": condition_name,
                                    "Confidence (%)": round(top_conf, 2),
                                    "Severity": treatment_info["severity"],
                                }
                            )
            except Exception as err:
                st.error(f"Prediction Error: {err}")
        else:
            st.info("Upload a leaf photo or use your camera on the left to start AI diagnosis.")

with tab2:
    st.subheader("Field Environment & Disease Outbreak Risk")
    
    # IoT Mode Selector
    iot_mode = st.radio(
        "Data Source Mode:",
        ["Manual Simulator (Sliders)", "Live IoT Sensor Feed (ESP32 / Webhook JSON)"],
        horizontal=True,
        key="iot_mode",
    )
    
    if iot_mode == "Live IoT Sensor Feed (ESP32 / Webhook JSON)":
        api_url = st.text_input(
            "ESP32 / Webhook JSON Endpoint URL:",
            placeholder="http://192.168.x.x/sensor or https://api.example.com/data",
            help="Expected JSON format: {\"temperature\": 25.5, \"humidity\": 68, \"soil_moisture\": 52, \"soil_ph\": 6.5}",
        )
        
        col_fetch, col_auto = st.columns([1, 1])
        with col_fetch:
            fetch_clicked = st.button("📡 Fetch Live Sensor Data", type="primary")
        with col_auto:
            auto_refresh = st.checkbox("Auto-refresh (10s)", value=False)
        
        if fetch_clicked or auto_refresh:
            if api_url:
                try:
                    response = requests.get(api_url, timeout=5)
                    response.raise_for_status()
                    data = response.json()
                    
                    temp = float(data.get("temperature", sb_temp))
                    humidity = int(data.get("humidity", sb_humidity))
                    moisture = int(data.get("soil_moisture", sb_moisture))
                    ph = float(data.get("soil_ph", sb_ph))
                    
                    st.success(f"✅ Live data received at {datetime.now().strftime('%H:%M:%S')}")
                    st.json(data)
                except requests.exceptions.Timeout:
                    st.warning("⚠️ Request timed out (5s). Using sidebar simulator values.")
                    temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
                except requests.exceptions.ConnectionError:
                    st.warning("⚠️ Could not connect to endpoint. Using sidebar simulator values.")
                    temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
                except (ValueError, KeyError, json.JSONDecodeError) as e:
                    st.warning(f"⚠️ Invalid JSON response: {e}. Using sidebar simulator values.")
                    temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
                except Exception as e:
                    st.warning(f"⚠️ Error fetching data: {e}. Using sidebar simulator values.")
                    temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
            else:
                st.warning("Please enter a valid API endpoint URL.")
                temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
        else:
            temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
    else:
        temp, humidity, moisture, ph = sb_temp, sb_humidity, sb_moisture, sb_ph
    
    risk_score, env_alerts = analyze_environment(temp, humidity, moisture, ph)

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Temp", f"{temp} °C")
    k2.metric("Humidity", f"{humidity} %")
    k3.metric("Moisture", f"{moisture} %")
    k4.metric("Soil pH", f"{ph}")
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
        for idx, record in enumerate(reversed(st.session_state.diagnosis_history)):
            with st.container():
                st.info(
                    f"**#{len(st.session_state.diagnosis_history) - idx}** | "
                    f"⏰ {record['Time']} | "
                    f"🌱 {record['Plant']} | "
                    f"🦠 {record['Condition']} | "
                    f"🎯 {record['Confidence (%)']:.2f}% | "
                    f"⚠️ {record['Severity']}"
                )
        
        # CSV Download using built-in csv module
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["Time", "Plant", "Condition", "Confidence (%)", "Severity"])
        for record in st.session_state.diagnosis_history:
            writer.writerow([record["Time"], record["Plant"], record["Condition"], record["Confidence (%)"], record["Severity"]])
        
        csv_data = output.getvalue()
        st.download_button(
            "📥 Download CSV Report",
            csv_data.encode("utf-8"),
            f"smart_agri_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
        )
    else:
        st.info("No leaves analyzed yet. Upload a leaf in Tab 1 to generate records.")