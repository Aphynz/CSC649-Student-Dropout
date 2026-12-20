import os
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score

st.set_page_config(
    page_title="Student Academic Success & Dropout System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==============================================================================
# CUSTOM CSS: DARK EMERALD GRID SAAS THEME & SIDEBAR BUTTONS
# ==============================================================================
st.markdown("""
<style>
    .stApp {
        background-color: #050a08;
        background-image: 
            radial-gradient(circle at 75% 20%, rgba(16, 185, 129, 0.16) 0%, rgba(5, 10, 8, 0.95) 55%),
            linear-gradient(to right, rgba(46, 229, 157, 0.04) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(46, 229, 157, 0.04) 1px, transparent 1px);
        background-size: 100% 100%, 42px 42px, 42px 42px;
        color: #f0fdf4;
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }
    section[data-testid="stSidebar"] {
        background-color: #07110d !important;
        border-right: 1px solid rgba(46, 229, 157, 0.2) !important;
    }
    section[data-testid="stSidebar"] div.stButton > button {
        width: 100%;
        text-align: left;
        background-color: rgba(16, 34, 26, 0.7);
        color: #d1fae5;
        border: 1px solid rgba(46, 229, 157, 0.22);
        border-radius: 8px;
        padding: 0.65rem 1rem;
        margin-bottom: 6px;
        font-weight: 500;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] div.stButton > button:hover {
        background-color: rgba(46, 229, 157, 0.18);
        border-color: #2ee59d;
        color: #ffffff;
    }
    section[data-testid="stSidebar"] div.stButton > button[kind="primary"] {
        background-color: #2ee59d !important;
        color: #04130d !important;
        font-weight: 700 !important;
        border: none !important;
        box-shadow: 0 0 14px rgba(46, 229, 157, 0.35) !important;
    }
    .hero-container {
        background: linear-gradient(135deg, rgba(12, 26, 20, 0.9) 0%, rgba(6, 15, 11, 0.95) 100%);
        border: 1px solid rgba(46, 229, 157, 0.25);
        border-radius: 14px;
        padding: 24px 30px;
        margin-bottom: 22px;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.45);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(46, 229, 157, 0.12);
        color: #2ee59d;
        border: 1px solid rgba(46, 229, 157, 0.35);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
    }
    .hero-title {
        font-size: 2.05rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 6px 0;
        line-height: 1.2;
    }
    .hero-title span {
        color: #2ee59d;
    }
    .hero-subtitle {
        color: #9ca3af;
        font-size: 0.96rem;
        margin: 0;
    }
    .glass-card {
        background: rgba(11, 22, 17, 0.85);
        border: 1px solid rgba(46, 229, 157, 0.18);
        border-radius: 12px;
        padding: 20px;
        margin-bottom: 16px;
    }
    .section-header {
        color: #2ee59d;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 14px;
        border-bottom: 1px solid rgba(46, 229, 157, 0.15);
        padding-bottom: 8px;
    }
    .kpi-box {
        background: rgba(13, 28, 22, 0.9);
        border: 1px solid rgba(46, 229, 157, 0.25);
        border-radius: 10px;
        padding: 16px;
        text-align: center;
    }
    .kpi-label {
        color: #9ca3af;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .kpi-val {
        color: #2ee59d;
        font-size: 1.75rem;
        font-weight: 700;
        margin-top: 4px;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2ee59d !important;
        color: #04130d !important;
        font-weight: 700 !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.6rem 1.4rem !important;
        box-shadow: 0 0 18px rgba(46, 229, 157, 0.3) !important;
    }
    div[data-baseweb="input"], div[data-baseweb="select"] > div, textarea {
        background-color: #0b1611 !important;
        border-color: rgba(46, 229, 157, 0.25) !important;
        color: #ffffff !important;
    }
</style>
""", unsafe_allow_html=True)

# ==============================================================================
# HELPER FUNCTION: 4-TIER RISK CLASSIFICATION
# ==============================================================================
def get_risk_tier(prob_pct: float, high_risk_threshold: float = 50.0) -> str:
    """
    Classifies Dropout risk percentage into 4 operational tiers:
      - Critical Priority: >= max(75.0, high_risk_threshold)
      - High Risk: >= high_risk_threshold (default 50.0%)
      - Moderate Watchlist: >= 30.0%
      - Low Risk: < 30.0%
    """
    critical_cutoff = max(75.0, float(high_risk_threshold))
    if prob_pct >= critical_cutoff:
        return "🚨 Critical Priority"
    elif prob_pct >= float(high_risk_threshold):
        return "⚠️ High Risk"
    elif prob_pct >= 30.0:
        return "🟡 Moderate Watchlist"
    else:
        return "🟢 Low Risk"


# ==============================================================================
# LOAD TRAINED MODEL ARTIFACT & CACHED DATASET HELPER
# ==============================================================================
try:
    artifact = joblib.load("best_model.pkl")
    model = artifact["model"]
    model_name = artifact["model_name"]
    feature_names = artifact["feature_names"]
    class_names = artifact["class_names"]
    defaults = artifact["default_values"]
except FileNotFoundError:
    st.error("Model artifact 'best_model.pkl' not found. Please run 'python train_experiments.py' first.")
    st.stop()

dropout_idx = class_names.index("Dropout")
enrolled_idx = class_names.index("Enrolled")
graduate_idx = class_names.index("Graduate")

@st.cache_data
def load_local_dataset():
    if os.path.exists("data.csv"):
        df = pd.read_csv("data.csv", sep=";")
        df.columns = df.columns.str.strip()
        return df.dropna().drop_duplicates()
    return None

# ==============================================================================
# SIDEBAR NAVIGATION (BUTTONS TO SWITCH PAGES)
# ==============================================================================
if "active_page" not in st.session_state:
    st.session_state.active_page = "Predictor & What-If Simulator"

with st.sidebar:
    st.markdown("### 🎓 CSC649 Early-Alert")
    st.caption("End-of-Semester-1 Student Retention Decision Support System")
    st.markdown("---")
    st.markdown("**NAVIGATION MENU**")

    pages = [
        ("🎯 Predictor & What-If Simulator", "Predictor & What-If Simulator"),
        ("📂 Batch Triage & Auto-Memo", "Batch Triage & Auto-Memo"),
        ("📊 Cohort & Benchmark Gap", "Cohort & Benchmark Gap"),
        ("🧪 Live Ablation & Audit Hub", "Live Ablation & Audit Hub")
    ]

    for btn_label, page_key in pages:
        btn_type = "primary" if st.session_state.active_page == page_key else "secondary"
        if st.button(btn_label, key=f"nav_{page_key}", type=btn_type, use_container_width=True):
            st.session_state.active_page = page_key
            st.rerun()

    st.markdown("---")
    st.markdown("**SYSTEM BENCHMARK INFO**")
    st.info(
        f"**Active Pipeline:** {model_name}\n\n"
        "**Dataset:** UCI Higher Ed (n = 4,424)\n\n"
        "**Decision Point:** End of Semester 1"
    )
    st.caption("Note: UiTM CGPA and UPU Merit scales use linear approximations for prototype demonstration.")

# ==============================================================================
# HERO BANNER
# ==============================================================================
st.markdown(f"""
<div class="hero-container">
    <div class="hero-badge">CSC649 INTERACTIVE DECISION SUPPORT • {st.session_state.active_page.upper()}</div>
    <h1 class="hero-title">Student Academic Success & <span>Dropout Early-Warning</span></h1>
    <p class="hero-subtitle">
        Retrospective benchmark model combining Semester 1 academic performance and socio-economic indicators for proactive advisor intervention.
    </p>
</div>
""", unsafe_allow_html=True)

# ==============================================================================
# PAGE 1: SINGLE STUDENT PREDICTION, WHAT-IF SIMULATOR & SEM 2 RECOVERY PLANNER
# ==============================================================================
if st.session_state.active_page == "Predictor & What-If Simulator":
    col1, col2, col3 = st.columns(3, gap="medium")

    with col1:
        st.markdown('<div class="glass-card"><div class="section-header">1. Semester 1 Academic Performance</div>', unsafe_allow_html=True)
        enrolled_units = st.number_input("Total Courses Enrolled", min_value=0, max_value=26, value=6)
        approved_units = st.number_input("Total Courses Passed", min_value=0, max_value=26, value=3)
        eval_units = st.number_input("Total Courses Evaluated", min_value=0, max_value=45, value=6)

        grade_scale = st.radio(
            "Grading Scale Format",
            options=["Malaysian CGPA (0.00 - 4.00)", "Original UCI Scale (0 - 20)"],
            horizontal=False
        )

        if grade_scale == "Malaysian CGPA (0.00 - 4.00)":
            uitm_cgpa = st.number_input("Semester 1 CGPA (0.00 - 4.00)", min_value=0.00, max_value=4.00, value=2.20, step=0.05)
            converted_grade = uitm_cgpa * 5.0
            st.caption(f"Converted UCI Model Equivalent: **{converted_grade:.2f} / 20.00**")
        else:
            converted_grade = st.number_input("Semester 1 Grade (0.00 - 20.00)", min_value=0.0, max_value=20.0, value=11.0, step=0.5)
        st.markdown('</div>', unsafe_allow_html=True)

    with col2:
        st.markdown('<div class="glass-card"><div class="section-header">2. Financial & Scholarship Status</div>', unsafe_allow_html=True)
        tuition_up_to_date = st.selectbox(
            "Tuition Fees Up to Date?",
            options=[1, 0],
            index=1,
            format_func=lambda x: "Yes (Paid on Time)" if x == 1 else "No (Overdue)"
        )
        scholarship = st.selectbox(
            "Scholarship Holder?",
            options=[1, 0],
            index=1,
            format_func=lambda x: "Yes (Scholarship / Financial Aid)" if x == 1 else "No (Self-Funded)"
        )
        debtor = st.selectbox(
            "University Debtor Status?",
            options=[0, 1],
            index=1,
            format_func=lambda x: "No (Clear)" if x == 0 else "Yes (Outstanding Debt)"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    with col3:
        st.markdown('<div class="glass-card"><div class="section-header">3. Student Demographics & Admission</div>', unsafe_allow_html=True)
        age = st.number_input("Age at Enrollment", min_value=17, max_value=70, value=20)

        admission_scale = st.radio(
            "Admission Score Format",
            options=["Malaysia UPU Merit (0.00 - 100.00%)", "Original UCI Admission Grade (0 - 200)"],
            horizontal=False
        )

        if admission_scale == "Malaysia UPU Merit (0.00 - 100.00%)":
            upu_merit = st.number_input("UPU Merit Score (%)", min_value=0.00, max_value=100.00, value=72.00, step=0.50)
            converted_admission = upu_merit * 2.0
            st.caption(f"Approx. UCI Model Equivalent: **{converted_admission:.2f} / 200.00**")
        else:
            converted_admission = st.number_input("Admission Grade (0 - 200 Scale)", min_value=0.0, max_value=200.0, value=130.0, step=1.0)

        gender = st.selectbox("Gender", options=[1, 0], format_func=lambda x: "Male" if x == 1 else "Female")
        displaced = st.selectbox(
            "Displaced (Living Away from Home)?",
            options=[1, 0],
            format_func=lambda x: "Yes (Hostel / Off-Campus)" if x == 1 else "No (Living with Family)"
        )
        st.markdown('</div>', unsafe_allow_html=True)

    input_data = defaults.copy()
    input_data["Curricular units 1st sem (enrolled)"] = enrolled_units
    input_data["Curricular units 1st sem (approved)"] = approved_units
    input_data["Curricular units 1st sem (grade)"] = converted_grade
    input_data["Curricular units 1st sem (evaluations)"] = eval_units
    input_data["Tuition fees up to date"] = tuition_up_to_date
    input_data["Scholarship holder"] = scholarship
    input_data["Debtor"] = debtor
    input_data["Age at enrollment"] = age
    input_data["Admission grade"] = converted_admission
    input_data["Gender"] = gender
    input_data["Displaced"] = displaced

    input_df = pd.DataFrame([input_data])[feature_names]
    pred_idx = model.predict(input_df)[0]
    pred_label = class_names[pred_idx]
    probs = model.predict_proba(input_df)[0]
    base_dropout_risk = probs[dropout_idx] * 100
    base_risk_tier = get_risk_tier(base_dropout_risk, high_risk_threshold=50.0)

    st.markdown("---")
    res_col1, res_col2 = st.columns([1.1, 1.4], gap="large")

    with res_col1:
        st.markdown("### 1. Current Student Risk Assessment")
        if base_dropout_risk >= 75.0:
            st.error(f"**{base_risk_tier.upper()}: {pred_label.upper()} ({base_dropout_risk:.1f}% Risk)**")
        elif base_dropout_risk >= 50.0:
            st.error(f"**{base_risk_tier.upper()}: {pred_label.upper()} ({base_dropout_risk:.1f}% Risk)**")
        elif base_dropout_risk >= 30.0:
            st.warning(f"**{base_risk_tier.upper()}: {pred_label.upper()} ({base_dropout_risk:.1f}% Dropout Risk)**")
        else:
            st.success(f"**{base_risk_tier.upper()}: {pred_label.upper()} ({probs[graduate_idx]*100:.1f}% Graduate Prob.)**")

        st.markdown("**Tailored Advisor Action & Sem 2 Credit-Load Plan:**")
        pass_rate = (approved_units / enrolled_units * 100) if enrolled_units > 0 else 0
        if pass_rate < 60:
            st.markdown(f"- 📉 **Sem 2 Credit Load Advice:** Student only passed {approved_units}/{enrolled_units} units ({pass_rate:.0f}%). Recommend capping Semester 2 load at **4–5 core courses** to prevent academic overload.")
        else:
            st.markdown(f"- 📈 **Sem 2 Credit Load Advice:** Healthy pass rate ({pass_rate:.0f}%). Student can proceed with standard **6-course** load.")

        if base_dropout_risk >= 75.0:
            st.markdown("- 🚨 **Escalation Alert:** Risk exceeds 75% critical threshold. Trigger immediate Dean/HEP review and emergency counseling.")
        if tuition_up_to_date == 0 or debtor == 1:
            st.markdown("- 💰 **Financial Intervention:** Refer student to Campus Bursary / Zakat / Financial Aid unit to resolve overdue fees or debt.")
        if approved_units < enrolled_units or converted_grade < 11.0:
            st.markdown("- 📚 **Academic Intervention:** Enroll student in peer-assisted tutoring and schedule bi-weekly advisor check-ins.")

    with res_col2:
        st.markdown("### 2. Outcome Probability Breakdown")
        prob_df = pd.DataFrame({
            "Outcome": class_names,
            "Probability (%)": [round(p * 100, 2) for p in probs]
        }).set_index("Outcome")
        st.bar_chart(prob_df, color="#2ee59d")

    # WHAT-IF INTERVENTION SIMULATOR
    st.markdown("---")
    st.markdown('<div class="glass-card"><div class="section-header">3. Interactive "What-If" Intervention Simulator</div>', unsafe_allow_html=True)
    st.write("Adjust the sliders and checkboxes below to simulate how targeted interventions reduce this student's dropout probability:")

    sim_c1, sim_c2, sim_c3 = st.columns(3)
    with sim_c1:
        sim_tuition = st.checkbox("Simulate: Tuition Fees Settled & Debt Cleared", value=False)
    with sim_c2:
        sim_units = st.slider("Simulate: Additional Approved Units (+Units)", min_value=0, max_value=6, value=0)
    with sim_c3:
        sim_grade_boost = st.slider("Simulate: Grade Improvement (+UCI Points)", min_value=0.0, max_value=6.0, value=0.0, step=0.5)

    sim_data = input_data.copy()
    if sim_tuition:
        sim_data["Tuition fees up to date"] = 1
        sim_data["Debtor"] = 0
    sim_data["Curricular units 1st sem (approved)"] = min(enrolled_units, approved_units + sim_units)
    sim_data["Curricular units 1st sem (grade)"] = min(20.0, converted_grade + sim_grade_boost)

    sim_df = pd.DataFrame([sim_data])[feature_names]
    sim_probs = model.predict_proba(sim_df)[0]
    sim_dropout_risk = sim_probs[dropout_idx] * 100
    delta_risk = sim_dropout_risk - base_dropout_risk
    sim_risk_tier = get_risk_tier(sim_dropout_risk, high_risk_threshold=50.0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Original Dropout Risk", f"{base_dropout_risk:.2f}%", delta=base_risk_tier, delta_color="off")
    m2.metric("Simulated Dropout Risk", f"{sim_dropout_risk:.2f}%", delta=f"{delta_risk:.2f}% ({sim_risk_tier})", delta_color="inverse")
    m3.metric("Simulated Outcome", class_names[model.predict(sim_df)[0]])
    st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 2: BATCH CSV RISK TRIAGE, THRESHOLD TUNER & AUTO-GENERATED ADVISOR MEMO
# ==============================================================================
elif st.session_state.active_page == "Batch Triage & Auto-Memo":
    st.markdown('<div class="glass-card"><div class="section-header">1. Batch Cohort Screening & Decision Threshold Tuner</div>', unsafe_allow_html=True)
    st.write("Screen an entire intake cohort and adjust the **High Risk Sensitivity Threshold** to balance counselor workload against dropout detection.")

    col_up1, col_up2 = st.columns([2, 1])
    with col_up1:
        uploaded_file = st.file_uploader("Upload Student CSV File (UCI Schema)", type=["csv"])
    with col_up2:
        st.markdown("**Quick Demo Cohort:**")
        use_sample = st.checkbox("Load sample cohort from local data.csv (First 150 students)", value=True)

    batch_df = None
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file, sep=";")
    elif use_sample:
        local_df = load_local_dataset()
        if local_df is not None:
            batch_df = local_df.head(150).copy()

    if batch_df is not None:
        batch_df.columns = batch_df.columns.str.strip()
        missing_cols = [c for c in feature_names if c not in batch_df.columns]
        if missing_cols:
            st.error(f"Missing required columns in CSV: {missing_cols}")
        else:
            alert_threshold = st.slider(
                "🎚️ High-Risk Dropout Alert Threshold (% Risk)",
                min_value=30, max_value=74, value=50, step=5,
                help="Students scoring >= this threshold (up to 74.9%) are flagged as '⚠️ High Risk'. Scores >= 75.0% are always flagged as '🚨 Critical Priority'."
            )

            X_batch = batch_df[feature_names]
            preds = model.predict(X_batch)
            probs = model.predict_proba(X_batch)
            risk_pct = np.round(probs[:, dropout_idx] * 100, 2)

            output_df = pd.DataFrame({
                "Student ID": [f"STU-{1001 + i}" for i in range(len(batch_df))],
                "Course Code": batch_df["Course"].values,
                "Age": batch_df["Age at enrollment"].values,
                "Sem 1 Enrolled": batch_df["Curricular units 1st sem (enrolled)"].values,
                "Sem 1 Approved": batch_df["Curricular units 1st sem (approved)"].values,
                "Sem 1 Grade (UCI)": np.round(batch_df["Curricular units 1st sem (grade)"].values, 2),
                "Tuition Paid": batch_df["Tuition fees up to date"].values,
                "Debtor": batch_df["Debtor"].values,
                "Model Class": [class_names[i] for i in preds],
                "Dropout Risk (%)": risk_pct
            })

            output_df["Triage Status"] = [get_risk_tier(r, alert_threshold) for r in risk_pct]
            output_df = output_df.sort_values(by="Dropout Risk (%)", ascending=False).reset_index(drop=True)

            # 4-Tier Summary Metrics
            critical_count = (output_df["Dropout Risk (%)"] >= 75.0).sum()
            high_count = ((output_df["Dropout Risk (%)"] >= alert_threshold) & (output_df["Dropout Risk (%)"] < 75.0)).sum()
            watch_count = ((output_df["Dropout Risk (%)"] >= 30.0) & (output_df["Dropout Risk (%)"] < alert_threshold)).sum()
            safe_count = (output_df["Dropout Risk (%)"] < 30.0).sum()

            t1, t2, t3, t4 = st.columns(4)
            t1.metric("🚨 Critical Priority (≥ 75%)", f"{critical_count} students")
            t2.metric(f"⚠️ High Risk ({alert_threshold}% – 74.9%)", f"{high_count} students")
            t3.metric(f"🟡 Moderate Watchlist (30% – {alert_threshold - 0.1:.1f}%)", f"{watch_count} students")
            t4.metric("🟢 Low Risk (< 30%)", f"{safe_count} students")

            filter_high = st.checkbox("Filter Table: Show High Risk & Critical Priority Only", value=False)
            display_df = output_df[output_df["Dropout Risk (%)"] >= alert_threshold] if filter_high else output_df

            st.dataframe(display_df, use_container_width=True, height=280)

            csv_export = display_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="⬇️ Download Screened Student List (CSV)",
                data=csv_export,
                file_name="at_risk_students_triage.csv",
                mime="text/csv",
                type="primary"
            )
            st.markdown('</div>', unsafe_allow_html=True)

            # Interactive Student Drill-Down & Auto-Generated Counseling Email
            st.markdown('<div class="glass-card"><div class="section-header">2. Student Drill-Down & Auto-Generated Advisor Counseling Email</div>', unsafe_allow_html=True)
            st.write("Select any student from the screened list above to inspect their risk triggers and generate a ready-to-send counseling invitation email:")

            selected_id = st.selectbox("Select Student ID to Inspect", options=output_df["Student ID"].tolist())
            stu_row = output_df[output_df["Student ID"] == selected_id].iloc[0]

            d_col1, d_col2 = st.columns([1, 1.5], gap="large")
            with d_col1:
                st.markdown(f"**Profile Summary: {stu_row['Student ID']}**")
                st.markdown(f"- **Dropout Risk Score:** `{stu_row['Dropout Risk (%)']}%` ({stu_row['Triage Status']})")
                st.markdown(f"- **Sem 1 Approved / Enrolled:** `{stu_row['Sem 1 Approved']} / {stu_row['Sem 1 Enrolled']} units`")
                st.markdown(f"- **Sem 1 Grade (UCI):** `{stu_row['Sem 1 Grade (UCI)']} / 20.00`")
                st.markdown(f"- **Tuition Paid on Time:** `{'Yes' if stu_row['Tuition Paid'] == 1 else 'No (Overdue)'}`")
                st.markdown(f"- **Debtor Status:** `{'Yes' if stu_row['Debtor'] == 1 else 'No'}`")

            with d_col2:
                reasons = []
                support_items = []
                if stu_row["Sem 1 Approved"] < stu_row["Sem 1 Enrolled"]:
                    reasons.append(f"passing {stu_row['Sem 1 Approved']} out of {stu_row['Sem 1 Enrolled']} registered units in Semester 1")
                    support_items.append("reviewing your Semester 2 credit load and arranging peer tutoring support")
                if stu_row["Tuition Paid"] == 0 or stu_row["Debtor"] == 1:
                    reasons.append("outstanding tuition fee/account balance records")
                    support_items.append("connecting you with the Student Financial Aid / Bursary unit to discuss installment or Zakat assistance")
                if not reasons:
                    reasons.append("routine Semester 1 academic transition progress")
                    support_items.append("planning your Semester 2 study targets")

                reason_text = " and ".join(reasons)
                support_text = " as well as ".join(support_items)

                email_draft = (
                    f"Subject: Academic Advising Check-In & Support Invitation ({stu_row['Student ID']} — {stu_row['Triage Status']})\n\n"
                    f"Dear Student ({stu_row['Student ID']}),\n\n"
                    f"I hope you are preparing well for the upcoming semester. Following our end-of-Semester-1 academic review "
                    f"(Risk Tier: {stu_row['Triage Status']} | Score: {stu_row['Dropout Risk (%)']}%), "
                    f"I would like to invite you for a brief 15-minute advising session regarding {reason_text}.\n\n"
                    f"Our goal is to support your academic progress early by {support_text}. "
                    f"Please reply to this email with your available slot this week so we can arrange a quick meeting.\n\n"
                    f"Best regards,\n"
                    f"Academic Advisor\n"
                    f"Faculty of Computer and Mathematical Sciences"
                )
                st.text_area("Auto-Generated Counseling Email Draft (Ready to Copy)", value=email_draft, height=220)
            st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 3: COHORT & GRADUATE BENCHMARK GAP ANALYTICS
# ==============================================================================
elif st.session_state.active_page == "Cohort & Benchmark Gap":
    df_eda = load_local_dataset()
    if df_eda is None:
        st.warning("Local 'data.csv' not found. Please run 'python train_experiments.py' first to download the dataset.")
    else:
        st.markdown('<div class="glass-card"><div class="section-header">1. Interactive Cohort Filter vs. Successful Graduate Benchmark</div>', unsafe_allow_html=True)
        st.write("Filter any student subgroup below to compare their Semester 1 performance and dropout rate against the **Successful Graduate Benchmark**.")

        f1, f2, f3 = st.columns(3)
        with f1:
            tuition_filter = st.selectbox("Tuition Fee Status", ["All Students", "Paid on Time (1)", "Overdue (0)"])
        with f2:
            scholar_filter = st.selectbox("Scholarship Status", ["All Students", "Scholarship Holder (1)", "Non-Scholarship (0)"])
        with f3:
            age_range = st.slider("Age at Enrollment Range", int(df_eda["Age at enrollment"].min()), int(df_eda["Age at enrollment"].max()), (17, 45))

        filtered = df_eda[
            (df_eda["Age at enrollment"] >= age_range[0]) &
            (df_eda["Age at enrollment"] <= age_range[1])
        ]
        if tuition_filter == "Paid on Time (1)":
            filtered = filtered[filtered["Tuition fees up to date"] == 1]
        elif tuition_filter == "Overdue (0)":
            filtered = filtered[filtered["Tuition fees up to date"] == 0]

        if scholar_filter == "Scholarship Holder (1)":
            filtered = filtered[filtered["Scholarship holder"] == 1]
        elif scholar_filter == "Non-Scholarship (0)":
            filtered = filtered[filtered["Scholarship holder"] == 0]

        grad_df = df_eda[df_eda["Target"] == "Graduate"]
        grad_avg_units = grad_df["Curricular units 1st sem (approved)"].mean()
        grad_avg_grade = grad_df["Curricular units 1st sem (grade)"].mean()

        total_n = len(filtered)
        dropout_rate = (filtered["Target"] == "Dropout").mean() * 100 if total_n > 0 else 0
        avg_approved = filtered["Curricular units 1st sem (approved)"].mean() if total_n > 0 else 0
        avg_grade = filtered["Curricular units 1st sem (grade)"].mean() if total_n > 0 else 0

        unit_gap = avg_approved - grad_avg_units
        grade_gap = avg_grade - grad_avg_grade

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtered Subgroup Size", f"{total_n:,} students")
        k2.metric("Subgroup Dropout Rate", f"{dropout_rate:.1f}%", delta=f"{dropout_rate - 32.12:.1f}% vs Overall", delta_color="inverse")
        k3.metric("Avg Approved Units", f"{avg_approved:.2f}", delta=f"{unit_gap:.2f} vs Grad Benchmark")
        k4.metric("Avg Sem 1 Grade (UCI)", f"{avg_grade:.2f}", delta=f"{grade_gap:.2f} vs Grad Benchmark")
        st.markdown('</div>', unsafe_allow_html=True)

        c_left, c_right = st.columns(2, gap="medium")
        with c_left:
            st.markdown('<div class="glass-card"><div class="section-header">2. Outcome Breakdown in Selected Subgroup</div>', unsafe_allow_html=True)
            outcome_counts = filtered["Target"].value_counts()
            st.bar_chart(outcome_counts, color="#2ee59d")
            st.markdown('</div>', unsafe_allow_html=True)

        with c_right:
            st.markdown('<div class="glass-card"><div class="section-header">3. Subgroup vs. Graduate Benchmark Comparison</div>', unsafe_allow_html=True)
            bench_df = pd.DataFrame({
                "Metric": ["Avg Approved Units (Sem 1)", "Avg Grade Score (0-20)"],
                "Selected Subgroup": [round(avg_approved, 2), round(avg_grade, 2)],
                "Graduate Benchmark": [round(grad_avg_units, 2), round(grad_avg_grade, 2)]
            }).set_index("Metric")
            st.bar_chart(bench_df)
            st.markdown('</div>', unsafe_allow_html=True)

# ==============================================================================
# PAGE 4: LIVE FEATURE ABLATION SANDBOX & EXPERIMENT AUDIT HUB
# ==============================================================================
elif st.session_state.active_page == "Live Ablation & Audit Hub":
    st.markdown('<div class="glass-card"><div class="section-header">1. Interactive "Live Feature Group Ablation" Sandbox</div>', unsafe_allow_html=True)
    st.write("Test our core research hypothesis live: toggle feature groups on or off below to see how removing financial or demographic context degrades **Dropout Recall** and **Macro F1**.")

    df_live = load_local_dataset()
    if df_live is not None:
        g_col1, g_col2, g_col3, g_col4 = st.columns(4)
        with g_col1:
            use_sem1 = st.checkbox("Sem 1 Academic Units & Grades (6 cols)", value=True, disabled=True)
        with g_col2:
            use_fin = st.checkbox("Financial & Tuition Status (3 cols)", value=True)
        with g_col3:
            use_demo = st.checkbox("Demographics & Admission (11 cols)", value=True)
        with g_col4:
            use_macro = st.checkbox("Parental & Macro-Economic (10 cols)", value=True)

        if st.button("⚡ Run Live Ablation Experiment", type="primary"):
            sem1_cols = [c for c in feature_names if "1st sem" in c.lower()]
            fin_cols = ["Tuition fees up to date", "Scholarship holder", "Debtor"]
            macro_cols = [
                "Mother's qualification", "Father's qualification", "Mother's occupation",
                "Father's occupation", "Unemployment rate", "Inflation rate", "GDP",
                "Educational special needs", "International", "Curricular units 1st sem (without evaluations)"
            ]
            macro_cols = [c for c in macro_cols if c in feature_names]
            demo_cols = [c for c in feature_names if c not in sem1_cols + fin_cols + macro_cols]

            selected_cols = list(sem1_cols)
            if use_fin:
                selected_cols += fin_cols
            if use_demo:
                selected_cols += demo_cols
            if use_macro:
                selected_cols += macro_cols
            selected_cols = list(dict.fromkeys(selected_cols))

            with st.spinner(f"Training balanced Random Forest on {len(selected_cols)} selected features..."):
                X_sub = df_live[selected_cols]
                y_sub = df_live["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2}).values
                X_tr, X_te, y_tr, y_te = train_test_split(X_sub, y_sub, test_size=0.20, random_state=42, stratify=y_sub)

                clf = RandomForestClassifier(n_estimators=100, max_depth=14, class_weight="balanced", random_state=42, n_jobs=-1)
                clf.fit(X_tr, y_tr)
                y_p = clf.predict(X_te)

                acc_live = accuracy_score(y_te, y_p)
                f1_live = f1_score(y_te, y_p, average="macro")
                rec_live = recall_score(y_te, y_p, labels=[0], average="macro")

                l1, l2, l3, l4 = st.columns(4)
                l1.metric("Active Features", f"{len(selected_cols)} / {len(feature_names)}")
                l2.metric("Test Accuracy", f"{acc_live:.4f}")
                l3.metric("Macro F1-Score", f"{f1_live:.4f}")
                l4.metric("Dropout Recall", f"{rec_live:.4f}", delta=f"{(rec_live - 0.6761):.4f} vs Full Model")
    st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card"><div class="section-header">2. Official Stratified 5-Fold Cross-Validation Summary (Training Set)</div>', unsafe_allow_html=True)
    cv_path = os.path.join("output_figures", "cv_results.csv")
    if os.path.exists(cv_path):
        st.dataframe(pd.read_csv(cv_path), use_container_width=True)
    else:
        st.info("Run 'python train_experiments.py' to populate CV comparison results.")
    st.markdown('</div>', unsafe_allow_html=True)

    col_a1, col_a2 = st.columns(2, gap="medium")
    with col_a1:
        st.markdown('<div class="glass-card"><div class="section-header">3. Untouched Test Set Evaluation</div>', unsafe_allow_html=True)
        test_path = os.path.join("output_figures", "final_test_results.csv")
        if os.path.exists(test_path):
            st.dataframe(pd.read_csv(test_path), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with col_a2:
        st.markdown('<div class="glass-card"><div class="section-header">4. Official Feature Group Ablation Study</div>', unsafe_allow_html=True)
        abl_path = os.path.join("output_figures", "ablation_results.csv")
        if os.path.exists(abl_path):
            st.dataframe(pd.read_csv(abl_path), use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="glass-card"><div class="section-header">5. Visual Error Analysis & Top Predictors</div>', unsafe_allow_html=True)
    img_c1, img_c2 = st.columns(2, gap="medium")
    with img_c1:
        cm_img = os.path.join("output_figures", "best_model_cm.png")
        if os.path.exists(cm_img):
            st.image(cm_img, caption="Confusion Matrix on Untouched Test Set", use_container_width=True)
    with img_c2:
        fi_img = os.path.join("output_figures", "5_feature_importance.png")
        if os.path.exists(fi_img):
            st.image(fi_img, caption="Top 10 Most Important Features (Tuned Random Forest)", use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)