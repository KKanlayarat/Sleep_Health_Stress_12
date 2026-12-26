import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib

st.set_page_config(
    page_title="Sleep, Stress & Longevity Dashboard",
    page_icon="🌙",
    layout="wide"
)

@st.cache_data
def load_data():
    sleep_df = pd.read_csv("cleaned_sleep_data.csv")
    life_df = pd.read_csv("Life Expectancy Data.csv")
    life_df.columns = life_df.columns.str.strip()
    th_life = life_df[life_df["Country"] == "Thailand"].sort_values("Year").copy()
    th_life.loc[th_life["Adult Mortality"] < 50, "Adult Mortality"] = np.nan
    th_life.loc[th_life["BMI"] < 10, "BMI"] = np.nan
    th_life["Adult Mortality"] = th_life["Adult Mortality"].interpolate()
    th_life["BMI"] = th_life["BMI"].interpolate()
    return sleep_df, th_life

@st.cache_resource
def load_model():
    return joblib.load("stress_model.pkl")

sleep_df, th_life = load_data()

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    model_loaded = False
    model_error = str(e)

# Sidebar Filters
st.sidebar.header("ตัวกรองข้อมูล (Filters)")
gender_filter = st.sidebar.multiselect(
    "เพศ (Gender)",
    options=sleep_df["Gender"].unique(),
    default=sleep_df["Gender"].unique()
)
occ_filter = st.sidebar.multiselect(
    "อาชีพ (Occupation)",
    options=sorted(sleep_df["Occupation"].unique()),
    default=sorted(sleep_df["Occupation"].unique())
)
age_range = st.sidebar.slider(
    "ช่วงอายุ (Age)",
    int(sleep_df["Age"].min()),
    int(sleep_df["Age"].max()),
    (int(sleep_df["Age"].min()), int(sleep_df["Age"].max()))
)

filtered_df = sleep_df[
    (sleep_df["Gender"].isin(gender_filter)) &
    (sleep_df["Occupation"].isin(occ_filter)) &
    (sleep_df["Age"].between(age_range[0], age_range[1]))
]

# Header
st.title("🌙 Dashboard: พฤติกรรม ไลฟ์สไตล์ ความเครียด การนอน และอายุขัย")
st.caption("Mini Project 1: Data Visualization and Analytics | วิเคราะห์ข้อมูลเพื่อกลุ่มวัยทำงานและนักวิเคราะห์ด้านสุขภาพ")

tab1, tab2, tab3 = st.tabs([
    "📊 ภาพรวมและกราฟวิเคราะห์",
    "🇹🇭 แนวโน้มอายุขัยไทย",
    "🔮 พยากรณ์ความเสี่ยงความเครียด"
])

with tab1:
    # KPI Cards
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("จำนวนกลุ่มตัวอย่าง", f"{len(filtered_df):,} คน")
    c2.metric("ชั่วโมงนอนเฉลี่ย", f"{filtered_df['Sleep Duration'].mean():.2f} ชม.")
    c3.metric("คุณภาพการนอนเฉลี่ย", f"{filtered_df['Quality of Sleep'].mean():.2f} / 10")
    c4.metric("ระดับความเครียดเฉลี่ย", f"{filtered_df['Stress Level'].mean():.2f} / 10")

    st.divider()
    col_l, col_r = st.columns(2)

    with col_l:
        fig_box = px.box(
            filtered_df, x="Stress_Risk", y="Sleep Duration", color="Stress_Risk",
            category_orders={"Stress_Risk": ["Low", "Medium", "High"]},
            title="ระยะเวลาการนอนจำแนกตามระดับความเสี่ยงความเครียด"
        )
        st.plotly_chart(fig_box, use_container_width=True)

    with col_r:
        occ_summary = filtered_df.groupby("Occupation", as_index=False)[["Stress Level", "Sleep Duration"]].mean()
        fig_bar = px.bar(
            occ_summary.sort_values("Stress Level", ascending=False),
            x="Occupation", y="Stress Level", color="Sleep Duration",
            title="ระดับความเครียดเฉลี่ยแยกตามอาชีพ"
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    fig_scatter = px.scatter(
        filtered_df, x="Sleep Duration", y="Quality of Sleep",
        color="Stress_Risk", size="Physical Activity Level",
        hover_data=["Age", "Occupation", "Heart Rate", "Daily Steps"],
        title="ความสัมพันธ์ระหว่างชั่วโมงการนอน คุณภาพการนอน และกิจกรรมทางกาย"
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

with tab2:
    st.subheader("แนวโน้มอายุขัยเฉลี่ยของประเทศไทย (ปี 2000–2015)")
    fig_line = px.line(
        th_life, x="Year", y="Life expectancy", markers=True,
        title="Thailand Life Expectancy (Years)"
    )
    st.plotly_chart(fig_line, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_mort = px.bar(
            th_life, x="Year", y="Adult Mortality",
            title="อัตราการเสียชีวิตในวัยผู้ใหญ่ (Adult Mortality)"
        )
        st.plotly_chart(fig_mort, use_container_width=True)
    with col_b:
        fig_bmi = px.line(
            th_life, x="Year", y="BMI", markers=True,
            title="ค่า BMI เฉลี่ยของประเทศไทย (หลังแก้ไขค่าผิดปกติ)"
        )
        st.plotly_chart(fig_bmi, use_container_width=True)

with tab3:
    st.subheader("ระบบพยากรณ์ระดับความเสี่ยงความเครียดจากพฤติกรรมประจำวัน")
    if not model_loaded:
        st.error(f"ไม่พบไฟล์ stress_model.pkl หรือโหลดโมเดลไม่สำเร็จ: {model_error}")
    else:
        with st.form("predict_form"):
            p1, p2, p3 = st.columns(3)
            with p1:
                in_gender = st.selectbox("เพศ", sorted(sleep_df["Gender"].unique()))
                in_age = st.number_input("อายุ", min_value=18, max_value=80, value=30)
                in_occ = st.selectbox("อาชีพ", sorted(sleep_df["Occupation"].unique()))
                in_bmi = st.selectbox("เกณฑ์ BMI", sorted(sleep_df["BMI Category"].unique()))
            with p2:
                in_sleep_dur = st.slider("ชั่วโมงการนอนต่อคืน", 4.0, 10.0, 6.5, 0.1)
                in_sleep_qual = st.slider("คุณภาพการนอน (1–10)", 1, 10, 7)
                in_activity = st.slider("ระดับกิจกรรมทางกาย (นาที/วัน)", 20, 120, 45)
                in_steps = st.number_input("จำนวนก้าวต่อวัน", 1000, 20000, 6000, step=500)
            with p3:
                in_hr = st.number_input("อัตราการเต้นหัวใจ (bpm)", 50, 120, 72)
                in_sys = st.number_input("ความดันตัวบน (Systolic BP)", 90, 180, 120)
                in_dia = st.number_input("ความดันตัวล่าง (Diastolic BP)", 60, 120, 80)
                in_disorder = st.selectbox("ภาวะผิดปกติการนอน", sorted(sleep_df["Sleep Disorder"].fillna("None").astype(str).unique()))

            submitted = st.form_submit_button("ทำนายความเสี่ยงความเครียด")

        if submitted:
            input_df = pd.DataFrame([{
                "Gender": in_gender,
                "Age": in_age,
                "Occupation": in_occ,
                "Sleep Duration": in_sleep_dur,
                "Quality of Sleep": in_sleep_qual,
                "Physical Activity Level": in_activity,
                "BMI Category": in_bmi,
                "Heart Rate": in_hr,
                "Daily Steps": in_steps,
                "Systolic_BP": in_sys,
                "Diastolic_BP": in_dia,
                "Sleep Disorder": in_disorder
            }])
            pred = model.predict(input_df)[0]
            if pred == "Low":
                st.success(f"ผลการทำนาย: **ความเสี่ยงต่ำ (Low)** — พฤติกรรมการนอนและไลฟ์สไตล์อยู่ในเกณฑ์ดี")
            elif pred == "Medium":
                st.warning(f"ผลการทำนาย: **ความเสี่ยงปานกลาง (Medium)** — ควรเพิ่มเวลาพักผ่อนและกิจกรรมทางกาย")
            else:
                st.error(f"ผลการทำนาย: **ความเสี่ยงสูง (High)** — ควรปรับเวลานอน ลดความเครียดสะสม และติดตามสุขภาพใกล้ชิด")
