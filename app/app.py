# app.py
import streamlit as st
import pandas as pd
from datetime import datetime, timedelta
from solver import generate_timetable
from pdf_generator import generate_batch_timetables_pdf

st.set_page_config(page_title="AI Timetable Generator", layout="wide")

def build_slot_time_map(start_time_str: str, slot_duration: float, slots_per_day: int):
    fmt = "%H:%M"
    start_dt = datetime.strptime(start_time_str, fmt)
    slot_map = {}
    for i in range(slots_per_day):
        slot_start = start_dt + timedelta(hours=i * slot_duration)
        slot_end = slot_start + timedelta(hours=slot_duration)
        slot_map[i] = f"{slot_start.strftime('%H:%M')}–{slot_end.strftime('%H:%M')}"
    return slot_map


# --- UI ---
st.title("AI-Based Timetable Generator")
st.caption("Hybrid CSP + GA Timetable System")
st.markdown("---")

st.header("📘 Step 1: Upload Input Files")
col1, col2, col3 = st.columns(3)
with col1:
    courses_file = st.file_uploader("📘 Upload Courses CSV", type=["csv"])
with col2:
    batches_file = st.file_uploader("👥 Upload Batches CSV", type=["csv"])
with col3:
    rooms_file = st.file_uploader("🏫 Upload Rooms CSV", type=["csv"])

if courses_file:
    courses_df = pd.read_csv(courses_file)
    st.subheader("📄 Courses Preview")
    st.dataframe(courses_df.head(), use_container_width=True)

if batches_file:
    batch_df = pd.read_csv(batches_file)
    st.subheader("👥 Batches Preview")
    st.dataframe(batch_df.head(), use_container_width=True)

if rooms_file:
    rooms_df = pd.read_csv(rooms_file)
    st.subheader("🏫 Rooms Preview")
    st.dataframe(rooms_df.head(), use_container_width=True)
    rooms_df.columns = rooms_df.columns.str.lower()

st.markdown("---")
st.header("⚙️ Step 2: Configuration")

col1, col2, col3 = st.columns(3)
with col1:
    working_days = st.multiselect("Working Days", ["Mon","Tue","Wed","Thu","Fri","Sat"], default=["Mon","Tue","Wed","Thu","Fri"])
with col2:
    slots_per_day = st.number_input("Number of Slots per Day", 4, 12, 8)
with col3:
    slot_duration = st.selectbox("Slot Duration (hours)", [1, 1.5, 2], index=0)

st.markdown("### ⏰ Timing Preferences")
start_time_options = [f"{h:02d}:00" for h in range(7,19)]
lunch_time_options = [f"{h:02d}:00" for h in range(11,21)]
col1, col2, col3 = st.columns(3)
with col1:
    start_time_str = st.selectbox("Class Start Time", start_time_options, index=2)
with col2:
    include_lunch = st.checkbox("Include Lunch Break", value=True)
with col3:
    if include_lunch:
        lunch_start_times = st.multiselect("Possible Lunch Start Times", lunch_time_options, default=["12:00","13:00","14:00"])
    else:
        lunch_start_times = []

if include_lunch:
    lunch_duration = st.selectbox("Lunch Duration (hours)", [0.5, 1, 1.5, 2], index=1)
else:
    lunch_duration = 0

summary = f"🕘 Start: {start_time_str}, {slots_per_day} slots/day ({slot_duration} hr each). Days: {', '.join(working_days)}"
if include_lunch:
    summary += f" | 🍴 Lunch: {', '.join(lunch_start_times)} ({lunch_duration} hr)"
st.info(summary)
st.markdown("---")

st.header("🧮 Step 3: Generate Timetable")
generate_btn = st.button("🚀 Generate Timetable")

if generate_btn:
    missing = []
    if not courses_file: missing.append("Courses CSV")
    if not batches_file: missing.append("Batches CSV")
    if not rooms_file: missing.append("Rooms CSV")
    if missing:
        st.error(f"Please upload: {', '.join(missing)}")
    else:
        with st.spinner("Running CSP + GA optimizer..."):
            timetable, lunch_map = generate_timetable(
                courses_df, rooms_df, batch_df,
                working_days, slots_per_day, slot_duration,
                start_time_str, lunch_start_times, lunch_duration
            )
            if timetable.empty:
                st.error("❌ No feasible timetable found.")
            else:
                st.success("✅ Timetable generated successfully!")

                slot_time_map = build_slot_time_map(start_time_str, slot_duration, slots_per_day)
                if "Slot" in timetable.columns:
                    timetable["Time"] = timetable["Slot"].map(slot_time_map)

                st.dataframe(timetable, use_container_width=True)

                # CSV download
                st.download_button(
                    "⬇️ Download Timetable (CSV)",
                    timetable.to_csv(index=False),
                    file_name="timetable.csv",
                    mime="text/csv"
                )

                # PDF generation & download
                pdf_path = generate_batch_timetables_pdf(
                    timetable,
                    save_path="output/timetable.pdf",
                    # working_days=working_days,
                    # slot_time_map=slot_time_map
                )

                with open(pdf_path, "rb") as f:
                    st.download_button(
                        "⬇️ Download Timetable (PDF)",
                        f,
                        file_name="timetable.pdf",
                        mime="application/pdf"
                    )

st.markdown("---")
st.caption("© 2025 AI Timetable Generator | CSP + GA Optimized")
