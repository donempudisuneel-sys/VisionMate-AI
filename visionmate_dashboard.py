

# ==================================================
# AUTOMATIC CAMERA AND MICROPHONE
# ==================================================

st.markdown("---")
st.header("📷 VisionMate Live Assistant")
st.write(
    "Start the camera and allow microphone access. "
    "VisionMate will listen for your voice and identify "
    "your spoken language automatically."
)

try:
    webrtc_streamer(
        key="visionmate-automatic-assistant",
        video_processor_factory=lambda: VisionMateCamera(service),
        audio_processor_factory=lambda: VisionMateAudio(service),
        media_stream_constraints={"video": True, "audio": True},
        async_processing=True
    )
except Exception as error:
    st.error(f"Camera or microphone error: {error}")


# ==================================================
# PLAY GENERATED VOICE IN THE USER'S BROWSER
# ==================================================

@st.fragment(run_every=1)
def play_visionmate_audio():
    try:
        audio_bytes = service.audio_output_queue.get_nowait()
    except queue.Empty:
        return

    st.audio(audio_bytes, format="audio/mp3", autoplay=True)


play_visionmate_audio()


# ==================================================
# LANGUAGE STATUS
# ==================================================

st.markdown("### 🌍 Automatic Language Recognition")
st.success(f"Current response language: {service.get_language()}")
st.caption(
    "The language is updated when Whisper recognises speech. "
    "Recognition uses the local Whisper model after its first download."
)


# ==================================================
# ASK VISIONMATE
# ==================================================

st.markdown("---")
st.header("🗣️ Ask VisionMate")

if st.button("🔊 What is in front of me?"):
    service.speak(service.get_scene())

if st.button("🔁 Repeat Scene Description"):
    service.speak(service.get_scene())

st.markdown("### 👀 Current Scene")
st.write(service.get_scene())


# ==================================================
# DETECTION DASHBOARD
# ==================================================

st.markdown("---")
st.header("📊 VisionMate Detection Dashboard")
df = load_detection_log()

if df.empty:
    st.info(
        "No saved detection records are available yet. "
        "Start the camera to test live object detection."
    )
else:
    total_detections = len(df)
    people_count = (df["object"].str.lower() == "person").sum()
    vehicle_count = df["object"].str.lower().isin(
        HIGH_PRIORITY_OBJECTS
    ).sum()
    other_count = total_detections - people_count - vehicle_count

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Log Records", total_detections)
    col2.metric("People", int(people_count))
    col3.metric("Vehicle Objects", int(vehicle_count))
    col4.metric("Other Objects", int(other_count))

    st.markdown("### Object Detection Summary")
    st.bar_chart(df["object"].value_counts())

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Detection Positions")
        st.bar_chart(df["position"].value_counts())
    with col2:
        st.markdown("### Detection Priorities")
        st.bar_chart(df["priority"].value_counts())

    st.markdown("### Recent Detection Records")
    st.dataframe(df.tail(25), width="stretch")

    csv_data = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Detection Records",
        data=csv_data,
        file_name="visionmate_detection_records.csv",
        mime="text/csv"
    )
# -------------------- Footer --------------------

st.markdown("---")

st.caption(
    "VisionMate AI | Educational prototype. "
    "Object labels and image positions are approximate. "
    "This prototype is not a certified navigation or "
    "collision-avoidance system."
)
