
import asyncio
import os
import queue
import re
import tempfile
import threading
import time
from pathlib import Path

import av
import edge_tts
import numpy as np
import pandas as pd
import streamlit as st
from faster_whisper import WhisperModel
from deep_translator import MyMemoryTranslator
from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    AudioProcessorBase
)


# ==================================================
# SETTINGS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
LOG_FILE = BASE_DIR / "reports" / "live_detection_log.txt"
MODEL_FILE = BASE_DIR / "yolov8n[1].pt"

HIGH_PRIORITY_OBJECTS = {
    "car", "truck", "bus", "motorcycle", "bicycle"
}

NORMAL_PRIORITY_OBJECTS = {
    "person", "dog", "cat", "horse"
}

# Language name: translation language, Edge TTS voice
LANGUAGES = {
    "English": ("english", "en-US-AriaNeural"),
    "Telugu": ("telugu", "te-IN-ShrutiNeural"),
    "Hindi": ("hindi", "hi-IN-SwaraNeural"),
    "Tamil": ("tamil", "ta-IN-PallaviNeural"),
    "Kannada": ("kannada", "kn-IN-SapnaNeural"),
    "Malayalam": ("malayalam", "ml-IN-SobhanaNeural"),
    "Finnish": ("finnish", "fi-FI-NooraNeural"),
    "French": ("french", "fr-FR-DeniseNeural"),
    "German": ("german", "de-DE-KatjaNeural"),
    "Spanish": ("spanish", "es-ES-ElviraNeural"),
    "Arabic": ("arabic", "ar-SA-ZariyahNeural"),
    "Chinese": ("chinese (simplified)", "zh-CN-XiaoxiaoNeural"),
    "Japanese": ("japanese", "ja-JP-NanamiNeural"),
    "Korean": ("korean", "ko-KR-SunHiNeural"),
    "Portuguese": ("portuguese", "pt-BR-FranciscaNeural"),
    "Italian": ("italian", "it-IT-ElsaNeural"),
    "Russian": ("russian", "ru-RU-SvetlanaNeural"),
    "Dutch": ("dutch", "nl-NL-ColetteNeural"),
    "Bengali": ("bengali", "bn-IN-TanishaaNeural"),
    "Urdu": ("urdu", "ur-PK-UzmaNeural"),
    "Marathi": ("marathi", "mr-IN-AarohiNeural"),
    "Gujarati": ("gujarati", "gu-IN-DhwaniNeural"),
    "Punjabi": ("punjabi", "pa-IN-VaaniNeural"),
    "Turkish": ("turkish", "tr-TR-EmelNeural"),
    "Swedish": ("swedish", "sv-SE-SofieNeural"),
    "Norwegian": ("norwegian", "nb-NO-PernilleNeural"),
    "Danish": ("danish", "da-DK-ChristelNeural"),
}

WHISPER_LANGUAGES = {
    "en": "English",
    "te": "Telugu",
    "hi": "Hindi",
    "ta": "Tamil",
    "kn": "Kannada",
    "ml": "Malayalam",
    "fi": "Finnish",
    "fr": "French",
    "de": "German",
    "es": "Spanish",
    "ar": "Arabic",
    "zh": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "it": "Italian",
    "ru": "Russian",
    "nl": "Dutch",
    "bn": "Bengali",
    "ur": "Urdu",
    "mr": "Marathi",
    "gu": "Gujarati",
    "pa": "Punjabi",
    "tr": "Turkish",
    "sv": "Swedish",
    "no": "Norwegian",
    "da": "Danish",
}


# ==================================================
# LOAD AI MODELS
# ==================================================

@st.cache_resource
def load_visionmate_model():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {MODEL_FILE}"
        )
    return YOLO(str(MODEL_FILE))


@st.cache_resource
def load_whisper_model():
    # First run downloads the lightweight multilingual model.
    return WhisperModel(
        "tiny",
        device="cpu",
        compute_type="int8"
    )


# ==================================================
# MULTILINGUAL VOICE SERVICE
# ==================================================

class VisionMateService:

    def __init__(self):
        self.voice_queue = queue.Queue()
        self.lock = threading.Lock()
        self.latest_scene = "The camera has not detected any objects yet."
        self.selected_language = "English"

        threading.Thread(
            target=self.voice_worker,
            daemon=True
        ).start()

    def set_language(self, language):
        if language not in LANGUAGES:
            language = "English"

        with self.lock:
            self.selected_language = language

    def get_language(self):
        with self.lock:
            return self.selected_language

    def set_scene(self, scene):
        with self.lock:
            self.latest_scene = scene

    def get_scene(self):
        with self.lock:
            return self.latest_scene

    def speak(self, text, language=None):
        if not text:
            return

        if language is None:
            language = self.get_language()

        self.voice_queue.put((text, language))

    def translate_text(self, text, language):
        if language == "English":
            return text

        target_language, _ = LANGUAGES[language]

        try:
            translated = MyMemoryTranslator(
                source="english",
                target=target_language
            ).translate(text)

            if translated:
                return translated

        except Exception as error:
            print("Translation error:", error)

        return None

    async def create_audio(self, text, voice, output_file):
        communication = edge_tts.Communicate(
            text=text,
            voice=voice
        )
        await communication.save(output_file)

    def speak_audio(self, text, language):
        target_language, voice = LANGUAGES[language]

        translated_text = self.translate_text(
            text,
            language
        )

        if not translated_text:
            print("Translation unavailable; speech skipped.")
            return

        audio_file = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".mp3",
                delete=False
            ) as temp:
                audio_file = temp.name

            asyncio.run(
                self.create_audio(
                    translated_text,
                    voice,
                    audio_file
                )
            )

            os.startfile(audio_file)
            time.sleep(2)

        except Exception as error:
            print("Voice error:", error)

        finally:
            if audio_file:
                time.sleep(1)
                try:
                    if os.path.exists(audio_file):
                        os.remove(audio_file)
                except OSError:
                    pass

    def voice_worker(self):
        while True:
            text, language = self.voice_queue.get()

            try:
                self.speak_audio(text, language)
            except Exception as error:
                print("Voice worker error:", error)
            finally:
                self.voice_queue.task_done()


@st.cache_resource
def get_visionmate_service():
    return VisionMateService()


# ==================================================
# SCENE DESCRIPTION
# ==================================================

def create_scene_description(objects):

    if not objects:
        return "No objects are currently visible."

    vehicles = []
    people_animals = []
    other_objects = []

    for item in objects:
        name = item["name"]
        position = item["position"]

        description = f"{name} on your {position}"

        if name in HIGH_PRIORITY_OBJECTS:
            vehicles.append(description)
        elif name in NORMAL_PRIORITY_OBJECTS:
            people_animals.append(description)
        else:
            other_objects.append(description)

    sentences = []

    if vehicles:
        sentences.append(
            "Please pay attention. "
            "Vehicle-related objects detected: "
            + ", ".join(vehicles) + "."
        )

    if people_animals:
        sentences.append(
            "People or animals detected: "
            + ", ".join(people_animals) + "."
        )

    if other_objects:
        sentences.append(
            "Other objects detected: "
            + ", ".join(other_objects) + "."
        )

    return " ".join(sentences)


# ==================================================
# LIVE CAMERA
# ==================================================

class VisionMateCamera(VideoProcessorBase):

    def __init__(self, service):
        self.service = service
        self.model = load_visionmate_model()
        self.pending_scene = ""
        self.pending_since = time.time()
        self.last_spoken_scene = ""
        self.last_spoken_time = 0

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        results = self.model.predict(
            image,
            conf=0.50,
            verbose=False
        )

        detected_objects = []

        if results and results[0].boxes is not None:

            for box in results[0].boxes:

                class_id = int(box.cls[0].item())
                name = self.model.names[class_id]

                x1, y1, x2, y2 = box.xyxy[0].tolist()

                image_width = image.shape[1]
                center_x = (x1 + x2) / 2

                if center_x < image_width / 3:
                    position = "left"
                elif center_x > image_width * 2 / 3:
                    position = "right"
                else:
                    position = "centre"

                detected_objects.append({
                    "name": name,
                    "position": position
                })

        annotated_image = results[0].plot()

        scene = create_scene_description(detected_objects)
        self.service.set_scene(scene)

        current_time = time.time()

        if scene != self.pending_scene:
            self.pending_scene = scene
            self.pending_since = current_time

        elif (
            scene != self.last_spoken_scene
            and current_time - self.pending_since >= 1.5
            and current_time - self.last_spoken_time >= 5
        ):
            self.service.speak(scene)
            self.last_spoken_scene = scene
            self.last_spoken_time = current_time

        return av.VideoFrame.from_ndarray(
            annotated_image,
            format="bgr24"
        )


# ==================================================
# AUTOMATIC MICROPHONE AND WHISPER
# ==================================================

class VisionMateAudio(AudioProcessorBase):

    def __init__(self, service):
        self.service = service
        self.audio_buffer = np.array([], dtype=np.float32)
        self.buffer_lock = threading.Lock()
        self.processing = False
        self.last_command_time = 0

        self.whisper = load_whisper_model()

    def process_speech(self, audio_data):

        try:
            segments, info = self.whisper.transcribe(
                audio_data,
                task="translate",
                language=None,
                beam_size=2,
                vad_filter=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.6,
                log_prob_threshold=-1.0,
                temperature=0.0
            )

            transcript = " ".join(
                segment.text.strip()
                for segment in segments
            ).strip()

            if not transcript:
                return

            detected_code = info.language
            detected_language = WHISPER_LANGUAGES.get(
                detected_code,
                "English"
            )

            # Automatically update the response language.
            self.service.set_language(detected_language)

            print(
                f"Recognised language: {detected_language}"
            )
            print(f"Voice command: {transcript}")

            command = transcript.lower()

            ask_commands = [
                "what is in front",
                "what do you see",
                "describe the scene",
                "tell me what is around",
                "what is ahead",
                "what can you see",
                "repeat the scene",
                "describe what you see"
            ]

            if any(word in command for word in ask_commands):

                if time.time() - self.last_command_time < 3:
                    return

                self.last_command_time = time.time()

                scene = self.service.get_scene()

                self.service.speak(
                    scene,
                    detected_language
                )

        except Exception as error:
            print("Speech recognition error:", error)

        finally:
            with self.buffer_lock:
                self.processing = False

    def recv(self, frames):

        for frame in frames:

            try:
                raw_audio = frame.to_ndarray()
                sample_rate = frame.sample_rate

                audio = np.asarray(raw_audio)

                if audio.ndim == 2:
                    if audio.shape[0] <= 2:
                        audio = audio.mean(axis=0)
                    else:
                        audio = audio.mean(axis=1)

                audio = audio.astype(np.float32)

                if np.issubdtype(raw_audio.dtype, np.integer):
                    audio /= 32768.0

                # Convert incoming audio to 16 kHz.
                if sample_rate != 16000:
                    old_positions = np.arange(len(audio))
                    new_length = int(
                        len(audio) * 16000 / sample_rate
                    )

                    if len(audio) > 1 and new_length > 0:
                        new_positions = np.linspace(
                            0,
                            len(audio) - 1,
                            new_length
                        )

                        audio = np.interp(
                            new_positions,
                            old_positions,
                            audio
                        ).astype(np.float32)

                with self.buffer_lock:

                    self.audio_buffer = np.concatenate(
                        (self.audio_buffer, audio)
                    )

                    # Process short speech segments.
                    if (
                        len(self.audio_buffer) >= 16000 * 4
                        and not self.processing
                    ):

                        speech_segment = self.audio_buffer.copy()

                        self.audio_buffer = np.array(
                            [],
                            dtype=np.float32
                        )

                        self.processing = True

                        threading.Thread(
                            target=self.process_speech,
                            args=(speech_segment,),
                            daemon=True
                        ).start()

            except Exception as error:
                print("Microphone processing error:", error)

        return frames


# ==================================================
# DASHBOARD DATA
# ==================================================

def load_detection_log():

    if not LOG_FILE.exists():
        return pd.DataFrame(
            columns=[
                "timestamp",
                "message",
                "confidence",
                "object",
                "position",
                "priority"
            ]
        )

    records = []

    try:
        lines = LOG_FILE.read_text(
            encoding="utf-8",
            errors="ignore"
        ).splitlines()

        for line in lines:

            if not line.strip():
                continue

            confidence_match = re.search(
                r"(\d+(?:\.\d+)?)\s*%",
                line
            )

            confidence = (
                float(confidence_match.group(1))
                if confidence_match else None
            )

            object_match = re.search(
                r"\b(person|car|truck|bus|motorcycle|bicycle|"
                r"dog|cat|bottle|cell phone|chair|"
                r"cup|laptop|backpack)\b",
                line,
                re.IGNORECASE
            )

            object_name = (
                object_match.group(1)
                if object_match else "Unknown"
            )

            position_match = re.search(
                r"\b(left|centre|center|right)\b",
                line,
                re.IGNORECASE
            )

            position = (
                position_match.group(1)
                if position_match else "Unknown"
            )

            priority = (
                "High"
                if object_name.lower() in HIGH_PRIORITY_OBJECTS
                else "Normal"
            )

            records.append({
                "timestamp": "",
                "message": line,
                "confidence": confidence,
                "object": object_name,
                "position": position,
                "priority": priority
            })

        return pd.DataFrame(records)

    except Exception as error:
        st.warning(f"Could not read detection log: {error}")

        return pd.DataFrame(
            columns=[
                "timestamp",
                "message",
                "confidence",
                "object",
                "position",
                "priority"
            ]
        )


# ==================================================
# STREAMLIT WEBSITE
# ==================================================

st.set_page_config(
    page_title="VisionMate AI",
    page_icon="👁️",
    layout="wide"
)

st.title(" VisionMate AI")

st.subheader(
    "Intelligent Visual Assistant for Blind and Visually Impaired People"
)

st.write(
    "Live object detection, automatic voice recognition "
    "and multilingual voice assistance."
)

service = get_visionmate_service()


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
        media_stream_constraints={
            "video": True,
            "audio": True
        },
        async_processing=True
    )

except Exception as error:
    st.error(f"Camera or microphone error: {error}")


# ==================================================
# LANGUAGE STATUS
# ==================================================

st.markdown("### 🌍 Automatic Language Recognition")

st.success(
    f"Current response language: {service.get_language()}"
)

st.caption(
    "The language is updated when Whisper recognises speech. "
    "Recognition requires an internet-free local Whisper model "
    "after its first download."
)


# ==================================================
# ASK VISIONMATE
# ==================================================

st.markdown("---")
st.header("🗣️ Ask VisionMate")

if st.button("ðŸ”Š What is in front of me?"):
    service.speak(service.get_scene())

if st.button("ðŸ” Repeat Scene Description"):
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

    people_count = (
        df["object"].str.lower() == "person"
    ).sum()

    vehicle_count = df["object"].str.lower().isin(
        HIGH_PRIORITY_OBJECTS
    ).sum()

    other_count = (
        total_detections - people_count - vehicle_count
    )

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

    st.dataframe(
        df.tail(25),
        width="stretch"
    )

    csv_data = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "â¬‡ï¸ Download Detection Records",
        data=csv_data,
        file_name="visionmate_detection_records.csv",
        mime="text/csv"
    )


# ==================================================
# FOOTER
# ==================================================

st.markdown("---")

st.caption(
    "VisionMate AI | Educational prototype. "
    "Object labels and image positions are approximate. "
    "This prototype is not a certified navigation or "
    "collision-avoidance system."
)

