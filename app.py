from pathlib import Path
import tempfile
import cv2
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, webrtc_streamer
from PIL import Image
from ultralytics import YOLO
from io import BytesIO  

@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)

st.set_page_config(page_title="Traffic Light Detection", page_icon="🚦", layout="wide")

st.title("🚦 Traffic Light Detection & Classification")
st.markdown(
    "Detect traffic lights and classify them as **red**, **yellow** or **green**. "
    "Choose an input below: upload an image, upload a video. "
    "The model is a YOLO detector fine-tuned on a labeled traffic light dataset."
)
st.caption("Built with YOLO and Streamlit")


with st.sidebar:
    mode = st.radio("Input source", ["Image", "Video", "Live Webcam"])
    conf_threshold = st.slider("Confidence threshold", 0.05, 0.95, 0.50, 0.05)
    iou_threshold = st.slider("IoU threshold", 0.1, 0.9, 0.50, 0.05)
    frame_stride = st.number_input(
        "Video frame stride (process every Nth frame)",
        min_value=1,
        max_value=10,
        value=1,
        help="Higher values speed up CPU video inference.",
    )

MODEL_PATH = Path(__file__).parent / "weights" / "best.pt"
model = load_model(str(MODEL_PATH))

if mode == "Image":
    uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "webp"])
    if uploaded is not None:
        image = Image.open(uploaded).convert("RGB")
        result = model.predict(
            source=image,
            conf=conf_threshold,
            iou=iou_threshold,
            verbose=False,
        )[0] # type: ignore

        annotated_rgb = Image.fromarray(result.plot()[:, :, ::-1])

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(image, use_container_width=True)
        with col2:
            st.subheader("Detected")
            st.image(annotated_rgb, use_container_width=True)

        buf = BytesIO()
        annotated_rgb.save(buf, format="PNG")
        st.download_button(
            "Download detected image",
            data=buf.getvalue(),
            file_name="detected.png",
            mime="image/png",
        )

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:
            rows = [
                {"label": model.names[int(c)], "confidence": round(float(p), 3)}
                for c, p in zip(boxes.cls, boxes.conf)
            ]
            st.dataframe(rows, use_container_width=True)

elif mode == "Video":
    uploaded = st.file_uploader("Upload a video", type=["mp4", "mov", "avi", "mkv"])
    if uploaded is not None:
        suffix = "." + uploaded.name.split(".")[-1].lower()
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_in:
            tmp_in.write(uploaded.read())
            in_path = tmp_in.name

        cap = cv2.VideoCapture(in_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        out_file = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        out_path = out_file.name
        out_file.close()

        # Note: mp4v is widely available; H.264 (avc1/libx264) plays more reliably in browsers
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps / frame_stride, (width, height))

        preview = st.empty()
        progress = st.progress(0.0)
        frame_idx = 0
        written = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % frame_stride == 0:
                res = model.predict(
                    source=frame,
                    conf=conf_threshold,
                    iou=iou_threshold,
                    verbose=False,
                )[0]
                annotated = res.plot()
                writer.write(annotated)
                written += 1

                if written % 5 == 0:
                    preview.image(
                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )

            frame_idx += 1
            if total_frames > 0:
                progress.progress(min(frame_idx / total_frames, 1.0))

        cap.release()
        writer.release()

        st.success(f"Processed {written} frames.")
        with open(out_path, "rb") as f:
            video_bytes = f.read()

        st.download_button(
            "Download annotated video",
            data=video_bytes,
            file_name="detected_video.mp4",
            mime="video/mp4",
        )
else:
    class YOLOProcessor(VideoProcessorBase):
        def __init__(self) -> None:
            self.conf = conf_threshold
            self.iou = iou_threshold

        def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
            img = frame.to_ndarray(format="bgr24")
            res = model.predict(
                source=img,
                conf=self.conf,
                iou=self.iou,
                verbose=False,
            )[0]
            annotated = res.plot()
            return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    ctx = webrtc_streamer(
        key="yolo-live",
        video_processor_factory=YOLOProcessor,
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )
    if ctx.video_processor:
        ctx.video_processor.conf = conf_threshold
        ctx.video_processor.iou = iou_threshold
