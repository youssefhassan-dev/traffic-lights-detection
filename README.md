# Traffic Light Detection & Classification

Detects traffic lights in images and video and classifies them as **red**, **yellow** or **green**.
Fine-tuned YOLO11n (Ultralytics), served through a Streamlit app.

[**Live demo →**](https://traffic-lights-detection.streamlit.app/)

**Test set (410 images, 533 instances):** mAP50 **0.934** · mAP50-95 **0.685** · precision 0.939 · recall 0.881

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| green | 0.91 | 0.95 | 0.96 | 0.70 |
| red | 0.95 | 0.93 | 0.95 | 0.67 |
| yellow | 0.96 | 0.77 | 0.89 | 0.68 |

![app](assets/app_image.png)

## What it does
- Upload an image or a video
- Adjustable confidence and IoU thresholds, frame stride for video
- Annotated output, per-detection table, downloadable result

## Model & data
- Base: `yolo11n.pt` (2.6M params), fine-tuned 50 epochs at 512px, batch 16, on an RTX 2070 SUPER (~12 min)
- Dataset: 4,499 labeled images (3,680 train / 409 val / 410 test), exported from Roboflow in YOLOv8 format
- Metrics above are on the held-out test split, not the validation split

## Results
![training](assets/results.png)
![confusion matrix](assets/confusion_matrix.png)

Yellow is the weakest class (recall 0.77) because it is the rarest, 56 of 533 test instances.
Next step: more yellow samples and class weighting.

## Run it

```bash
git clone https://github.com/youssefhassan-dev/traffic-lights-detection
cd traffic-lights-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Weights are included at `weights/best.pt`, so no training is needed to run the app.

## Notebook
`notebook.ipynb` covers data download, EDA, fine-tuning and evaluation.

## Stack
Python · PyTorch · Ultralytics YOLO11 · OpenCV · Streamlit
