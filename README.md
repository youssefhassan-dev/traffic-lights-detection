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

## Dataset
The images and annotations come from a public traffic-light dataset on Roboflow Universe. I created version 1 in my Roboflow workspace and exported it in YOLOv8 format with 3x augmentation applied to the training split only, which turns roughly 1,200 source training images into 3,680. The validation (409) and test (410) splits are not augmented, so no augmented copy of a test image appears in training. That gives 4,499 images in total, all 512x512, with three classes: red, yellow and green.

[Traffic Lights Detection on Roboflow](https://universe.roboflow.com/youssef-hassan-ykbro/traffic-lights-detection-hglkk)

## Model
- Base: `yolo11n.pt` (2.6M parameters), fine-tuned for 50 epochs at 512px, batch 16, on an RTX 2070 SUPER (~12 min)
- Metrics are reported on the held-out test split, not on the validation split
- Exported weights are included at `weights/best.pt` (5.5 MB)

## Results
![training](assets/results.png)
![confusion matrix](assets/confusion_matrix.png)

Yellow is the weakest class (recall 0.77) because it is the rarest: 56 of the 533 test instances are yellow, against 298 red and 179 green. This is a data problem rather than an architecture problem; more yellow samples or class weighting during training is the next step.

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
`notebook.ipynb` covers data loading, EDA, class distribution, preprocessing, fine-tuning, a baseline comparison and evaluation on the test split.

## Contributions
Solo project. The dataset is an already-annotated public set that I sourced and re-exported with augmentation; everything after that is my own work: exploratory data analysis, fine-tuning YOLO11n, evaluation on the held-out test split, the Streamlit application, and the deployment.

## Stack
Python · PyTorch · Ultralytics YOLO11 · OpenCV · Streamlit
