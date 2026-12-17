<div align="center">

# 🔥 Fire and Human Detection with YOLOv9

**Real-time fire and people detection with a web dashboard and smart alerts**

![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web_App-000000?logo=flask&logoColor=white)
![YOLOv9](https://img.shields.io/badge/YOLOv9-Ultralytics-00BFFF)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer_Vision-5C3EE8?logo=opencv&logoColor=white)
![mAP50](https://img.shields.io/badge/mAP50-0.757-brightgreen)

**By [Iswarya Gudi](https://github.com/IswaryaGudi)**

[GitHub](https://github.com/IswaryaGudi) • [LinkedIn](https://www.linkedin.com/in/gudi-iswarya-376b9a280)

[Output](#-output) • [Features](#-features) • [Setup](#-setup) • [Results](#-evaluation-results)

</div>

---

## 📸 Output

### Dashboard
![Dashboard showing fire detection](screenshots/dashboard.png)

### Detection results
<p align="center">
  <img src="screenshots/detection_1.jpg" width="48%" alt="Detection result 1">
  <img src="screenshots/detection_2.jpg" width="48%" alt="Detection result 2">
</p>

## ✨ Features
- 🎥 Live camera feed with fire and person detection
- 🔐 Login with admin approval for new users
- 📋 Dashboard, incident logs, CSV export and snapshots
- 📧 Email alerts with a camera photo, and optional SMS through Twilio
- 🚨 Risk levels based on people and fire growth

## 🧠 How it works
```mermaid
flowchart LR
    A[Camera] --> B[YOLOv9 fire and person models]
    B --> C[Risk level]
    C --> D[Dashboard and logs]
    C --> E[Email and SMS alerts]
```

| Level | Meaning |
|---|---|
| 🟡 WARNING | Fire only |
| 🟠 HIGH | People present, or fire growing |
| 🔴 CRITICAL | A person near the fire, or people present while the fire grows |

The app alerts after fire appears in 3 frames in a row. "Near" is estimated from the camera image, not a real distance.

## 🚀 Setup
Windows, Python 3.11:

```powershell
git clone https://github.com/IswaryaGudi/AI-driven-Fire-Human-detection-model-using-YOLOV9.git
cd AI-driven-Fire-Human-detection-model-using-YOLOV9
py -3.11 -m venv venv
.\venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

1. Set `ADMIN_PASSWORD` and `SECRET_KEY` in `.env`.
2. Put your trained `fire.pt` in `models/` (it is not included in the repository).
3. Run `python app.py`.
4. Open http://127.0.0.1:5000 and sign in as `admin`.

For email alerts, add `EMAIL_SENDER` and a Gmail app password as `EMAIL_PASSWORD`. For SMS, add the Twilio keys. Then turn alerts on in Settings.

## 🏋️ Training
| Item | Value |
|---|---|
| Model | YOLOv9s (Ultralytics) |
| Dataset | [D-Fire](https://github.com/gaia-solutions-on-demand/DFireDataset) |
| Classes | smoke, fire |
| Image size | 640 |
| Hardware | Google Colab, Tesla T4 |

Open `train_fire_model.ipynb` in Google Colab with a T4 GPU and run all cells.

## 📊 Evaluation results
Test set: 4,302 images and 5,186 labelled objects.

| Class | Images | Instances | Precision | Recall | F1 | mAP50 | mAP50-95 |
|---|---|---|---|---|---|---|---|
| Smoke | 2077 | 2311 | 0.795 | 0.762 | 0.778 | 0.816 | 0.508 |
| Fire | 1113 | 2875 | 0.695 | 0.633 | 0.662 | 0.697 | 0.369 |
| **All** | **4302** | **5186** | **0.745** | **0.698** | **0.721** | **0.757** | **0.438** |

**False alarm test** (confidence 0.5)

| Non-fire images tested | Wrongly flagged | False alarm rate |
|---|---|---|
| 57 | 0 | 0.0% |

**Inference speed:** about 6.9 ms per image on a Tesla T4, excluding pre- and post-processing. CPU speed will be much slower.

To reproduce (your `data.yaml` needs a `test:` split):
```bash
python evaluate.py --data data.yaml --negatives no_fire_images
```

## 📁 Project structure
```
app.py                  Web app and routes
core/                   Detection, alerts and database
templates/, static/     Web pages and styles
models/                 Put fire.pt here
screenshots/            Output images
train.py                Training script
train_fire_model.ipynb  Colab training notebook
evaluate.py             Test metrics and false alarm check
```

## ⚠️ Limitations
- The model misses some fires (test set fire recall: 0.633).
- The false alarm check is small and does not cover every difficult scene.
- The live app alerts on fire, not on smoke alone.
- This is a learning project, not a replacement for certified fire alarms.

---

<div align="center">

### 👩‍💻 Author
**Iswarya Gudi**
B.Tech CSE (AI & ML)

[GitHub](https://github.com/IswaryaGudi) • [LinkedIn](https://www.linkedin.com/in/gudi-iswarya-376b9a280)

⭐ If you find this project useful, give it a star!

</div>
