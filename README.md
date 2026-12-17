
<div align="center">

# 🔥 AI-Driven Fire and Human Detection using YOLOv9

### Real-Time Fire Detection, Human Monitoring and Automated Alert System

An AI-powered computer vision application that detects fire and people in real time using YOLOv9, with a Flask web dashboard, incident monitoring and automated email/SMS alerts.

<br>

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python)
![Flask](https://img.shields.io/badge/Flask-Web%20Framework-black?logo=flask)
![YOLOv9](https://img.shields.io/badge/YOLOv9-Object%20Detection-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue?logo=sqlite)
![mAP50](https://img.shields.io/badge/mAP50-75.7%25-brightgreen)

**Developed by [Iswarya Gudi](https://github.com/IswaryaGudi)**

[GitHub](https://github.com/IswaryaGudi) • [LinkedIn](https://www.linkedin.com/in/gudi-iswarya-376b9a280)

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Problem Statement](#-problem-statement)
- [Objectives](#-objectives)
- [Key Features](#-key-features)
- [System Architecture](#-system-architecture)
- [Technology Stack](#-technology-stack)
- [Project Screenshots](#-project-screenshots)
- [How It Works](#-how-it-works)
- [Risk Assessment](#-risk-assessment)
- [Model Training](#-model-training)
- [Evaluation Results](#-evaluation-results)
- [Installation and Setup](#-installation-and-setup)
- [Email and SMS Configuration](#-email-and-sms-configuration)
- [Project Structure](#-project-structure)
- [Limitations](#-limitations)
- [Future Enhancements](#-future-enhancements)
- [Author](#-author)

---

## 🚀 Overview

Fire accidents can cause significant damage to human life and property. Traditional fire detection systems may not provide sufficient visual monitoring or information about people present near a fire.

To address this problem, this project introduces an **AI-Driven Fire and Human Detection System using YOLOv9**.

The application uses computer vision and deep learning to identify fire and people from a live camera feed. It provides real-time monitoring through a Flask web dashboard and generates alerts when potential fire incidents are detected.

The system also maintains incident logs, captures detection snapshots and assigns risk levels based on fire and human detection conditions.

## 🎯 Problem Statement

Traditional fire monitoring systems have limitations in:

- Identifying fire through visual monitoring.
- Detecting people in areas affected by fire.
- Providing immediate notifications to responsible users.
- Maintaining digital records of detected incidents.
- Assessing potential risk based on fire and human presence.

This project aims to develop an intelligent monitoring solution that combines fire detection, human detection and automated notifications.

## 🎯 Objectives

- Develop a real-time fire and human detection system.
- Apply YOLOv9 object detection for visual monitoring.
- Integrate OpenCV for camera access and image processing.
- Build a web-based monitoring dashboard using Flask.
- Generate automated email and SMS notifications.
- Maintain incident history and detection snapshots.
- Classify incidents into different risk levels.

## ✨ Key Features

### 🔥 AI-Based Fire Detection
- Detects fire using a trained YOLOv9 model.
- Processes camera frames continuously.
- Displays bounding boxes around detected fire regions.
- Uses confidence thresholds to filter detections.

### 👤 Human Detection
- Identifies people in the camera feed.
- Monitors human presence during fire incidents.
- Uses detection information for risk assessment.

### 📊 Real-Time Dashboard
- Displays live camera feed.
- Shows fire and human detection status.
- Displays incident counts and alert information.
- Provides a centralized monitoring interface.

### 🚨 Intelligent Risk Assessment
- Assigns WARNING, HIGH and CRITICAL risk levels.
- Considers human presence and fire growth.
- Generates alerts based on consecutive fire detections.

### 📧 Automated Notifications
- Sends email notifications when fire is detected.
- Includes camera snapshots in email alerts.
- Supports optional SMS notifications through Twilio.
- Includes alert cooldown to avoid repeated notifications.

### 📋 Incident Management
- Maintains incident logs.
- Stores detection information.
- Supports CSV export.
- Captures and stores detection snapshots.

### 🔐 Authentication and Security
- Admin login functionality.
- Admin approval for new user registrations.
- Password hashing.
- Session-based authentication.

---

## 🏗️ System Architecture

The system follows a modular architecture consisting of camera input, AI detection, risk assessment, database management and notification services.

```mermaid
flowchart TD
    A[Camera Input] --> B[OpenCV Frame Processing]
    B --> C[YOLOv9 Fire Detection]
    B --> D[Human Detection]
    C --> E[Detection Analysis]
    D --> E
    E --> F[Risk Assessment]
    F --> G[Flask Web Dashboard]
    F --> H[Incident Database]
    F --> I[Alert Management]
    I --> J[Email Notifications]
    I --> K[SMS Notifications]
    H --> L[Incident Logs and CSV Export]
```

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.11 |
| Deep Learning | YOLOv9 |
| Computer Vision | OpenCV |
| Web Framework | Flask |
| Database | SQLite |
| Frontend | HTML, CSS, JavaScript |
| Model Training | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Notifications | SMTP, Twilio |
| Version Control | Git, GitHub |

---

## 📸 Project Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Fire and Human Detection Results

<p align="center">
  <img src="screenshots/detection_1.jpg" width="48%" alt="Fire detection result">
  <img src="screenshots/detection_2.jpg" width="48%" alt="Detection result">
</p>

*The screenshots demonstrate the application's detection output and visual monitoring interface.*

---

## ⚙️ How It Works

The application follows these steps:

**Step 1: Camera Input**

The system captures video frames from a webcam using OpenCV.

**Step 2: Image Processing**

The captured frames are resized and prepared for model inference.

**Step 3: Object Detection**

The trained YOLOv9 model identifies fire and the human detection component identifies people in the camera feed.

**Step 4: Risk Assessment**

The application evaluates detection results, human presence and fire growth to determine the incident risk level.

**Step 5: Dashboard Monitoring**

Detection results are displayed on the Flask dashboard with bounding boxes and incident information.

**Step 6: Automated Alerts**

When the fire detection condition is satisfied, the application triggers configured email and SMS notifications.

**Step 7: Incident Logging**

Detection events and snapshots are maintained for monitoring and future reference.

### Detection Conditions

The application requires fire to appear in three consecutive frames before triggering an alert. This helps reduce alerts caused by temporary false detections.

## 🚦 Risk Assessment

The system classifies incidents into three risk levels.

| Risk Level | Condition | Description |
|---|---|---|
| 🟡 WARNING | Fire detected | Fire is detected without additional high-risk conditions. |
| 🟠 HIGH | People present OR fire growing | Increased risk due to human presence or fire growth. |
| 🔴 CRITICAL | Person near fire OR people present while fire grows | Indicates a potentially critical situation. |

**Note:** Human proximity is estimated from the camera image and does not represent an actual physical distance measurement.

---

## 🧠 Model Training

The fire detection model was trained using the D-Fire dataset.

### Training Configuration

| Parameter | Value |
|---|---|
| Model | YOLOv9s |
| Dataset | D-Fire |
| Classes | Smoke, Fire |
| Image Size | 640 × 640 |
| Training Platform | Google Colab |
| GPU | NVIDIA Tesla T4 |
| Evaluation | Precision, Recall, F1, mAP |

Dataset: [D-Fire Dataset](https://github.com/gaia-solutions-on-demand/DFireDataset)

Training notebook: `train_fire_model.ipynb`

The notebook can be opened in Google Colab to reproduce the training process using a compatible GPU runtime.

---

## 📊 Evaluation Results

The model was evaluated on a test dataset containing:

- **4,302 images**
- **5,186 labelled objects**

### Class-wise Performance

| Class | Precision | Recall | F1 Score | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|---:|
| Smoke | 0.795 | 0.762 | 0.778 | 0.816 | 0.508 |
| Fire | 0.695 | 0.633 | 0.662 | 0.697 | 0.369 |
| **Overall** | **0.745** | **0.698** | **0.721** | **0.757** | **0.438** |

### Overall Performance

| Metric | Result |
|---|---:|
| Precision | 74.5% |
| Recall | 69.8% |
| F1 Score | 72.1% |
| mAP50 | 75.7% |
| mAP50-95 | 43.8% |

### False Alarm Evaluation

The model was tested on 57 non-fire images at a confidence threshold of 0.5.

| Parameter | Result |
|---|---:|
| Non-fire Images Tested | 57 |
| Incorrectly Detected Images | 0 |
| False Alarm Rate | 0% |

*The false alarm evaluation uses a limited set of negative images and does not guarantee zero false alarms in real-world environments.*

### Inference Speed

- Approximately 6.9 milliseconds per image on an NVIDIA Tesla T4 GPU.
- This measurement excludes preprocessing and postprocessing.
- CPU inference may take considerably longer.

### Reproducing Evaluation

Run the following command with a valid dataset configuration containing a test split:

```bash
python evaluate.py --data data.yaml --negatives no_fire_images
```

---

## 💻 Installation and Setup

### Prerequisites

Make sure you have:

- Python 3.11
- Git
- Webcam
- Internet connection for initial dependency installation

### Step 1: Clone the Repository

```bash
git clone https://github.com/IswaryaGudi/AI-driven-Fire-Human-detection-model-using-YOLOV9.git

cd AI-driven-Fire-Human-detection-model-using-YOLOV9
```

### Step 2: Create a Virtual Environment

**Windows (PowerShell):**

```powershell
py -3.11 -m venv venv

.\venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3.11 -m venv venv

source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Configure Environment Variables

**Windows:**

```powershell
copy .env.example .env
```

**macOS / Linux:**

```bash
cp .env.example .env
```

### Step 5: Download the Trained Model

The trained model is not included directly in the repository.

Download `fire.pt` from the GitHub Releases page:

[Download Fire Model](https://github.com/IswaryaGudi/AI-driven-Fire-Human-detection-model-using-YOLOV9/releases)

Place the downloaded model inside the `models` directory:

```text
models/
    fire.pt
```

### Step 6: Configure Admin Credentials

Open the `.env` file and configure:

```env
ADMIN_PASSWORD=your_secure_password
SECRET_KEY=your_secret_key
```

Use your own secure values. Do not commit the `.env` file or share passwords and API credentials.

### Step 7: Run the Application

```bash
python app.py
```

Open the following URL in your browser:

http://127.0.0.1:5000

Sign in using the admin username:

```text
Username: admin
Password: Your configured ADMIN_PASSWORD
```

### Step 8: Test Fire Detection

1. Connect your webcam.
2. Open the application dashboard.
3. Allow camera access if requested.
4. Show a fire demonstration video on another screen.
5. Observe the detection bounding boxes and alerts.

**Safety:** Use recorded videos or safe digital demonstrations only. Never use a real fire for testing.

---

## 📩 Email and SMS Configuration

### Email Notifications

To enable email notifications:

1. Generate a Google App Password for your Gmail account.
2. Open the `.env` file.
3. Add the following configuration:

```env
EMAIL_SENDER=your_email@gmail.com
EMAIL_PASSWORD=your_gmail_app_password
```

4. Restart the application.
5. Open the Settings page.
6. Enter the receiving email address.
7. Enable email alerts.
8. Send a test notification.

### SMS Notifications (Optional)

The application also supports SMS notifications through Twilio.

Configure your Twilio credentials using the environment variable names defined in `.env.example`.

Restart the application after configuration and enable SMS notifications in Settings.

---

## 📁 Project Structure

```text
AI-driven-Fire-Human-detection-model-using-YOLOV9/
│
├── app.py
│
├── core/
│   ├── Detection modules
│   ├── Alert management
│   └── Database operations
│
├── models/
│   └── fire.pt
│
├── templates/
│   └── HTML templates
│
├── static/
│   ├── CSS
│   ├── JavaScript
│   └── Images
│
├── screenshots/
│   ├── dashboard.png
│   ├── detection_1.jpg
│   └── detection_2.jpg
│
├── train.py
├── train_fire_model.ipynb
├── evaluate.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚠️ Limitations

- The model may miss certain fire instances. The test-set fire recall is 63.3%.
- The false alarm evaluation covers only a limited number of negative images.
- The live application generates alerts for fire detection, not smoke-only detection.
- Human proximity is estimated from image information rather than actual physical distance.
- Inference on CPU may be significantly slower than GPU inference.
- Performance may vary depending on camera quality, lighting, background and environmental conditions.

**Important:** This project is developed for educational and research purposes. It is not a replacement for certified fire detection systems, emergency services or professional safety equipment.

---

## 🔮 Future Enhancements

The following features can improve the system:

- ☁️ Cloud deployment for remote monitoring.
- 📱 Android application integration.
- 📍 GPS-based incident location tracking.
- 🎥 Multiple camera monitoring.
- 🧠 Improved fire and smoke detection accuracy.
- 📈 Advanced analytics and incident reports.
- 🔔 Push notifications for emergency alerts.
- 🌐 Remote dashboard access.
- 🤖 AI-based incident summarization.
- 🔍 Improved fire growth and severity estimation.

---

## 👩‍💻 Author

**Iswarya Gudi**

B.Tech – Computer Science and Engineering (Artificial Intelligence & Machine Learning)

Sri Venkateswara College of Engineering, Tirupati

- GitHub: [IswaryaGudi](https://github.com/IswaryaGudi)
- LinkedIn: [Gudi Iswarya](https://www.linkedin.com/in/gudi-iswarya-376b9a280)

---

## ⭐ Acknowledgements

- [D-Fire Dataset](https://github.com/gaia-solutions-on-demand/DFireDataset)
- [YOLOv9](https://github.com/WongKinYiu/yolov9)
- [OpenCV](https://opencv.org/)
- [Flask](https://flask.palletsprojects.com/)
- [Google Colab](https://colab.research.google.com/)

---

<div align="center">

### 🔥 Building Safer Environments Through Artificial Intelligence

**If you find this project useful, please consider giving it a ⭐ on GitHub!**

</div>
