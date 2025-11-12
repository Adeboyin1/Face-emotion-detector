# Emotion AI – Real-Time Facial Emotion Detection

A **premium, production-ready** web app that detects human emotions in real time using deep learning.

**Live Demo**: https://face-emotion-detector-uf2a.onrender.com/

---

## Features

- **Upload Photo** → Instant emotion detection  
- **Live Camera** → Capture & detect in real time  
- **Permanent Result Display** → Last result always visible  
- **Detection History** → All past results saved  
- **Beautiful UI** → Dark mode, glassmorphism, mobile-first  
- **Fast & Accurate** → Powered by TensorFlow + OpenCV

---

## Tech Stack

| Technology       | Purpose                     |
|------------------|-----------------------------|
| Python / Flask   | Backend                     |
| TensorFlow       | Deep Learning Model         |
| OpenCV           | Face Detection              |
| HTML/CSS/JS      | Frontend (No React needed)  |
| SQLite           | Store detection history     |
| Render.com       | Free Hosting + HTTPS        |

---

## How It Works

1. User uploads image or uses camera
2. `haarcascade_frontalface_default.xml` detects face
3. CNN model (`emotion_model.h5`) predicts emotion
4. Result shown instantly + saved in history

**7 Emotions Detected**:  
`Happy` `Sad` `Angry` `Surprise` `Fear` `Disgust` `Neutral`

---


---

## Local Setup (Developers)

```bash
# 1. Clone repo
git clone https://github.com/Adeboyin1/Face-emotion-detector.git
cd Face-emotion-detector

# 2. Create virtual environment
python -m venv tf_env
source tf_env/bin/activate    # Mac/Linux
# tf_env\Scripts\activate     # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run app
python app.py

## Project Structure
