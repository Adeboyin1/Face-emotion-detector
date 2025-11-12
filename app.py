from flask import Flask, render_template, request, Response, jsonify
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import sqlite3
import datetime
import os

app = Flask(__name__)

# Load model & cascade
model = load_model('emotion_model.h5')
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise']

# Global webcam control
webcam_active = False
cap = None

def init_db():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS predictions 
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  emotion TEXT, 
                  confidence REAL,
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    conn.commit()
    conn.close()

def get_history():
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute("SELECT emotion, confidence, timestamp FROM predictions ORDER BY timestamp DESC LIMIT 50")
    rows = c.fetchall()
    conn.close()
    return rows

@app.route('/')
def home():
    history = get_history()
    return render_template('index.html', history=history)

@app.route('/upload', methods=['POST'])
def upload():
    if 'image' not in request.files:
        return render_template('index.html', error="No image uploaded", history=get_history())
    
    file = request.files['image']
    if file.filename == '':
        return render_template('index.html', error="No image selected", history=get_history())
    
    try:
        img = Image.open(file.stream).convert('L')
        img_array = np.array(img, dtype=np.uint8)
        
        faces = face_cascade.detectMultiScale(img_array, 1.3, 5)
        
        if len(faces) == 0:
            return render_template('index.html', error="No face detected 😔", history=get_history())
        
        (x, y, w, h) = faces[0]
        face = img_array[y:y+h, x:x+w]
        face = cv2.resize(face, (48, 48))
        face = face.reshape(1, 48, 48, 1) / 255.0
        
        pred = model.predict(face)[0]
        max_idx = np.argmax(pred)
        emotion = emotions[max_idx]
        confidence = round(pred[max_idx] * 100, 1)
        
        # Save to DB
        conn = sqlite3.connect('database.db')
        c = conn.cursor()
        c.execute('INSERT INTO predictions (emotion, confidence) VALUES (?, ?)', (emotion, confidence))
        conn.commit()
        conn.close()
        
        return render_template('index.html',
                               result=f"{emotion}",
                               confidence=f"{confidence}%",
                               history=get_history())
    
    except Exception as e:
        return render_template('index.html', error=f"Error: {str(e)}", history=get_history())
    

@app.route('/upload_capture', methods=['POST'])
def upload_capture():
    import base64
    from io import BytesIO

    data = request.get_json()
    img_data = data['image'].split(',')[1]
    img_bytes = base64.b64decode(img_data)
    img = Image.open(BytesIO(img_bytes)).convert('L')
    img_array = np.array(img, dtype=np.uint8)

    faces = face_cascade.detectMultiScale(img_array, 1.3, 5)
    if len(faces) == 0:
        return jsonify(error="No face detected in captured photo")

    (x, y, w, h) = faces[0]
    face = img_array[y:y+h, x:x+w]
    face = cv2.resize(face, (48, 48))
    face = face.reshape(1, 48, 48, 1) / 255.0

    pred = model.predict(face)[0]
    idx = np.argmax(pred)
    emotion = emotions[idx]
    confidence = round(pred[idx] * 100, 1)

    # Save to DB
    conn = sqlite3.connect('database.db')
    c = conn.cursor()
    c.execute('INSERT INTO predictions (emotion, confidence) VALUES (?, ?)', (emotion, confidence))
    conn.commit()
    conn.close()

    return jsonify(result=emotion, confidence=f"{confidence}%")

# Webcam Control
@app.route('/start_webcam')
def start_webcam():
    global webcam_active, cap
    if not webcam_active:
        cap = cv2.VideoCapture(0)
        webcam_active = True
    return jsonify(status="started")

@app.route('/stop_webcam')
def stop_webcam():
    global webcam_active, cap
    if webcam_active and cap:
        cap.release()
        webcam_active = False
    return jsonify(status="stopped")

def gen_frames():
    global cap, webcam_active
    while webcam_active:
        if cap is None or not cap.isOpened():
            break
        ret, frame = cap.read()
        if not ret:
            break
            
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        pred_emotion = "Detecting..."
        
        if len(faces) > 0:
            (x, y, w, h) = faces[0]
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face.reshape(1, 48, 48, 1) / 255.0
            pred = model.predict(face)[0]
            idx = np.argmax(pred)
            pred_emotion = emotions[idx]
            conf = round(pred[idx] * 100, 1)
            
            # Save only strong predictions (>60%) to avoid spam
            if conf > 60:
                conn = sqlite3.connect('database.db')
                c = conn.cursor()
                c.execute('INSERT INTO predictions (emotion, confidence) VALUES (?, ?)', (emotions[idx], conf))
                conn.commit()
                conn.close()
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(frame, f"{pred_emotion} {conf}%", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
        
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == '__main__':
    init_db()
    if not os.path.exists('database.db'):
        init_db()
    app.run(debug=True)