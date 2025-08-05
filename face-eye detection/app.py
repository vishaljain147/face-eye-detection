from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import joblib  # For ML model

app = Flask(__name__)

# Load DNN face detector
face_model = "model/res10_300x300_ssd_iter_140000.caffemodel"
face_config = "model/deploy.prototxt"
net = cv2.dnn.readNetFromCaffe(face_config, face_model)

# Load Haarcascade for eye detection
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')

# Dummy ML model (replace with real one if needed)
ml_model = joblib.load('model/sample_model.pkl') if joblib.os.path.exists('model/sample_model.pkl') else None

# Webcam init
camera = cv2.VideoCapture(0)

def detect_faces_and_eyes():
    while True:
        success, frame = camera.read()
        if not success:
            break

        h, w = frame.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)), 1.0,
                                     (300, 300), (104.0, 177.0, 123.0))
        net.setInput(blob)
        detections = net.forward()

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]
            if confidence > 0.6:
                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                (startX, startY, endX, endY) = box.astype("int")
                face_roi = frame[startY:endY, startX:endX]
                cv2.rectangle(frame, (startX, startY), (endX, endY), (0, 255, 0), 2)

                # Detect eyes in ROI
                gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                eyes = eye_cascade.detectMultiScale(gray_face)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(face_roi, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(detect_faces_and_eyes(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
    if not ml_model:
        return jsonify({"error": "Model not available"}), 500

    data = request.get_json()
    features = np.array(data['features']).reshape(1, -1)
    prediction = ml_model.predict(features)
    return jsonify({"prediction": prediction.tolist()})

if __name__ == "__main__":
    app.run(debug=True)
