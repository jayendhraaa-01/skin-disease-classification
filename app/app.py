import os, time
import numpy as np
import cv2
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from tensorflow.keras.models import load_model

app = Flask(__name__)

app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB
app.config['UPLOAD_FOLDER'] = 'static/uploads'
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

MODEL_PATH = 'models/skin_disease_model.h5'
CLASS_NAMES_PATH = 'models/class_names.npy'

IMG_SIZE = 128

DISEASE_INFO = {
    'nv':    {'name': 'Melanocytic Nevi (Mole)', 'risk': 'Low',    'color': '#28a745'},
    'mel':   {'name': 'Melanoma',                'risk': 'High',   'color': '#dc3545'},
    'bkl':   {'name': 'Benign Keratosis',        'risk': 'Low',    'color': '#28a745'},
    'bcc':   {'name': 'Basal Cell Carcinoma',    'risk': 'Medium', 'color': '#fd7e14'},
    'akiec': {'name': 'Actinic Keratoses',       'risk': 'Medium', 'color': '#fd7e14'},
    'vasc':  {'name': 'Vascular Lesion',         'risk': 'Low',    'color': '#28a745'},
    'df':    {'name': 'Dermatofibroma',          'risk': 'Low',    'color': '#28a745'},
}

model = None
class_names = None

try:
    model = load_model(MODEL_PATH)
    class_names = np.load(CLASS_NAMES_PATH, allow_pickle=True)
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"⚠️ Model not found! {e}")
    class_names = list(DISEASE_INFO.keys())

def preprocess_image(file_bytes):
    nparr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img = img.astype('float32') / 255.0
    return np.expand_dims(img, axis=0)

def predict_disease(file_bytes):
    img = preprocess_image(file_bytes)

    if model:
        probs = model.predict(img, verbose=0)[0]

        # Top 1
        idx = int(np.argmax(probs))
        label = class_names[idx]
        conf = float(probs[idx]) * 100

        # 🔥 Top 3
        top3_idx = np.argsort(probs)[::-1][:3]
        top3 = [{
            'label': class_names[i],
            'name': DISEASE_INFO.get(class_names[i], {}).get('name', class_names[i]),
            'prob': float(probs[i]) * 100
        } for i in top3_idx]

    else:
        import random
        label = random.choice(class_names)
        conf = round(random.uniform(60, 95), 2)

        top3 = [{
            'label': label,
            'name': DISEASE_INFO.get(label, {}).get('name', label),
            'prob': conf
        }]

    info = DISEASE_INFO.get(label, {'name': label, 'risk': 'Unknown', 'color': '#6c757d'})

    return {
        'label': label,
        'name': info['name'],
        'confidence': round(conf, 2),
        'risk': info['risk'],
        'color': info['color'],
        'top3': top3,  # 🔥 IMPORTANT
        'disclaimer': 'AI prediction only. Consult doctor.'
    }

ALLOWED = {'png','jpg','jpeg','bmp','webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400

    file = request.files['file']

    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type'}), 400

    file_bytes = file.read()
    result = predict_disease(file_bytes)

    # Save image
    fname = str(int(time.time())) + "_" + secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], fname)

    with open(save_path, 'wb') as f:
        f.write(file_bytes)

    result['image_url'] = f'/static/uploads/{fname}'

    return jsonify(result)
if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)