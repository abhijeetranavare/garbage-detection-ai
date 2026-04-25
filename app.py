"""
Drone-Based Garbage Detection using AI
Flask Backend - app.py
Uses YOLOv8 to detect waste objects in uploaded images
"""

import os
import uuid
import cv2
import numpy as np
from flask import Flask, render_template, request, jsonify
from ultralytics import YOLO
from werkzeug.utils import secure_filename


app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max upload size
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['OUTPUT_FOLDER'] = 'static/outputs'

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

WASTE_CLASSES = {
    39: 'bottle',
    41: 'cup',
    42: 'fork',
    43: 'knife',
    44: 'spoon',
    45: 'bowl',
    46: 'banana',
    47: 'apple',
    48: 'sandwich',
    49: 'orange',
    67: 'cell phone',
    73: 'book',
    76: 'scissors',
    79: 'toothbrush',
    
}

# color palette
BOX_COLOR = (0, 220, 110)       
TEXT_BG_COLOR = (0, 180, 90)
TEXT_COLOR = (255, 255, 255)

print("⏳ Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')      
print("✅ YOLOv8 model loaded successfully.")

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)


def allowed_file(filename: str) -> bool:
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def process_image(image_path: str, output_filename: str) -> dict:
    """
    Run YOLOv8 inference on the image, draw bounding boxes
    around detected waste objects, and save the result.

    Returns a dict with output path and detection stats.
    """
    
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image file.")

    h, w = img.shape[:2]

    results = model(img, conf=0.25, verbose=False)[0]

    waste_detections = []
    all_detections = []

    for box in results.boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        label = model.names[cls_id]

        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        # Determine if object is waste
        is_waste = cls_id in WASTE_CLASSES

        all_detections.append({
            'label': label,
            'confidence': round(conf * 100, 1),
            'is_waste': is_waste
        })

        if is_waste:
            waste_detections.append({
                'label': label,
                'confidence': round(conf * 100, 1),
                'bbox': [x1, y1, x2, y2]
            })

         
            cv2.rectangle(img, (x1, y1), (x2, y2), BOX_COLOR, 2)

            # Label 
            display_text = f"{label} {conf:.0%}"
            (tw, th), _ = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 6, y1), TEXT_BG_COLOR, -1)
            cv2.putText(img, display_text, (x1 + 3, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, TEXT_COLOR, 1, cv2.LINE_AA)

    # Watermark
    bar_h = 36
    overlay = img.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (10, 10, 10), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)
    status = f"  Waste Objects Detected: {len(waste_detections)}   |   Powered by YOLOv8"
    cv2.putText(img, status, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 110), 1, cv2.LINE_AA)

    
    output_path = os.path.join(app.config['OUTPUT_FOLDER'], output_filename)
    cv2.imwrite(output_path, img)

    return {
        'output_path': output_path,
        'waste_count': len(waste_detections),
        'waste_detections': waste_detections,
        'all_count': len(all_detections),
    }




@app.route('/', methods=['GET'])
def index():
    """Serve the homepage."""
    return render_template('index.html')


@app.route('/detect', methods=['POST'])
def detect():
    """Handle image upload and run waste detection."""
    if 'image' not in request.files:
        return jsonify({'error': 'No file uploaded.'}), 400

    file = request.files['image']

    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, WEBP'}), 400

    try:
        
        uid = uuid.uuid4().hex[:10]
        ext = file.filename.rsplit('.', 1)[1].lower()
        safe_name = f"{uid}.{ext}"
        output_name = f"{uid}_output.jpg"

        
        upload_path = os.path.join(app.config['UPLOAD_FOLDER'], safe_name)
        file.save(upload_path)

     
        result = process_image(upload_path, output_name)

        return jsonify({
            'success': True,
            'uploaded_image': f'/static/proxy_upload/{safe_name}',
            'output_image': f'/static/outputs/{output_name}',
            'waste_count': result['waste_count'],
            'waste_detections': result['waste_detections'],
            'all_count': result['all_count'],
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/static/proxy_upload/<filename>')
def proxy_upload(filename):
    """Serve uploaded images through Flask (from uploads/ folder)."""
    from flask import send_from_directory
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
