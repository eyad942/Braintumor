import os
from flask import Flask, request, jsonify, render_template
import tensorflow as tf
import numpy as np
from PIL import Image
import io
from flask_cors import CORS

# إنشاء التطبيق وتفعيل CORS
app = Flask(__name__, template_folder="templates")
CORS(app)

# مسار النموذج
MODEL_PATH = r"C:\Users\Mohamed Tamer\Desktop\brain_tumor_model.h5"

# التحقق من وجود الملف
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please check the path.")

# تحميل النموذج
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully!")

# تحديد الأبعاد المطلوبة (حسب تدريب النموذج، مثال: 224x224)
expected_height, expected_width = 224, 224

def preprocess_image(image):
    """ تجهيز الصورة للإدخال إلى النموذج """
    try:
        image = image.convert("RGB")  # تحويل الصورة إلى RGB
        image = image.resize((expected_width, expected_height))  # ضبط الحجم
        image_array = np.array(image, dtype=np.float32) / 255.0  # تطبيع البيانات
        image_array = np.expand_dims(image_array, axis=0)  # إضافة بعد إضافي
        return image_array
    except Exception as e:
        print(f"Error processing image: {e}")
        return None

@app.route("/", methods=["GET"])
def home():
    """ عرض الصفحة الرئيسية """
    return render_template("API.html")  # تأكد أن لديك ملف templates/API.html

@app.route("/predict", methods=["POST"])
def predict():
    """ التنبؤ بوجود ورم في الدماغ """
    try:
        file = request.files.get("file")
        if not file:
            return jsonify({"error": "No file uploaded"}), 400

        image = Image.open(io.BytesIO(file.read()))
        processed_image = preprocess_image(image)

        if processed_image is None:
            return jsonify({"error": "Error processing image"}), 400

        prediction = model.predict(processed_image)
        confidence = float(prediction[0][0])
        result = "Tumor Detected" if confidence > 0.5 else "No Tumor Detected"

        return jsonify({"prediction": result, "confidence": confidence})
    
    except Exception as e:
        return jsonify({"error": f"Internal Server Error: {str(e)}"}), 500

if __name__ == "__main__":
    app.run(debug=True)
