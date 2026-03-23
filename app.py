import os
import logging
import base64
from io import BytesIO

import numpy as np
from PIL import Image
from flask import Flask, render_template, request
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Logging
logging.basicConfig(level=logging.INFO)

app = Flask(__name__)

# Load model
MODEL_PATH = "models/eye_disease_model.h5"
model = load_model(MODEL_PATH)

CATEGORIES = ["Cataract", "Diabetic Retinopathy", "Glaucoma", "Normal"]

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(filepath)

            img = image.load_img(filepath, target_size=(224, 224))
            img_array = image.img_to_array(img)
            img_array = np.expand_dims(img_array, axis=0) / 255.0

            prediction = model.predict(img_array)
            result = CATEGORIES[np.argmax(prediction)]

            return render_template("result.html", result=result, img_path=filepath)

    return render_template("index.html")


@app.route("/predict_camera", methods=["POST"])
def predict_camera():
    data = request.json["image"]

    image_data = data.split(",")[1]
    image_bytes = base64.b64decode(image_data)

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))

    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    result = CATEGORIES[np.argmax(prediction)]

    return {"result": result}


if __name__ == "__main__":
    app.run(debug=True)

def make_gradcam_heatmap(img_array, model, last_conv_layer_name):
    grad_model = tf.keras.models.Model(
        [model.inputs], 
        [model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        pred_index = tf.argmax(predictions[0])
        loss = predictions[:, pred_index]

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)

    heatmap = tf.maximum(heatmap, 0) / tf.math.reduce_max(heatmap)
    return heatmap.numpy(), int(pred_index), float(predictions[0][pred_index])

@app.route("/predict_camera", methods=["POST"])
def predict_camera():
    data = request.json["image"]
    image_data = data.split(",")[1]
    image_bytes = base64.b64decode(image_data)

    img = Image.open(BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    heatmap, pred_index, confidence = make_gradcam_heatmap(
        img_array, model, last_conv_layer_name="conv5_block3_out"
    )

    result = CATEGORIES[pred_index]

    # Resize heatmap
    heatmap = cv2.resize(heatmap, (224,224))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    return {
        "result": result,
        "confidence": round(confidence * 100, 2),
        "heatmap": base64.b64encode(heatmap).decode("utf-8")
    }
