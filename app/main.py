from fastapi import FastAPI, UploadFile, File
from PIL import Image
import onnxruntime as ort
import numpy as np
import io

# constants
NORM_MEAN = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
NORM_STD = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
CLASS_NAMES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

# load model once at startup
session = ort.InferenceSession("model/cifar10_cnn.onnx")

app = FastAPI()

@app.get("/")
def health():
    return {"status": "running"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    # read image
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((32, 32))

    # preprocess: same as training transforms
    img_array = np.array(image, dtype=np.float32) / 255.0   # [32,32,3] 0-1
    img_array = (img_array - NORM_MEAN) / NORM_STD           # normalize
    img_array = img_array.transpose(2, 0, 1)                 # HWC -> CHW
    img_array = img_array[np.newaxis, ...]                    # add batch dim [1,3,32,32]

    # run inference
    result = session.run(None, {"x": img_array})
    scores = result[0][0]

    # find prediction
    predicted = int(np.argmax(scores))

    return {
        "predicted_class": CLASS_NAMES[predicted],
        "confidence_scores": {name: float(scores[i]) for i, name in enumerate(CLASS_NAMES)}
    }