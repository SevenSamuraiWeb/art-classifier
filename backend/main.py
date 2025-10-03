from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from model_loader import predict_image  # updated prediction function
from PIL import Image
import io

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load classes
with open("classes.txt") as f:
    classes = [line.strip() for line in f]

@app.get("/")
async def root():
    return {"message": "Welcome to the Art Classifier API. Use /predict endpoint to POST an image."}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Unsupported image type. Use JPG, PNG, or WEBP.")

    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Cannot read image: {str(e)}")

    try:
        top_k = 3
        indices, probs = predict_image(img, topk=top_k)
        
        # Map indices to class labels
        predictions = [{"label": classes[i], "prob": p} for i, p in zip(indices, probs)]
        
        return {"predictions": predictions}

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")
