# 🎨 Art Style Classifier – FastAPI + PyTorch + React

An end-to-end demo project showing how to **integrate an AI model into a backend (FastAPI)** and serve predictions to a **frontend (React)**.

This project uses a pretrained **painting style classifier** (`art_classifier.pth`) that recognizes **17 art styles** from WikiArt. The goal is to **learn AI model integration** for hackathons like NASA Space Apps.

---

## 🚀 Features

* Backend: **FastAPI** serving a PyTorch model via REST API.
* Model: **Art Classifier** (CNN + SE attention, 17 styles).
* Frontend: **React** app for image upload & prediction display.
* Clean, minimal, and easy to extend.

---

## 📂 Project Structure

```
project/
│── backend/
│   ├── main.py             # FastAPI app
│   ├── model.py            # Model loading & inference
│   ├── art_classifier.pth  # Pretrained model weights (from Kaggle)
│   ├── classes.txt         # List of art styles
│   └── requirements.txt    # Backend dependencies
│
│── frontend/
│   ├── src/App.js          # React frontend
│   ├── package.json
│   └── ...
```

---

## 🖼 Supported Classes

```
Art_Nouveau, Baroque, Cubism, Early_Renaissance, Expressionism, 
High_Renaissance, Impressionism, Mannerism_Late_Renaissance, Minimalism,
Naive_Art_Primitivism, Northern_Renaissance, Pop_Art, Post_Impressionism,
Realism, Rococo, Symbolism, Ukiyo_e
```

---

## ⚙️ Setup Instructions

### 1. Clone repo

```bash
git clone https://github.com/your-username/art-classifier-demo.git
cd art-classifier-demo
```

---

### 2. Backend (FastAPI)

```bash
cd backend
python -m venv venv
source venv/bin/activate   # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Run FastAPI:

```bash
uvicorn main:app --reload
```

* API root → [http://localhost:8000](http://localhost:8000)
* Swagger docs → [http://localhost:8000/docs](http://localhost:8000/docs)

---

### 3. Frontend (React)

```bash
cd frontend
npm install
npm start
```

Frontend runs at → [http://localhost:3000](http://localhost:3000)

---

## 🔍 Usage

1. Start **backend**:

   ```bash
   uvicorn main:app --reload
   ```
2. Start **frontend**:

   ```bash
   npm start
   ```
3. Open frontend in browser.
4. Upload an image → Backend runs inference → Predictions displayed.

---

## 📡 API Endpoints

### `POST /predict`

* **Request**: multipart/form-data (`file` = image).
* **Response**:

```json
{
  "filename": "painting.jpg",
  "predictions": [
    {"class": "Cubism", "probability": 0.91},
    {"class": "Minimalism", "probability": 0.05},
    {"class": "Realism", "probability": 0.03}
  ]
}
```

---

## 🛠 Tech Stack

* **Backend**: FastAPI, PyTorch, Torchvision, Pillow
* **Frontend**: React.js, Axios
* **Model**: Art Classifier (CNN + SE attention, 17 classes, trained on WikiArt)

---

## 🚧 Next Steps

* [ ] Add multiple image uploads
* [ ] Display confidence scores as progress bars in frontend
* [ ] Deploy backend on **Render/Heroku/Fly.io**
* [ ] Deploy frontend on **Vercel/Netlify**
* [ ] Use `.env` for API URLs

---

## 📖 Credits

* Model: [fedecent/art-classifier on Kaggle](https://www.kaggle.com/models/fedecent/art-classifier)
* FastAPI + React integration demo written for **learning & hackathon preparation**


