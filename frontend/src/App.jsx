import { useState } from "react";

function App() {
  const [file, setFile] = useState(null);
  const [imagePreview, setImagePreview] = useState(null);
  const [predictions, setPredictions] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];
    setFile(selectedFile);
    setPredictions([]);
    setError("");

    if (selectedFile) {
      const reader = new FileReader();
      reader.onloadend = () => {
        setImagePreview(reader.result);
      };
      reader.readAsDataURL(selectedFile);
    } else {
      setImagePreview(null);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) return;

    setLoading(true);
    setPredictions([]);
    setError("");

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("http://127.0.0.1:8000/predict", {
        method: "POST",
        body: formData,
      });

      if (!res.ok) {
        const data = await res.json();
        throw new Error(data.detail || "Prediction failed");
      }

      const data = await res.json();
      setPredictions(data.predictions);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div style={{ maxWidth: "600px", margin: "2rem auto", textAlign: "center", fontFamily: "Arial" }}>
      <h1>Art Style Classifier</h1>

      <form onSubmit={handleSubmit} style={{ marginBottom: "1rem" }}>
        <input type="file" accept="image/jpeg,image/png,image/webp" onChange={handleFileChange} />
        <button type="submit" style={{ marginLeft: "1rem" }}>Predict</button>
      </form>

      {imagePreview && (
        <div style={{ marginBottom: "1rem" }}>
          <h3>Uploaded Image:</h3>
          <img 
            src={imagePreview} 
            alt="Uploaded preview" 
            style={{ maxWidth: "100%", height: "auto", borderRadius: "8px", border: "1px solid #ccc" }}
          />
        </div>
      )}

      {loading && <p>Predicting...</p>}

      {error && <p style={{ color: "red" }}>{error}</p>}

      {predictions.length > 0 && (
        <div>
          <h2>Top {predictions.length} Predictions:</h2>
          <ul style={{ listStyleType: "none", padding: 0 }}>
            {predictions.map((pred, idx) => (
              <li key={idx} style={{ marginBottom: "0.5rem" }}>
                <strong>{pred.label}</strong>: {(pred.prob * 100).toFixed(2)}%
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  );
}

export default App;
