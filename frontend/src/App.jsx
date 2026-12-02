
import { useState } from "react";
import "./App.css";

function App() {
  const [image, setImage] = useState(null);
  const [preview, setPreview] = useState("");
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  // Handle image selection
  const handleImageChange = (event) => {
    const file = event.target.files?.[0];

    if (!file) return;

    const allowedTypes = [
      "image/jpeg",
      "image/png",
      "image/webp",
    ];

    if (!allowedTypes.includes(file.type)) {
      setError("Please upload a JPG, PNG, or WEBP image.");
      return;
    }

    if (file.size > 10 * 1024 * 1024) {
      setError("Image size must be less than 10 MB.");
      return;
    }

    setImage(file);
    setPreview(URL.createObjectURL(file));
    setResult(null);
    setError("");
  };

  // Predict plant disease
  const handlePredict = async () => {
    if (!image) {
      setError("Please upload a leaf image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    try {
      const formData = new FormData();
      formData.append("file", image);

      const response = await fetch("/predict", {
        method: "POST",
        body: formData,
      });

      // Read response safely
      const responseText = await response.text();

      if (!responseText) {
        throw new Error(
          `Backend returned an empty response. HTTP Status: ${response.status}`
        );
      }

      let data;

      try {
        data = JSON.parse(responseText);
      } catch {
        throw new Error(
          `Invalid response from backend. HTTP Status: ${response.status}. Check the FastAPI terminal.`
        );
      }

      if (!response.ok) {
        throw new Error(
          typeof data.detail === "string"
            ? data.detail
            : JSON.stringify(data.detail || data)
        );
      }

      if (data.success === false) {
        throw new Error(data.message || "Prediction failed.");
      }

      setResult(data);

    } catch (err) {
      console.error("Prediction error:", err);

      setError(
        err.message ||
        "Unable to connect to the prediction server."
      );

    } finally {
      setLoading(false);
    }
  };

  // Reset application
  const handleReset = () => {
    setImage(null);
    setPreview("");
    setResult(null);
    setError("");

    const fileInput = document.getElementById("leaf-upload");
    if (fileInput) fileInput.value = "";
  };

  // Confidence formatting
  const confidence = result
    ? Number(result.confidence) <= 1
      ? Number(result.confidence) * 100
      : Number(result.confidence)
    : 0;

  return (
    <div className="app">

      {/* NAVBAR */}
      <header className="navbar">
        <div className="logo">
          <span className="logo-icon">🌿</span>
          <span>PlantCare AI</span>
        </div>

        <nav>
          <a href="#home">Home</a>
          <a href="#detect">Detect Disease</a>
          <a href="#about">About</a>
        </nav>

        <a className="nav-button" href="#detect">
          Get Started
        </a>
      </header>

      <main>

        {/* HERO SECTION */}
        <section className="hero" id="home">
          <div className="hero-content">

            <span className="eyebrow">
              AI-POWERED PLANT HEALTH ANALYSIS
            </span>

            <h1>
              Healthy Plants,
              <br />
              <span>Better Future.</span>
            </h1>

            <p>
              Detect plant diseases using deep learning.
             <p>Upload a leaf image to check plant health.</p>
            </p>

            <a href="#detect" className="primary-button">
              Detect Disease →
            </a>

          </div>

          <div className="hero-visual">
            <div className="plant-circle">
              <span>🌱</span>
            </div>

            <div className="floating-card">
              <span>✓</span> Plant Analysis
            </div>
          </div>
        </section>

        {/* DETECTION SECTION */}
        <section className="detect-section" id="detect">

          <div className="section-heading">
            <span className="eyebrow">
              SMART DISEASE DETECTION
            </span>

            <h2>Analyze Your Plant health</h2>

            <p>
              Upload a clear image of a plant leaf
            </p>
          </div>

          <div className="upload-card">

            <div className="upload-area">

              {preview ? (
                <img
                  src={preview}
                  alt="Selected plant leaf"
                  className="preview-image"
                />
              ) : (
                <div className="upload-placeholder">
                  <div className="upload-icon">📷</div>
                  <h3>Upload Leaf Image</h3>
                  <p>Choose an image from your device</p>
                  <span>
                    JPG, PNG or WEBP · Maximum 10 MB
                  </span>
                </div>
              )}

              <input
                type="file"
                id="leaf-upload"
                accept="image/jpeg,image/png,image/webp"
                onChange={handleImageChange}
                hidden
              />

              <label
                htmlFor="leaf-upload"
                className="upload-button"
              >
                {preview ? "Change Image" : "Choose Image"}
              </label>

            </div>

            {image && (
              <p className="file-name">
                Selected: {image.name}
              </p>
            )}

            <div className="action-buttons">

              <button
                className="predict-button"
                onClick={handlePredict}
                disabled={!image || loading}
              >
                {loading ? "Analyzing..." : "Predict Disease →"}
              </button>

              <button
                className="reset-button"
                onClick={handleReset}
                disabled={loading}
              >
                Reset
              </button>

            </div>

            {loading && (
              <p className="loading-message">
                Please wait. AI is analyzing your leaf image...
              </p>
            )}

            {error && (
              <div className="error-message">
                {error}
              </div>
            )}

            {/* PREDICTION RESULT */}
            {result && (
              <div className="result-card">

                <span className="result-label">
                  PREDICTION RESULT
                </span>

                <h3>Analysis Complete ✓</h3>

                <div className="result-row">
                  <span>Plant</span>
                  <strong>
                    {result.plant || "Not available"}
                  </strong>
                </div>

                <div className="result-row">
                  <span>Disease / Condition</span>
                  <strong>
                    {result.disease || result.predicted_class || "Not available"}
                  </strong>
                </div>

                <div className="confidence-heading">
                  <span>Model confidence</span>
                  <strong>
                    {confidence.toFixed(2)}%
                  </strong>
                </div>

                <div className="confidence-track">
                  <div
                    className="confidence-fill"
                    style={{
                      width: `${Math.min(
                        100,
                        Math.max(0, confidence)
                      )}%`,
                    }}
                  />
                </div>

              </div>
            )}

          </div>
        </section>

        {/* ABOUT SECTION */}
        <section className="about-section" id="about">

          <span className="eyebrow">
            ABOUT THE PROJECT
          </span>

          <h2>Plant disease detection</h2>

          <p>
            This application uses a deep learning image
            classification model to recognize plant diseases
            from leaf images.
          </p>

        </section>

      </main>

      {/* FOOTER */}
      <footer className="footer">

        <div className="logo">
          <span className="logo-icon">🌿</span>
          <span>PlantCare AI</span>
        </div>

        <p>based on deeplearning and limited dataset</p>

      </footer>

    </div>
  );
}

export default App;
