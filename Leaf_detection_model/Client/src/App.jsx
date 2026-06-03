import { useEffect, useMemo, useState } from 'react';
import { getLeafProfile, leafCatalog } from './leafCatalog';

const apiBaseUrl = import.meta.env.VITE_API_BASE_URL ?? '';

const defaultResult = {
  prediction: '',
  confidence: 0,
};

function formatConfidence(value) {
  return Number.isFinite(value) ? `${value.toFixed(2)}%` : '0.00%';
}

export default function App() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState('');
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState('');
  const [result, setResult] = useState(defaultResult);
  const [classes, setClasses] = useState([]);
  const [isDragging, setIsDragging] = useState(false);

  const profile = useMemo(() => getLeafProfile(result.prediction), [result.prediction]);

  useEffect(() => {
    fetch(`${apiBaseUrl}/api/classes`)
      .then((response) => response.json())
      .then((data) => {
        if (Array.isArray(data.supported_classes)) {
          setClasses(data.supported_classes);
        }
      })
      .catch(() => {
        setClasses(Object.keys(leafCatalog).filter((key) => key !== 'Unknown_Condition'));
      });
  }, []);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl('');
      return undefined;
    }

    const objectUrl = URL.createObjectURL(selectedFile);
    setPreviewUrl(objectUrl);
    return () => URL.revokeObjectURL(objectUrl);
  }, [selectedFile]);

  function handleFile(file) {
    if (!file) {
      return;
    }

    if (!file.type.startsWith('image/')) {
      setError('Please choose a valid image file.');
      return;
    }

    setError('');
    setResult(defaultResult);
    setSelectedFile(file);
  }

  async function handleSubmit(event) {
    event.preventDefault();

    if (!selectedFile) {
      setError('Choose an image first.');
      return;
    }

    const formData = new FormData();
    formData.append('file', selectedFile);

    setUploading(true);
    setError('');

    try {
      const response = await fetch(`${apiBaseUrl}/api/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || 'Prediction request failed.');
      }

      setResult({
        prediction: data.prediction ?? '',
        confidence: Number(data.confidence ?? 0),
      });
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setUploading(false);
    }
  }

  return (
    <main className="page-shell">
      <section className="hero-card">
        <div>
          <p className="eyebrow">Leaf Insight Portal</p>
          <h1>Drop a leaf image, get a model-backed diagnosis, then read the action plan instantly.</h1>
          <p className="hero-copy">
            The React client handles upload and display. FastAPI performs the inference against your in-memory
            <span> .h5</span> model, then the local catalog turns the returned label into guidance.
          </p>
        </div>

        <div className="hero-stats">
          <div className="stat-card">
            <span>Backend</span>
            <strong>FastAPI</strong>
          </div>
          <div className="stat-card">
            <span>Model</span>
            <strong>best_model.h5</strong>
          </div>
          <div className="stat-card">
            <span>Output</span>
            <strong>Label + confidence</strong>
          </div>
        </div>
      </section>

      <section className="content-grid">
        <form className="panel upload-panel" onSubmit={handleSubmit}>
          <div
            className={`dropzone ${isDragging ? 'dragging' : ''}`}
            onDragOver={(event) => {
              event.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={(event) => {
              event.preventDefault();
              setIsDragging(false);
              handleFile(event.dataTransfer.files?.[0]);
            }}
          >
            <input
              className="file-input"
              type="file"
              accept="image/*"
              onChange={(event) => handleFile(event.target.files?.[0])}
            />
            <div>
              <p className="drop-title">Drag an image here or browse</p>
              <p className="drop-copy">Supported files are forwarded directly to <code>/api/predict</code>.</p>
            </div>
            <button className="ghost-button" type="button" onClick={() => document.querySelector('.file-input')?.click()}>
              Select image
            </button>
          </div>

          {previewUrl ? (
            <div className="preview-card">
              <img src={previewUrl} alt="Selected leaf preview" />
              <div className="preview-meta">
                <strong>{selectedFile?.name}</strong>
                <span>{selectedFile ? `${Math.round(selectedFile.size / 1024)} KB` : ''}</span>
              </div>
            </div>
          ) : (
            <div className="preview-placeholder">Preview appears here after selection.</div>
          )}

          <button className="submit-button" type="submit" disabled={uploading || !selectedFile}>
            {uploading ? 'Analyzing image...' : 'Run inference'}
          </button>
          {error ? <p className="error-text">{error}</p> : null}
        </form>

        <aside className="panel result-panel">
          <div className="result-header">
            <div>
              <p className="eyebrow">Latest result</p>
              <h2>{result.prediction || 'Awaiting inference'}</h2>
            </div>
            <span className="confidence-pill" style={{ background: profile.surface, color: profile.accent }}>
              {formatConfidence(result.confidence)}
            </span>
          </div>

          <p className="result-summary">{profile.summary}</p>

          <div className="info-block" style={{ borderColor: profile.accent }}>
            <span>Recommended action</span>
            <strong>{profile.action}</strong>
          </div>

          <div className="info-row">
            <span>Urgency</span>
            <strong style={{ color: profile.accent }}>{profile.urgency}</strong>
          </div>

          <div className="remedies-list">
            <h3>Suggested remedies</h3>
            <ul>
              {profile.remedies.map((item) => (
                <li key={item}>{item}</li>
              ))}
            </ul>
          </div>
        </aside>
      </section>

      <section className="panel catalog-panel">
        <div className="catalog-header">
          <div>
            <p className="eyebrow">Static mapping layer</p>
            <h2>Client-side catalog keyed to backend labels</h2>
          </div>
          <span>{classes.length} class labels loaded</span>
        </div>

        <div className="catalog-grid">
          {classes.map((label) => {
            const item = getLeafProfile(label);
            return (
              <article className="catalog-card" key={label} style={{ borderColor: item.accent }}>
                <strong>{label}</strong>
                <p>{item.summary}</p>
                <span>{item.urgency}</span>
              </article>
            );
          })}
        </div>
      </section>
    </main>
  );
}
