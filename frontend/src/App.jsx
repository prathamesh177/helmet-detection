import { useState, useRef } from 'react'
import WebcamDetection from './components/WebcamDetection'
import './App.css'

function App() {
  const [selectedImage, setSelectedImage] = useState(null)
  const [detections, setDetections] = useState(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const [activeTab, setActiveTab] = useState('upload') // 'upload' or 'webcam'
  const fileInputRef = useRef(null)

  const handleImageSelect = (event) => {
    const file = event.target.files[0]
    if (file) {
      setSelectedImage(file)
      setDetections(null)
      setError('')
    }
  }

  const detectHelmets = async () => {
    if (!selectedImage) return

    setLoading(true)
    setError('')

    try {
      const formData = new FormData()
      formData.append('file', selectedImage)

      const response = await fetch('http://localhost:8000/detect', {
        method: 'POST',
        body: formData,
      })

      if (!response.ok) {
        throw new Error(`HTTP error! status: ${response.status}`)
      }

      const result = await response.json()
      setDetections(result)
    } catch (err) {
      setError(`Detection failed: ${err.message}`)
      console.error('Detection error:', err)
    } finally {
      setLoading(false)
    }
  }

  const handleWebcamDetection = (result) => {
    setDetections(result)
  }

  const getImageUrl = (file) => {
    return file ? URL.createObjectURL(file) : null
  }

  return (
    <div className="helmet-detection-app">
      <header className="app-header">
        <h1>🦺 Helmet Detection System</h1>
        <p>Real-time safety helmet detection using YOLOv8</p>
      </header>

      <main className="app-main">
        <div className="tab-navigation">
          <button 
            className={`tab-btn ${activeTab === 'upload' ? 'active' : ''}`}
            onClick={() => setActiveTab('upload')}
          >
            📤 Upload Image
          </button>
          <button 
            className={`tab-btn ${activeTab === 'webcam' ? 'active' : ''}`}
            onClick={() => setActiveTab('webcam')}
          >
            📹 Live Detection
          </button>
        </div>

        {activeTab === 'upload' && (
          <div className="upload-section">
            <input
              ref={fileInputRef}
              type="file"
              accept="image/*"
              onChange={handleImageSelect}
              style={{ display: 'none' }}
            />
            <button 
              className="upload-btn"
              onClick={() => fileInputRef.current?.click()}
            >
              📷 Choose Image
            </button>
            
            {selectedImage && (
              <div className="selected-image-info">
                <p>Selected: {selectedImage.name}</p>
                <button 
                  className="detect-btn"
                  onClick={detectHelmets}
                  disabled={loading}
                >
                  {loading ? '🔄 Detecting...' : '🔍 Detect Helmets'}
                </button>
              </div>
            )}
          </div>
        )}

        {activeTab === 'webcam' && (
          <WebcamDetection onDetection={handleWebcamDetection} />
        )}

        {error && (
          <div className="error-message">
            ❌ {error}
          </div>
        )}

        {detections && activeTab === 'upload' && (
          <div className="results-section">
            <div className="image-container">
              <div className="original-image">
                <h3>Original Image</h3>
                {selectedImage ? (
                  <img src={getImageUrl(selectedImage)} alt="Original" />
                ) : (
                  <div className="placeholder">
                    <p>No image selected</p>
                  </div>
                )}
              </div>

              <div className="detected-image">
                <h3>Detection Results</h3>
                <div className="detection-summary">
                  <p className={`message ${detections.no_helmet_count === 0 ? 'success' : 'warning'}`}>
                    {detections.message}
                  </p>
                  <div className="stats">
                    <span className="stat helmet">🦺 {detections.helmet_count}</span>
                    <span className="stat no-helmet">⚠️ {detections.no_helmet_count}</span>
                  </div>
                </div>
              </div>
            </div>

            {detections.detections.length > 0 && (
              <div className="detection-details">
                <h3>Detection Details</h3>
                <div className="detections-list">
                  {detections.detections.map((detection, index) => (
                    <div 
                      key={index} 
                      className={`detection-item ${detection.label}`}
                    >
                      <span className="label">
                        {detection.label === 'helmet' ? '🦺' : '⚠️'} {detection.label}
                      </span>
                      <span className="confidence">
                        {(detection.confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </main>
    </div>
  )
}

export default App
