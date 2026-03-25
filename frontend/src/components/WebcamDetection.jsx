import { useState, useRef, useEffect, useCallback } from 'react'

const WebcamDetection = ({ onDetection }) => {
  const [isStreaming, setIsStreaming] = useState(false)
  const [isDetecting, setIsDetecting] = useState(false)
  const [error, setError] = useState('')
  const [detections, setDetections] = useState([])
  const [stats, setStats] = useState({ helmet: 0, no_helmet: 0, person: 0 })
  
  const videoRef = useRef(null)
  const canvasRef = useRef(null)
  const streamRef = useRef(null)
  const detectionIntervalRef = useRef(null)

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { 
          width: { ideal: 640 },
          height: { ideal: 480 },
          facingMode: 'user'
        }
      })
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream
        streamRef.current = stream
        
        // Wait for video to be ready
        videoRef.current.onloadedmetadata = () => {
          videoRef.current.play()
          setIsStreaming(true)
          setError('')
        }
      }
    } catch (err) {
      setError('Failed to access webcam. Please ensure camera permissions are granted.')
      console.error('Webcam error:', err)
    }
  }

  const stopWebcam = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop())
      streamRef.current = null
    }
    
    if (videoRef.current) {
      videoRef.current.srcObject = null
    }
    
    if (detectionIntervalRef.current) {
      clearInterval(detectionIntervalRef.current)
      detectionIntervalRef.current = null
    }
    
    setIsStreaming(false)
    setIsDetecting(false)
    setDetections([])
    setStats({ helmet: 0, no_helmet: 0, person: 0 })
  }

  const captureFrame = useCallback(() => {
    if (!videoRef.current || !canvasRef.current || !isStreaming) return null

    const video = videoRef.current
    const canvas = canvasRef.current
    const context = canvas.getContext('2d')

    // Set canvas size to match video
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480
    
    // Draw current video frame to canvas
    context.drawImage(video, 0, 0, canvas.width, canvas.height)

    return canvas.toDataURL('image/jpeg', 0.8)
  }, [isStreaming])

  const drawDetections = useCallback((detectionData) => {
    if (!canvasRef.current || !videoRef.current) return

    const video = videoRef.current
    const canvas = canvasRef.current
    const context = canvas.getContext('2d')

    // Ensure canvas size matches video
    canvas.width = video.videoWidth || 640
    canvas.height = video.videoHeight || 480

    // Clear and draw video frame
    context.clearRect(0, 0, canvas.width, canvas.height)
    context.drawImage(video, 0, 0, canvas.width, canvas.height)

    // Draw detection boxes
    if (detectionData.detections && detectionData.detections.length > 0) {
      detectionData.detections.forEach(detection => {
        const [x1, y1, x2, y2] = detection.box
        const color = detection.label === 'helmet' ? '#28a745' : 
                     detection.label === 'no_helmet' ? '#dc3545' : '#fd7e14'
        
        // Draw bounding box
        context.strokeStyle = color
        context.lineWidth = 3
        context.strokeRect(x1, y1, x2 - x1, y2 - y1)
        
        // Draw label background
        const label = `${detection.label} ${(detection.confidence * 100).toFixed(0)}%`
        context.font = '16px Arial'
        const textWidth = context.measureText(label).width
        
        context.fillStyle = color
        context.fillRect(x1, y1 - 25, textWidth + 8, 25)
        
        // Draw label text
        context.fillStyle = 'white'
        context.fillText(label, x1 + 4, y1 - 8)
      })
    }

    // Draw stats banner
    const bannerHeight = 40
    context.fillStyle = 'rgba(0, 0, 0, 0.7)'
    context.fillRect(0, 0, canvas.width, bannerHeight)
    
    context.fillStyle = 'white'
    context.font = 'bold 18px Arial'
    const personCount = detectionData.detections ? detectionData.detections.filter(d => d.label === 'person').length : 0
    const statsText = `🦺 ${detectionData.helmet_count || 0}  ⚠️ ${detectionData.no_helmet_count || 0}  👤 ${personCount}`
    context.fillText(statsText, 10, 25)

    // Draw status message
    const status = (detectionData.no_helmet_count || 0) === 0 && (detectionData.helmet_count || 0) > 0 ? '✅ All helmets on' :
                  (detectionData.no_helmet_count || 0) > 0 ? '⚠️ HELMET MISSING!' : '🔍 Scanning...'
    const statusColor = (detectionData.no_helmet_count || 0) === 0 && (detectionData.helmet_count || 0) > 0 ? '#28a745' :
                       (detectionData.no_helmet_count || 0) > 0 ? '#ffc107' : '#6c757d'
    
    context.fillStyle = statusColor
    context.font = 'bold 20px Arial'
    const statusWidth = context.measureText(status).width
    context.fillText(status, (canvas.width - statusWidth) / 2, 25)
  }, [])

  const runDetection = useCallback(async () => {
    if (!isStreaming || !isDetecting) return

    try {
      const imageData = captureFrame()
      if (!imageData) {
        console.log('Failed to capture frame')
        return
      }

      // Convert data URL to blob
      const response = await fetch(imageData)
      const blob = await response.blob()
      
      // Create FormData for API
      const formData = new FormData()
      formData.append('file', blob, 'webcam_frame.jpg')

      // Send to detection API without timeout for better reliability
      const detectionResponse = await fetch('http://localhost:8000/detect', {
        method: 'POST',
        body: formData
      })

      if (!detectionResponse.ok) {
        throw new Error(`Detection failed: ${detectionResponse.status}`)
      }

      const result = await detectionResponse.json()
      
      setDetections(result.detections || [])
      setStats({
        helmet: result.helmet_count || 0,
        no_helmet: result.no_helmet_count || 0,
        person: result.detections ? result.detections.filter(d => d.label === 'person').length : 0
      })

      // Draw detections on canvas
      drawDetections(result)

      // Notify parent component
      if (onDetection) {
        onDetection(result)
      }

    } catch (err) {
      console.error('Detection error:', err)
      // Don't show error to user immediately, just log it
      // The detection will retry automatically
    }

    // Schedule next detection only if still detecting
    if (isDetecting && detectionIntervalRef.current) {
      detectionIntervalRef.current = setTimeout(runDetection, 2000) // Run every 2 seconds
    }
  }, [isStreaming, isDetecting, captureFrame, drawDetections, onDetection])

  const startDetection = async () => {
    if (!isStreaming) return
    
    // First test if backend is accessible
    try {
      console.log('Testing backend connection...')
      const healthResponse = await fetch('http://localhost:8000/health')
      if (!healthResponse.ok) {
        throw new Error('Backend not responding')
      }
      const healthData = await healthResponse.json()
      console.log('Backend health:', healthData)
      
      if (!healthData.detector_loaded) {
        setError('Backend detector not loaded. Please restart the backend.')
        return
      }
    } catch (err) {
      console.error('Backend connection failed:', err)
      setError('Cannot connect to backend. Please ensure it is running on http://localhost:8000')
      return
    }
    
    console.log('Starting detection...')
    setIsDetecting(true)
    // Start first detection immediately
    setTimeout(runDetection, 500)
  }

  const stopDetection = () => {
    console.log('Stopping detection...')
    setIsDetecting(false)
    if (detectionIntervalRef.current) {
      clearTimeout(detectionIntervalRef.current)
      detectionIntervalRef.current = null
    }
  }

  useEffect(() => {
    return () => {
      stopWebcam()
    }
  }, [])

  useEffect(() => {
    if (isDetecting) {
      // Clear any existing interval
      if (detectionIntervalRef.current) {
        clearTimeout(detectionIntervalRef.current)
      }
      runDetection()
    } else {
      if (detectionIntervalRef.current) {
        clearTimeout(detectionIntervalRef.current)
        detectionIntervalRef.current = null
      }
    }
  }, [isDetecting, runDetection])

  return (
    <div className="webcam-detection">
      <div className="webcam-controls">
        <h3>📹 Real-time Detection</h3>
        
        {!isStreaming ? (
          <button onClick={startWebcam} className="btn btn-primary">
            📷 Start Webcam
          </button>
        ) : (
          <div className="webcam-active">
            <button onClick={stopWebcam} className="btn btn-danger">
              ⏹️ Stop Webcam
            </button>
            
            {!isDetecting ? (
              <button onClick={startDetection} className="btn btn-success">
                🔍 Start Detection
              </button>
            ) : (
              <button onClick={stopDetection} className="btn btn-warning">
                ⏸️ Stop Detection
              </button>
            )}
          </div>
        )}
      </div>

      {error && (
        <div className="error-message">
          ❌ {error}
        </div>
      )}

      <div className="webcam-view">
        <div className="video-container">
          <video
            ref={videoRef}
            autoPlay
            playsInline
            muted
            style={{ display: isStreaming && !isDetecting ? 'block' : 'none' }}
          />
          <canvas
            ref={canvasRef}
            style={{ display: isDetecting ? 'block' : 'none' }}
          />
          
          {!isStreaming && (
            <div className="webcam-placeholder">
              <p>📷 Click "Start Webcam" to begin</p>
            </div>
          )}
        </div>

        {isStreaming && (
          <div className="detection-stats">
            <div className="stat-card helmet">
              <span className="stat-icon">🦺</span>
              <span className="stat-value">{stats.helmet}</span>
              <span className="stat-label">Helmets</span>
            </div>
            <div className="stat-card no-helmet">
              <span className="stat-icon">⚠️</span>
              <span className="stat-value">{stats.no_helmet}</span>
              <span className="stat-label">No Helmets</span>
            </div>
            <div className="stat-card person">
              <span className="stat-icon">👤</span>
              <span className="stat-value">{stats.person}</span>
              <span className="stat-label">Persons</span>
            </div>
          </div>
        )}
      </div>

      {detections.length > 0 && (
        <div className="detection-list">
          <h4>Current Detections</h4>
          {detections.map((detection, index) => (
            <div key={index} className={`detection-item ${detection.label}`}>
              <span className="label">
                {detection.label === 'helmet' ? '🦺' : 
                 detection.label === 'no_helmet' ? '⚠️' : '👤'} {detection.label}
              </span>
              <span className="confidence">
                {(detection.confidence * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  )
}

export default WebcamDetection
