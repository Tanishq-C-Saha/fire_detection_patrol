"""
laptop_demo.py — Fire Detection Demo (Laptop Webcam)
=====================================================
Runs YOLOv8n on your laptop webcam in real time.
Show fire/smoke images or a lighter to the camera.

Opens two views simultaneously:
  1. OpenCV window — local preview (press Q to quit)
  2. Web dashboard — http://localhost:5000  (open on any device on the same WiFi)

Usage:
    python laptop_demo.py                            # default: fire_yolov8n.onnx, camera 0
    python laptop_demo.py --model best.pt            # use PyTorch weights instead
    python laptop_demo.py --camera 1                 # if laptop has multiple cameras
    python laptop_demo.py --conf 0.35                # lower threshold = more sensitive
    python laptop_demo.py --no-window                # headless (dashboard only)
"""

import argparse
import datetime
import json
import os
import socket
import threading
import time

import cv2
import numpy as np
from flask import Flask, Response
from ultralytics import YOLO

# ── Config ────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description='Fire Detection Laptop Demo')
parser.add_argument('--model',     default='fire_yolov8n.onnx', help='Model file (.onnx or .pt)')
parser.add_argument('--conf',      type=float, default=0.45,    help='Confidence threshold (0-1)')
parser.add_argument('--iou',       type=float, default=0.45,    help='NMS IoU threshold')
parser.add_argument('--camera',    type=int,   default=0,       help='Webcam index')
parser.add_argument('--port',      type=int,   default=5000,    help='Dashboard port')
parser.add_argument('--no-window', action='store_true',         help='Skip OpenCV preview window')
args = parser.parse_args()

CLASS_NAMES  = ['fire', 'smoke']   # must match training order
DEBOUNCE_SEC = 2.0                 # min seconds between log entries for same event


# ── Shared state (written by inference loop, read by Flask threads) ───────────
_lock  = threading.Lock()
_state = {
    'frame_jpg' : b'',
    'mode'      : 'watching',   # 'watching' | 'alert'
    'label'     : '',
    'fire_conf' : 0.0,
    'smoke_conf': 0.0,
    'fps'       : 0.0,
    'log'       : [],
}


def _push_frame(jpg: bytes):
    with _lock:
        _state['frame_jpg'] = jpg


def _push_state(mode, label='', fire_conf=0.0, smoke_conf=0.0, fps=0.0, log_entry=''):
    with _lock:
        _state['mode']       = mode
        _state['label']      = label
        _state['fire_conf']  = round(fire_conf,  3)
        _state['smoke_conf'] = round(smoke_conf, 3)
        _state['fps']        = round(fps, 1)
        if log_entry:
            _state['log'].insert(0, log_entry)
            _state['log'] = _state['log'][:30]


# ── Flask app ─────────────────────────────────────────────────────────────────
app = Flask(__name__)

_HTML = """\
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fire Detection — Laptop Demo</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: #111; color: #ddd; font-family: 'Courier New', monospace; padding: 18px; }
  h1   { color: #ff4400; font-size: 1.25em; margin-bottom: 14px; letter-spacing: 2px; }
  .grid { display: flex; gap: 16px; flex-wrap: wrap; }

  /* Video */
  .video-panel img {
    width: 480px; max-width: 100%;
    border: 2px solid #333; border-radius: 6px; display: block;
  }

  /* Side panel */
  .info-panel { flex: 1; min-width: 240px; display: flex; flex-direction: column; gap: 12px; }

  /* Status */
  .status {
    padding: 12px 16px; border-radius: 6px;
    font-size: 1.1em; font-weight: bold; text-align: center; border: 2px solid;
  }
  .watching { background: #0d1f2d; color: #44aaff; border-color: #44aaff; }
  .alert    {
    background: #2b0d0d; color: #ff4400; border-color: #ff4400;
    animation: flash 0.5s infinite alternate;
  }
  @keyframes flash { from { opacity: 1; } to { opacity: 0.45; } }

  /* Bars */
  .bar-row   { display: flex; align-items: center; gap: 8px; }
  .bar-label { width: 54px; font-size: 0.8em; color: #aaa; }
  .bar-bg    { flex: 1; height: 18px; background: #222; border-radius: 4px; overflow: hidden; }
  .bar-fill  { height: 100%; border-radius: 4px; transition: width 0.15s; width: 0%; }
  .fire-fill  { background: linear-gradient(90deg, #ff6600, #ff2200); }
  .smoke-fill { background: linear-gradient(90deg, #ffcc00, #ff8800); }
  .bar-pct   { width: 40px; font-size: 0.8em; text-align: right; color: #ccc; }

  /* Stats */
  .stat-row  { display: flex; gap: 16px; font-size: 0.8em; color: #666; }
  .stat-val  { color: #aaa; }

  /* Log */
  .log-title { font-size: 0.75em; color: #555; text-transform: uppercase; letter-spacing: 1px; }
  .log-box   {
    background: #0d0d0d; border: 1px solid #222; border-radius: 6px;
    padding: 8px; height: 240px; overflow-y: auto;
    font-size: 0.75em; line-height: 1.7;
  }
  .log-fire  { color: #ff6644; }
  .log-smoke { color: #ffaa44; }
  .log-entry { border-bottom: 1px solid #1a1a1a; padding: 1px 0; }
  .empty     { color: #333; font-style: italic; }

  .footer { margin-top: 14px; font-size: 0.68em; color: #333; }
</style>
</head>
<body>

<h1>&#x1F525; FIRE DETECTION — LAPTOP DEMO</h1>

<div class="grid">
  <div class="video-panel">
    <img src="/video_feed" alt="Live webcam">
  </div>

  <div class="info-panel">

    <div id="status" class="status watching">WATCHING</div>

    <div style="display:flex;flex-direction:column;gap:8px;">
      <div class="bar-row">
        <div class="bar-label">Fire</div>
        <div class="bar-bg"><div id="fire-bar"  class="bar-fill fire-fill"></div></div>
        <div id="fire-pct"  class="bar-pct">0%</div>
      </div>
      <div class="bar-row">
        <div class="bar-label">Smoke</div>
        <div class="bar-bg"><div id="smoke-bar" class="bar-fill smoke-fill"></div></div>
        <div id="smoke-pct" class="bar-pct">0%</div>
      </div>
    </div>

    <div class="stat-row">
      <span>FPS: <span id="fps" class="stat-val">—</span></span>
      <span>Model: <span class="stat-val">YOLOv8n</span></span>
    </div>

    <div>
      <div class="log-title">Detection log</div>
      <div id="log" class="log-box">
        <span class="empty">No detections yet — show a flame to the camera.</span>
      </div>
    </div>

  </div>
</div>

<div class="footer">
  YOLOv8n &bull; OpenCV webcam &bull; Flask MJPEG &bull; SSE updates every 200 ms
</div>

<script>
  const src = new EventSource('/events');
  src.onmessage = function(e) {
    const d = JSON.parse(e.data);

    const el = document.getElementById('status');
    if (d.mode === 'alert') {
      el.className = 'status alert';
      el.textContent = '\\uD83D\\uDD25 ' + d.label + ' DETECTED';
    } else {
      el.className = 'status watching';
      el.textContent = 'WATCHING';
    }

    const fp = Math.round(d.fire_conf  * 100);
    const sp = Math.round(d.smoke_conf * 100);
    document.getElementById('fire-bar').style.width   = fp + '%';
    document.getElementById('smoke-bar').style.width  = sp + '%';
    document.getElementById('fire-pct').textContent   = fp + '%';
    document.getElementById('smoke-pct').textContent  = sp + '%';
    document.getElementById('fps').textContent        = d.fps || '—';

    if (d.log && d.log.length) {
      document.getElementById('log').innerHTML = d.log.map(function(t) {
        const cls = t.includes('FIRE') ? 'log-fire' : t.includes('SMOKE') ? 'log-smoke' : '';
        return '<div class="log-entry ' + cls + '">' + t + '</div>';
      }).join('');
    }
  };
</script>
</body>
</html>"""


@app.route('/')
def index():
    return _HTML


@app.route('/video_feed')
def video_feed():
    def generate():
        while True:
            with _lock:
                frame = _state['frame_jpg']
            if frame:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
            time.sleep(0.04)   # cap browser stream at ~25 fps
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/events')
def events():
    def stream():
        while True:
            with _lock:
                payload = {k: v for k, v in _state.items() if k != 'frame_jpg'}
            yield f'data: {json.dumps(payload)}\n\n'
            time.sleep(0.2)
    return Response(stream(), mimetype='text/event-stream')


def _start_flask(port):
    import logging
    logging.getLogger('werkzeug').setLevel(logging.ERROR)
    app.run(host='0.0.0.0', port=port, threaded=True, use_reloader=False)


# ── Inference loop ────────────────────────────────────────────────────────────
def run():
    # Resolve model path relative to this script's directory
    script_dir  = os.path.dirname(os.path.abspath(__file__))
    model_path  = args.model if os.path.isabs(args.model) \
                  else os.path.join(script_dir, args.model)

    if not os.path.exists(model_path):
        print(f'Model not found: {model_path}')
        print('Make sure fire_yolov8n.onnx is in the same folder as this script.')
        return

    print(f'Loading model : {model_path}')
    model = YOLO(model_path)

    # ONNX models run via onnxruntime — force CPU to avoid CUDA binding errors.
    # PyTorch .pt files can use the GPU directly.
    is_onnx     = model_path.endswith('.onnx')
    infer_device = 'cpu' if is_onnx else (0 if __import__('torch').cuda.is_available() else 'cpu')
    print(f'Backend       : {"ONNX/CPU" if is_onnx else "PyTorch/GPU" if infer_device == 0 else "PyTorch/CPU"}')
    print(f'Confidence    : {args.conf}')
    print(f'Camera index  : {args.camera}')

    # Open webcam
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f'Cannot open camera {args.camera}')
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    # Start Flask dashboard in background
    t = threading.Thread(target=_start_flask, args=(args.port,), daemon=True)
    t.start()
    try:
        ip = socket.gethostbyname(socket.gethostname())
    except Exception:
        ip = 'localhost'
    print(f'\nDashboard → http://localhost:{args.port}')
    print(f'On same WiFi → http://{ip}:{args.port}')
    print('Press  Q  in the preview window to quit.\n')

    # FPS tracking
    fps        = 0.0
    fps_frames = 0
    fps_t0     = time.time()

    # Alert debounce
    last_log_t = 0.0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print('Camera read failed — check camera index.')
                break

            # ── YOLOv8 inference ───────────────────────────────────────────────
            results    = model.predict(frame, conf=args.conf, iou=args.iou,
                                       device=infer_device, verbose=False)
            detections = []
            for box in results[0].boxes:
                detections.append({
                    'label': CLASS_NAMES[int(box.cls)],
                    'conf' : float(box.conf),
                    'box'  : box.xyxy[0].cpu().numpy().tolist(),
                })

            # ── Confidence values ──────────────────────────────────────────────
            fire_conf  = max((d['conf'] for d in detections if d['label'] == 'fire'),  default=0.0)
            smoke_conf = max((d['conf'] for d in detections if d['label'] == 'smoke'), default=0.0)
            hazard     = len(detections) > 0

            # ── Draw bounding boxes ────────────────────────────────────────────
            for det in detections:
                x1, y1, x2, y2 = (int(v) for v in det['box'])
                color = (0, 0, 255) if det['label'] == 'fire' else (0, 128, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
                cv2.putText(frame, f"{det['label']} {det['conf']:.0%}",
                            (x1, max(y1 - 8, 16)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # ── Alert overlay ──────────────────────────────────────────────────
            if hazard:
                cv2.putText(frame, 'FIRE DETECTED', (8, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)

            # ── FPS ───────────────────────────────────────────────────────────
            fps_frames += 1
            elapsed = time.time() - fps_t0
            if elapsed >= 1.0:
                fps       = fps_frames / elapsed
                fps_frames = 0
                fps_t0    = time.time()
            cv2.putText(frame, f'{fps:.0f} FPS', (frame.shape[1] - 80, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 0), 2)

            # ── Build log entry (debounced) ────────────────────────────────────
            log_entry = ''
            now = time.time()
            if hazard and now - last_log_t > DEBOUNCE_SEC:
                best      = max(detections, key=lambda d: d['conf'])
                ts        = datetime.datetime.now().strftime('%H:%M:%S')
                log_entry = f'[{ts}] {best["label"].upper()} | conf={best["conf"]:.2f}'
                last_log_t = now

            # ── Push to dashboard ──────────────────────────────────────────────
            mode       = 'alert' if hazard else 'watching'
            best_label = max(detections, key=lambda d: d['conf'])['label'].upper() \
                         if detections else ''
            _push_state(mode, label=best_label,
                        fire_conf=fire_conf, smoke_conf=smoke_conf,
                        fps=fps, log_entry=log_entry)

            _, jpg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            _push_frame(jpg.tobytes())

            # ── Local preview window ───────────────────────────────────────────
            if not args.no_window:
                cv2.imshow('Fire Detection (Q to quit)', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

    except KeyboardInterrupt:
        print('\nStopped by user.')
    finally:
        cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()
        print('Camera released.')


if __name__ == '__main__':
    run()
