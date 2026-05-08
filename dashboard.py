"""
JetBot Fire Patrol — Web Dashboard
===================================
Lightweight Flask server that streams the already-annotated camera frames
(MJPEG) and pushes alert state (Server-Sent Events) to any browser on the
same network.

Performance impact: near-zero.
  - push_frame() / push_alert() are just a lock + memcpy of a JPEG buffer.
  - The MJPEG generator and SSE stream each run in their own Flask thread;
    they never touch the inference loop.

Usage (called from 2_live_demo.ipynb):
    import dashboard
    dashboard.start(port=5000)          # starts server in background thread
    dashboard.push_frame(jpeg_bytes)    # call from execute() each frame
    dashboard.push_alert(mode, ...)     # call from execute() on state change
"""

import json
import threading
import time

from flask import Flask, Response

app = Flask(__name__)

# ── Shared state (written by Jupyter execute(), read by Flask threads) ─────────
_lock  = threading.Lock()
_state = {
    'frame_jpg' : b'',
    'mode'      : 'patrol',   # 'patrol' | 'alert'
    'label'     : '',
    'zone'      : '',
    'fire_conf' : 0.0,
    'smoke_conf': 0.0,
    'log'       : [],          # list of strings, newest first
}


# ── Public API called from the notebook ───────────────────────────────────────

def push_frame(jpg_bytes: bytes):
    """Store the latest annotated JPEG. Called every camera frame."""
    with _lock:
        _state['frame_jpg'] = jpg_bytes


def push_alert(mode: str, label: str = '', zone: str = '',
               fire_conf: float = 0.0, smoke_conf: float = 0.0,
               log_entry: str = ''):
    """Update alert state. Called on mode transitions and each frame for confs."""
    with _lock:
        _state['mode']       = mode
        _state['label']      = label
        _state['zone']       = zone
        _state['fire_conf']  = round(fire_conf,  3)
        _state['smoke_conf'] = round(smoke_conf, 3)
        if log_entry:
            _state['log'].insert(0, log_entry)
            _state['log'] = _state['log'][:30]   # keep last 30 events


# ── Flask routes ──────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>JetBot Fire Patrol</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: #111;
    color: #ddd;
    font-family: 'Courier New', monospace;
    padding: 16px;
  }
  h1 { color: #ff4400; font-size: 1.3em; margin-bottom: 14px; letter-spacing: 2px; }
  .grid { display: flex; gap: 16px; flex-wrap: wrap; }
  .video-panel img {
    width: 420px;
    max-width: 100%;
    border: 2px solid #333;
    border-radius: 6px;
    display: block;
  }
  .info-panel { flex: 1; min-width: 240px; display: flex; flex-direction: column; gap: 12px; }

  /* Status banner */
  .status {
    padding: 12px 16px;
    border-radius: 6px;
    font-size: 1.1em;
    font-weight: bold;
    text-align: center;
    border: 2px solid;
    transition: background 0.3s;
  }
  .patrol { background: #0d2b0d; color: #44ff88; border-color: #44ff88; }
  .alert  {
    background: #2b0d0d;
    color: #ff4400;
    border-color: #ff4400;
    animation: flash 0.6s infinite alternate;
  }
  @keyframes flash { from { opacity: 1; } to { opacity: 0.5; } }

  /* Confidence bars */
  .bars { display: flex; flex-direction: column; gap: 8px; }
  .bar-row { display: flex; align-items: center; gap: 8px; }
  .bar-label { width: 50px; font-size: 0.8em; color: #aaa; }
  .bar-bg { flex: 1; height: 16px; background: #222; border-radius: 4px; overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 4px; transition: width 0.15s; width: 0%; }
  .fire-fill  { background: linear-gradient(90deg, #ff6600, #ff2200); }
  .smoke-fill { background: linear-gradient(90deg, #ffcc00, #ff8800); }
  .bar-pct { width: 38px; font-size: 0.8em; text-align: right; color: #ccc; }

  /* Zone */
  .zone-label { font-size: 0.85em; color: #888; }
  .zone-value { font-size: 1em; color: #ddd; }

  /* Log */
  .log-title { font-size: 0.8em; color: #666; text-transform: uppercase; letter-spacing: 1px; }
  .log-box {
    background: #0d0d0d;
    border: 1px solid #2a2a2a;
    border-radius: 6px;
    padding: 8px;
    height: 220px;
    overflow-y: auto;
    font-size: 0.75em;
    line-height: 1.6;
  }
  .log-entry { border-bottom: 1px solid #1a1a1a; padding: 2px 0; }
  .log-fire  { color: #ff6644; }
  .log-smoke { color: #ffaa44; }

  /* Footer */
  .footer { margin-top: 14px; font-size: 0.7em; color: #444; }
</style>
</head>
<body>

<h1>&#x1F525; JETBOT FIRE PATROL</h1>

<div class="grid">
  <div class="video-panel">
    <img src="/video_feed" alt="Live feed">
  </div>

  <div class="info-panel">
    <div id="status" class="status patrol">PATROLLING</div>

    <div>
      <div class="zone-label">Current zone</div>
      <div id="zone" class="zone-value">—</div>
    </div>

    <div class="bars">
      <div class="bar-row">
        <div class="bar-label">Fire</div>
        <div class="bar-bg"><div id="fire-bar" class="bar-fill fire-fill"></div></div>
        <div id="fire-pct" class="bar-pct">0%</div>
      </div>
      <div class="bar-row">
        <div class="bar-label">Smoke</div>
        <div class="bar-bg"><div id="smoke-bar" class="bar-fill smoke-fill"></div></div>
        <div id="smoke-pct" class="bar-pct">0%</div>
      </div>
    </div>

    <div>
      <div class="log-title">Detection log</div>
      <div id="log" class="log-box"><em style="color:#444">No events yet.</em></div>
    </div>
  </div>
</div>

<div class="footer">JetBot &bull; YOLOv8n &bull; TensorRT FP16 &bull; auto-refresh via SSE</div>

<script>
  const src = new EventSource('/events');
  src.onmessage = function(e) {
    const d = JSON.parse(e.data);

    // Status banner
    const el = document.getElementById('status');
    if (d.mode === 'alert') {
      el.className = 'status alert';
      el.textContent = '🔥 ' + d.label + ' DETECTED — ' + d.zone;
    } else {
      el.className = 'status patrol';
      el.textContent = 'PATROLLING';
    }

    // Zone
    document.getElementById('zone').textContent = d.zone || '—';

    // Bars
    const fp = Math.round(d.fire_conf  * 100);
    const sp = Math.round(d.smoke_conf * 100);
    document.getElementById('fire-bar').style.width  = fp + '%';
    document.getElementById('smoke-bar').style.width = sp + '%';
    document.getElementById('fire-pct').textContent  = fp + '%';
    document.getElementById('smoke-pct').textContent = sp + '%';

    // Log
    if (d.log && d.log.length) {
      document.getElementById('log').innerHTML = d.log
        .map(function(t) {
          const cls = t.includes('FIRE') ? 'log-fire' : t.includes('SMOKE') ? 'log-smoke' : '';
          return '<div class="log-entry ' + cls + '">' + t + '</div>';
        }).join('');
    }
  };
  src.onerror = function() {
    console.warn('SSE disconnected — retrying...');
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
            time.sleep(0.04)   # cap at ~25 fps to the browser

    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/events')
def events():
    """Server-Sent Events — pushes state to browser every 200 ms."""
    def stream():
        while True:
            with _lock:
                payload = {k: v for k, v in _state.items() if k != 'frame_jpg'}
            yield f'data: {json.dumps(payload)}\n\n'
            time.sleep(0.2)

    return Response(stream(), mimetype='text/event-stream')


# ── Server startup ────────────────────────────────────────────────────────────

_server_thread = None

def start(port: int = 5000):
    """Start the Flask server in a background daemon thread."""
    global _server_thread
    if _server_thread and _server_thread.is_alive():
        print(f'Dashboard already running.')
        return

    def _run():
        import logging
        log = logging.getLogger('werkzeug')
        log.setLevel(logging.ERROR)   # suppress Flask request logs
        app.run(host='0.0.0.0', port=port, threaded=True, use_reloader=False)

    _server_thread = threading.Thread(target=_run, daemon=True)
    _server_thread.start()

    import socket
    ip = socket.gethostbyname(socket.gethostname())
    print(f'Dashboard started.')
    print(f'  Open on any device on the same WiFi: http://{ip}:{port}')
    print(f'  Or locally: http://localhost:{port}')
