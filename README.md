# Fire Detection Patrol Robot

**Platform:** NVIDIA Jetson Nano (JetBot) · **Model:** YOLOv8n → TensorRT FP16 · **Task:** Autonomous fire & smoke detection with alert and manual override

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [System Architecture](#2-system-architecture)
3. [Hardware Requirements](#3-hardware-requirements)
4. [Software Stack](#4-software-stack)
5. [Dataset](#5-dataset)
6. [Training Pipeline](#6-training-pipeline)
7. [Model & Inference Pipeline](#7-model--inference-pipeline)
8. [YOLOv8 Output Format & Postprocessing](#8-yolov8-output-format--postprocessing)
9. [State Machine](#9-state-machine)
10. [Patrol Strategy](#10-patrol-strategy)
11. [Fire Localisation & Turn-to-Face Logic](#11-fire-localisation--turn-to-face-logic)
12. [Dashboard Architecture](#12-dashboard-architecture)
13. [Manual Drive Mode](#13-manual-drive-mode)
14. [Alert System](#14-alert-system)
15. [Key Parameters Reference](#15-key-parameters-reference)
16. [File Structure](#16-file-structure)
17. [Setup & Run Order](#17-setup--run-order)
18. [Design Decisions & Trade-offs](#18-design-decisions--trade-offs)
19. [Known Limitations & Future Work](#19-known-limitations--future-work)

---

## 1. Project Overview

This project turns a NVIDIA JetBot into an autonomous fire and smoke detection patrol robot.
The robot sweeps a room in a zigzag pattern, running a real-time YOLOv8n object detector on every camera frame. When fire or smoke is detected above a confidence threshold, the robot:

1. Stops immediately
2. Turns its camera to **face the fire** (bounding-box-guided steering)
3. Triggers a buzzer + LED alert
4. Flashes a web dashboard visible on any device on the same Wi-Fi network
5. Waits for a human to assess and press **Reset Patrol**

A **manual override mode** lets an operator take control via keyboard or on-screen D-pad at any time, useful for navigating to a suspected hazard or performing pre-deployment checks.

### Why this matters

Early fire detection is critical. A robot that can patrol autonomously, detect fire visually, and immediately alert human operators adds a layer of monitoring that static smoke detectors cannot provide — it can follow a programmed patrol route, see through low-lying smoke, and provide a live camera feed to a remote operator.

---

## 2. System Architecture

### End-to-end pipeline

```
YOUR LAPTOP (GPU)                          JETBOT (Jetson Nano)
─────────────────────────────              ──────────────────────────────────────

  Roboflow dataset download                USB webcam (640x480)
         |                                        |
  YOLOv8n fine-tuning                      +------v-------------------------------+
  (50 epochs, 640x640)                     |   camera loop  (15 FPS cap)         |
         |                                 +------+-------------------------------+
  ONNX export                                     |  BGR frame
  (opset=12, static, FP32)          +-------------v---------------------------+
         |                          |   FireDetectorTRT                       |
         |   -- scp / upload -->    |   pycuda DMA -> TRT FP16 engine ->      |
                                    |   postprocess -> detections[]           |
                                    +-------------+---------------------------+
                                                  |
                                    +-------------v---------------------------+
                                    |         State Machine                   |
                                    |  AUTO:  patrol_drive / alert            |
                                    |  MANUAL: user controls motors           |
                                    +----+------------------+-----------------+
                                         |                  |
                                +--------v---+   +----------v--------------+
                                |  Robot     |   |  Dashboard              |
                                |  motors    |   |  Jupyter widgets        |
                                |  GPIO      |   |  Flask MJPEG + SSE      |
                                +------------+   +-------------------------+
```

### TensorRT compilation (one-time, on JetBot)

```
fire_yolov8n.onnx  -->  trtexec --fp16  -->  fire_yolov8n.trt
   (FP32, ~12 MB)         (3-8 min)            (FP16, ~6 MB)
```

TRT engines are **device-specific** — an engine compiled on a desktop GPU cannot run on Jetson. Compilation must happen on the target Jetson board.

---

## 3. Hardware Requirements

| Component | Specification | Notes |
|---|---|---|
| **Robot base** | NVIDIA JetBot | Jetson Nano 4 GB module |
| **SoC** | NVIDIA Jetson Nano | 128-core Maxwell GPU, 4 GB LPDDR4 |
| **JetPack** | 4.6.4 (L4T R32.7.6) | CUDA 10.2, cuDNN 8.2, TensorRT 8.2.1 |
| **Camera** | USB webcam (any UVC-compatible) | 640x480 minimum; replaces low-res CSI camera |
| **GPIO** | Buzzer on pin 18, LED on pin 16 | Optional — system works without GPIO |
| **Training machine** | Any laptop/desktop with CUDA GPU | RTX 5070 Ti used during development |
| **Training VRAM** | >= 4 GB | 8 GB+ recommended for batch=16 |
| **Network** | Wi-Fi | For web dashboard access |

---

## 4. Software Stack

| Layer | Library / Tool | Version / Notes |
|---|---|---|
| **Training** | `ultralytics` (YOLOv8) | Latest; run on laptop |
| **Dataset** | `roboflow` | Download helper |
| **ONNX export** | `onnx`, `onnxsim` | Opset 12 for TRT 8.x compatibility |
| **TRT compilation** | `trtexec` | Ships with JetPack at `/usr/src/tensorrt/bin/` |
| **Inference** | `tensorrt` + `pycuda` | Raw engine execution, no ultralytics at runtime |
| **Camera** | `OpenCV` (`cv2.VideoCapture`) | V4L2 backend, USB webcam |
| **Robot control** | `jetbot.Robot` | I2C to Adafruit motor driver |
| **GPIO alerts** | `Jetson.GPIO` | BCM pin numbering |
| **Web dashboard** | `Flask` | MJPEG stream + Server-Sent Events |
| **Notebook UI** | `ipywidgets` | Confidence bars, D-pad, mode toggle |
| **Container** | Docker (JetBot official image) | `jetbot_jupyter` container on port 8888 |

### Conda environment (laptop training only)

```bash
conda create -n fire-detection python=3.10 -y
conda activate fire-detection
pip install ultralytics roboflow onnx onnxsim jupyter
```

The JetBot Docker container already has all runtime dependencies (TensorRT, pycuda, OpenCV, Flask, ipywidgets).

---

## 5. Dataset

### Source

**Fire and Smoke Detection** — published on Roboflow by Middle East Technical University.

| Split | Images | Annotation format |
|---|---|---|
| Train | 13,423 | YOLOv8 (`.txt` per image) |
| Validation | 1,277 | YOLOv8 |
| Test | 637 | YOLOv8 |
| **Total** | **15,337** | 2 classes |

### Classes

| Index | Name | Description |
|---|---|---|
| 0 | `fire` | Open flame, glowing embers |
| 1 | `smoke` | Visible smoke plumes, haze |

The class order is critical — it must match `CLASS_NAMES` in both the training config and the inference notebook. The model output tensor column index corresponds directly to this order.

### Augmentation strategy

Augmentations were tuned specifically for fire and smoke, which are strongly affected by lighting and colour:

| Parameter | Value | Rationale |
|---|---|---|
| `hsv_h` | 0.015 | Small hue shift — fire colour range is narrow (orange-red) |
| `hsv_s` | 0.5 | Large saturation variation — smoke can be near-grey |
| `hsv_v` | 0.4 | Large brightness variation — fire at night vs. daylight |
| `fliplr` | 0.5 | Fire has no left/right asymmetry; safe to flip |
| `flipud` | 0.0 | Upside-down fire is not a real scenario |
| `mosaic` | 1.0 | Always-on; improves small-object detection across scales |

### data.yaml path fix

Roboflow downloads `data.yaml` with paths like `../train/images` that resolve incorrectly when the YAML is at the dataset root. The training notebook rewrites them:

```python
cfg['path']  = dataset.location   # absolute dataset root
cfg['train'] = 'train/images'     # relative to root
cfg['val']   = 'valid/images'
cfg['test']  = 'test/images'
```

Without this fix, YOLOv8 finds 0 images and the training loop exits immediately.

---

## 6. Training Pipeline

### Model selection: why YOLOv8n

| Variant | Parameters | mAP50 (COCO) | Jetson Nano latency (TRT FP16) |
|---|---|---|---|
| YOLOv8n | 3.2 M | 37.3% | **< 50 ms** |
| YOLOv8s | 11.2 M | 44.9% | ~120 ms |
| YOLOv8m | 25.9 M | 50.2% | ~300 ms |

YOLOv8n (nano) is the only variant that achieves real-time performance on a Jetson Nano with TRT FP16. Larger models exceed the 50 ms latency budget that keeps the patrol loop responsive and the robot steerable.

### Training configuration

```python
model.train(
    data     = DATA_YAML,
    epochs   = 50,          # sufficient for convergence on 13 k images
    imgsz    = 640,         # standard YOLO resolution; matches TRT engine
    batch    = 16,          # reduce to 8 if OOM
    device   = 'cuda',
    patience = 15,          # early stopping — prevents overfitting
    hsv_h    = 0.015,
    hsv_s    = 0.5,
    hsv_v    = 0.4,
    flipud   = 0.0,
    fliplr   = 0.5,
    mosaic   = 1.0,
)
```

### Validation baseline

The pre-trained Roboflow model baseline: **mAP@50 = 0.612**.
After fine-tuning on the full training split, mAP@50 typically reaches **0.70–0.78** depending on GPU and training run variance.

---

## 7. Model & Inference Pipeline

### ONNX export settings

```python
model.export(
    format   = 'onnx',
    imgsz    = 640,
    opset    = 12,      # TRT 8.x on Jetson supports up to opset 12
    simplify = True,    # onnxsim removes redundant ops -> smaller, faster TRT build
    half     = False,   # keep FP32 in ONNX; Jetson does FP16 during TRT compilation
    dynamic  = False,   # fixed batch=1; required for static TRT engine
)
```

**Why opset 12?**
TensorRT 8.2.1 on JetPack 4.6.4 supports ONNX opsets up to 12. A higher opset causes operators to be silently unsupported or the build to fail outright.

**Why `dynamic=False`?**
A static-shape model lets TRT apply the most aggressive layer fusion and kernel tuning. Dynamic shapes require the `--minShapes/--optShapes/--maxShapes` flags in trtexec, which are **invalid for static models** and cause:
```
[E] Static model does not take explicit shapes since the shape of
    inference tensors will be determined by the model itself
[E] Building engine failed
```

### TensorRT FP16 engine build

```bash
trtexec \
  --onnx=fire_yolov8n.onnx \
  --saveEngine=fire_yolov8n.trt \
  --fp16 \
  --workspace=4096
```

| Flag | Effect |
|---|---|
| `--fp16` | Enables FP16 compute where numerically safe. ~2x throughput vs FP32 on Maxwell. |
| `--workspace=4096` | 4 GB scratch memory for layer optimisation during build only — not runtime usage. |

Build time: **3–8 minutes** on Jetson Nano. Only needs to run once per model. Output engine is ~6 MB.

### Raw pycuda inference (FireDetectorTRT)

Ultralytics' built-in TRT loader only works with engines it compiled itself (they embed proprietary metadata). Since we use `trtexec`, we perform inference with raw pycuda bindings:

```
CPU (page-locked)             GPU                       CPU (page-locked)
+-----------------+  DMA async  +---------------+  DMA async  +----------------+
|  h_inp          | ----------> |  TRT engine   | ----------> |  h_out         |
| (1, 3, 640, 640)|             |  FP16 compute |             | (1, 6, 8400)   |
|  float32        |             |               |             |  float32       |
+-----------------+             +---------------+             +----------------+
      ^                                                               |
      |  preprocess                                                   |  postprocess
      |  resize -> RGB -> /255 -> CHW                                 |  transpose -> NMS
```

**Page-locked (pinned) memory** is allocated once at engine load, not per frame. This enables true asynchronous DMA — the CPU does not busy-wait while the GPU computes. A CUDA stream serialises the three async operations: `memcpy_htod -> execute_async_v2 -> memcpy_dtoh`. `stream.synchronize()` then blocks until all three complete.

### Preprocessing steps

```
BGR frame (any resolution)
    |  cv2.resize(frame, (640, 640))
    |  cv2.cvtColor(BGR -> RGB)
    |  .astype(float32) / 255.0          normalize to [0.0, 1.0]
    |  .transpose(2, 0, 1)               HWC -> CHW layout
    |  [np.newaxis]                      add batch dimension: (1, 3, 640, 640)
    v
np.copyto(h_inp, ...)                    zero-copy into pinned buffer
```

---

## 8. YOLOv8 Output Format & Postprocessing

### Output tensor shape

```
Tensor shape: (1, 6, 8400)
               |  |  |
               |  |  +-- 8400 anchor positions (grid cells across 3 scales)
               |  +------ 6 values per anchor: [cx, cy, w, h, fire_conf, smoke_conf]
               +--------- batch size = 1
```

The number of values per anchor is `4 + nc` where `nc` is the number of classes. With `nc=2` (fire, smoke), each anchor carries 6 values.

### Where do the 8400 anchors come from?

YOLOv8 uses an **anchor-free** detection head. It predicts one bounding box per grid cell across three feature map scales derived from the FPN backbone:

| Feature map | Stride | Grid size (for 640x640 input) | Grid cells |
|---|---|---|---|
| P3 (large receptive field) | 8 px | 80 x 80 | 6,400 |
| P4 | 16 px | 40 x 40 | 1,600 |
| P5 (small receptive field) | 32 px | 20 x 20 | 400 |
| **Total** | | | **8,400** |

Smaller stride = larger feature map = detects larger objects (fire close up).
Larger stride = smaller feature map = detects smaller objects (fire far away).

### Postprocessing pipeline

```python
# Step 1: Transpose to (8400, 6) — one row per anchor
out = h_out[0].T

# Step 2: Split coordinates from class scores
box_coords   = out[:, :4]          # cx, cy, w, h  (640-px space)
class_scores = out[:, 4:]          # (8400, 2)

# Step 3: Per-anchor argmax to get class ID and confidence
class_ids = argmax(class_scores, axis=1)
confs     = class_scores[arange(8400), class_ids]

# Step 4: Confidence threshold filter  -- drop 90%+ of anchors
keep = confs > CONF_THRESH          # CONF_THRESH = 0.45

# Step 5: Scale from 640-px space to original frame pixels
sx = orig_width  / 640
sy = orig_height / 640
x1 = (cx - w/2) * sx
y1 = (cy - h/2) * sy
x2 = (cx + w/2) * sx
y2 = (cy + h/2) * sy

# Step 6: Non-Maximum Suppression -- remove overlapping boxes for same object
indices = cv2.dnn.NMSBoxes(boxes_xywh, confs, CONF_THRESH, IOU_THRESH)
```

**Why `cv2.dnn.NMSBoxes` instead of `torchvision.ops.nms`?**
`torchvision` is not installed on the Jetson Nano Python 3.6 runtime and cannot be easily added. OpenCV's NMS is a pure C++ implementation always available with the system OpenCV.

### Bounding box coordinate system

```
(0, 0) ------------------------------------------------- (frame_w, 0)
  |                                                              |
  |          (x1, y1)                                           |
  |             +---------------------+                         |
  |             |                     |                         |
  |             |      (cx, cy)  *    | h                       |
  |             |                     |                         |
  |             +---------------------+                         |
  |                  (x2, y2)                                   |
  |                  <----- w ------->                          |
(0, frame_h) ----------------------------------------- (frame_w, frame_h)
```

All coordinates output from postprocessing are in **original frame pixel space** (not 640-px normalised). This is important because the webcam frame is 640x480, not 640x640 — the scale factors `sx` and `sy` differ.

---

## 9. State Machine

The system has two independent state dimensions that interact:

### Dimension 1 — Detection state (`state['mode']`)

```
                    +----------------------------------------------+
                    |                   PATROL                     |
                    |  YOLOv8 runs on every frame at 15 FPS       |
                    |  robot executes time-based zigzag            |
                    |  confidence bars update live                  |
                    |  dashboard shows "PATROLLING"                 |
                    +--------------------+-------------------------+
                                         |
                              detections present
                              AND drive_mode == 'auto'
                              AND conf > CONF_THRESH
                                         |
                                         v
                    +----------------------------------------------+
                    |                   ALERT                      |
                    |  robot.stop()                                |
                    |  turn to face fire (bbox-guided, see S11)    |
                    |  GPIO: buzzer + LED pulse x5                 |
                    |  dashboard flashes red                       |
                    |  log entry written                           |
                    |  robot stays stopped until reset             |
                    +--------------------+-------------------------+
                                         |
                              user clicks "Reset Patrol"
                                         |
                                         v
                                   (back to PATROL)
```

> The ALERT state is **sticky** by design. Fire events must be acknowledged by a human before the robot resumes patrol. This prevents the robot from driving away from an active fire while an operator is looking at the alert.

### Dimension 2 — Drive mode (`state['drive_mode']`)

```
              +-------------------------------+
              |            AUTO               |
              |  State machine commands       |
              |  patrol_drive() per frame     |
              |  auto-alert on detection      |
              +---------------+---------------+
                              |  click AUTO/MANUAL toggle button
                              v
              +-------------------------------+
              |           MANUAL              |
              |  YOLOv8 still runs            |
              |  Bounding boxes still drawn   |
              |  Confidence bars update       |
              |  State machine PAUSED         |
              |  Motors controlled by user:   |
              |    D-pad buttons OR keyboard  |
              +---------------+---------------+
                              |  toggle again
                              |  OR click Reset Patrol
                              v
                         (back to AUTO)
```

### Full state transition table

| `mode` | `drive_mode` | Frame result | Motor command | `mode` after |
|---|---|---|---|---|
| patrol | auto | no detection | `patrol_drive(speed)` | patrol |
| patrol | auto | detection >= conf | `stop()`, turn, alert | alert |
| alert | auto | any | (hold stopped) | alert |
| patrol | manual | any | user D-pad / keyboard | patrol |
| alert | manual | any | user D-pad / keyboard | alert |
| any | any | Reset Patrol clicked | `stop()`, switch to auto | patrol |

---

## 10. Patrol Strategy

### Why time-based and not frame-count-based

An earlier implementation used a step counter (`step % 60`) to control patrol phases. This failed because inference time is not constant:

- At 20 FPS: one forward phase = 35 steps = 1.75 seconds of movement ✓
- At 2 FPS (GPU warming up): one forward phase = 35 steps = 17.5 seconds ✗

With a time-based approach, the robot always drives forward for exactly `PATROL_FORWARD_SEC` seconds regardless of inference throughput.

### Zigzag sweep pattern

```python
PATROL_FORWARD_SEC = 2.5   # straight ahead
PATROL_TURN_SEC    = 0.7   # each turn direction

Phase sequence:  forward -> left -> right -> forward -> left -> ...
```

```
Top-down room view:

  start
    |
    v
  -------->                 forward (2.5 s)
            |
  <----     |               left (0.7 s) — partial turn
       |    |
       v    |
  ------>   |               forward (2.5 s)
            |
       ----->               right (0.7 s) — partial turn
            |
            v
         (continues)
```

Turn speed is set to `0.6 x patrol_speed` to avoid wheel slip on smooth floors.

### Zone labelling

```python
def get_zone(cx_norm):
    side = 'Left' | 'Center' | 'Right'    # from bbox horizontal centre
    area = 'A' | 'B' | 'C'               # from current patrol phase
    return 'Zone {}-{}'.format(area, side)
    # e.g. 'Zone A-Center', 'Zone B-Left'
```

Zone gives operators a rough spatial reference in the detection log even without a floor map.

---

## 11. Fire Localisation & Turn-to-Face Logic

When fire is first detected, the robot turns its camera to point directly at the fire source. This serves two purposes:

1. The live dashboard feed shows the fire centred in frame — useful for the operator assessing severity
2. The robot's physical heading points toward the hazard — a human approaching the scene can follow the robot's direction to locate the fire

### Horizontal centre extraction

```python
# After postprocessing, det['box'] = [x1, y1, x2, y2] in frame pixels
cx_norm = (x1 + x2) / 2.0 / frame_width    # normalised horizontal centre [0.0, 1.0]
offset  = cx_norm - 0.5                     # negative=fire is left, positive=fire is right
```

```
Camera field of view (horizontal):

  0.0       0.33      0.50      0.67      1.0     (cx_norm)
   |---------|---------|---------|---------|
              Left    Centre    Right

  offset = cx_norm - 0.5

  <---- negative ----> 0 <---- positive ---->
     robot turns LEFT       robot turns RIGHT
```

### Turn duration formula

```python
DEAD_ZONE  = 0.12    # fire within 12% of centre = no correction needed
TURN_SPEED = 0.3     # fixed slow turn for accuracy

if abs(offset) > DEAD_ZONE:
    turn_time = min(abs(offset) * 0.6, 0.5)   # linear, capped at 0.5 s
    robot.left(TURN_SPEED)  if offset < 0
    robot.right(TURN_SPEED) if offset > 0
    time.sleep(turn_time)
    robot.stop()
```

| abs(offset) | Turn time | Physical meaning |
|---|---|---|
| < 0.12 | 0 s (skip) | Fire is already roughly centred |
| 0.15 | 0.09 s | Small 3% off-centre correction |
| 0.30 | 0.18 s | Fire at 30% off-centre |
| 0.50 | 0.30 s | Fire near edge of frame |
| >= 0.83 | 0.50 s (max) | Fire at extreme edge |

### Safe distance — design rationale

The JetBot has no depth sensor (no LiDAR, ultrasonic, or ToF). The robot therefore does **not** attempt to drive toward fire. The safety model is:

> **Detect → Stop → Face → Alert → Wait for human reset.**

Bounding box area (width × height in pixels) could serve as a rough distance proxy — a larger box means the fire is closer. However, using this to autonomously drive toward fire creates unacceptable risk. Approaching a fire without knowing the temperature, fuel type, or structural conditions could destroy the robot or injure first responders following its path.

The robot's role is **early warning and localisation**, not fire suppression or autonomous hazard approach. Depth-guided approach is marked as future work, contingent on adding a range sensor and a thermal camera for safe-distance verification.

---

## 12. Dashboard Architecture

Two simultaneous dashboard views are maintained with near-zero performance impact.

### View 1 — Jupyter widget panel (in-notebook)

```
+--------------------------------------------------------------+
|  Live frame (640x480 JPEG)  |  PATROLLING (green)           |
|  Bounding boxes overlaid    |  14 FPS  [Ten]                |
|  'MANUAL G2' overlay        |  Fire    [########--]  82%    |
|  in yellow when manual      |  Smoke   [###-------]  28%    |
|                             |  Zone: Zone A-Center          |
+-----------------------------+-------------------------------+
|  Speed: [=========-]  Threshold: [====------]  [AUTO] btn  |
|  +-- manual panel (hidden by default) -------------------+  |
|  |  Gear:  [G1] [G2*] [G3] [G4] [G5]   Speed: 0.25     |  |
|  |         [  up  ]                                       |  |
|  |  [left] [ stop ] [right]                              |  |
|  |         [ down ]                                       |  |
|  +--------------------------------------------------------+  |
|  [Reset Patrol]                                              |
|  Detection log:                                              |
|    [14:23:01] FIRE | Zone A-Center | conf=0.87              |
+--------------------------------------------------------------+
```

Widget updates happen inside `execute()` which runs in the camera thread. ipywidgets widget writes are thread-safe through the GIL and the traitlets observer mechanism.

### View 2 — Flask web dashboard (any browser on same Wi-Fi)

```
Browser                             Flask server (daemon thread)
  |                                           |
  |-- GET /  -------------------------------->|  return embedded HTML (one-time)
  |                                           |
  |-- GET /video_feed (img src) ------------>|  multipart/x-mixed-replace MJPEG
  |   browser re-requests each frame         |  generator yields every 40 ms (~25 FPS)
  |   auto-refresh built into <img>          |  push_frame() writes latest JPEG to _state
  |                                           |
  |-- GET /events (EventSource JS) -------->|  text/event-stream SSE
  |   JS updates DOM on each message         |  generator yields JSON every 200 ms:
  |                                           |  { mode, label, zone,
  |                                           |    fire_conf, smoke_conf, log[] }
```

### Thread-safe shared state

```python
_lock  = threading.Lock()
_state = {
    'frame_jpg' : b'',       # latest annotated JPEG — updated every frame
    'mode'      : 'patrol',  # 'patrol' | 'alert'
    'label'     : '',        # e.g. 'FIRE'
    'zone'      : '',        # e.g. 'Zone A-Center'
    'fire_conf' : 0.0,       # 0.0 to 1.0
    'smoke_conf': 0.0,
    'log'       : [],        # newest-first list, capped at 30 entries
}
```

`push_frame()` and `push_alert()` each acquire `_lock` for the duration of a dict write — microseconds. Flask generators acquire it for a dict copy. Contention is negligible at these time scales.

### Why MJPEG not WebSockets for video?

MJPEG (`multipart/x-mixed-replace`) is natively supported by every browser's `<img>` tag — no JavaScript decoder needed. It degrades gracefully under packet loss (last good frame stays visible). WebSockets would add a JS video decoder and buffering complexity with no benefit on a local Wi-Fi network where latency is under 5 ms.

### Why SSE not polling for state?

Server-Sent Events push state to the browser at 5 Hz. The alternative, browser-side polling at the same 200 ms interval, doubles the request/response overhead and creates a thundering-herd problem when multiple browsers connect. SSE also has lower latency than polling since the server pushes immediately.

---

## 13. Manual Drive Mode

### Toggle behaviour

| Button state | Colour | `drive_mode` | D-pad panel | Robot behaviour |
|---|---|---|---|---|
| AUTO (default) | Green | `'auto'` | Hidden | Patrol / alert state machine |
| MANUAL | Blue | `'manual'` | Visible | User input only; detection still runs |

Clicking **Reset Patrol** always returns to AUTO mode.

### D-pad controls

The direction buttons are **toggle buttons** (not momentary press). Toggle ON = start driving that direction. Toggle OFF = stop. Only one direction can be active at a time — activating a new direction auto-deactivates the previous one.

```
          [ up (fwd) ]
[ left ]  [  stop    ]  [ right ]
          [ dn (bwd) ]
```

The stop button (■) deactivates all direction toggles and calls `robot.stop()`.

### Gear system

| Gear | Motor speed value | Physical speed | Typical use |
|---|---|---|---|
| G1 | 0.15 | Creep | Precise positioning near obstacle |
| G2 | 0.25 | Slow | Default patrol speed |
| G3 | 0.35 | Normal | General indoor navigation |
| G4 | 0.45 | Fast | Large open spaces |
| G5 | 0.55 | Maximum | Caution — may slip on smooth floors |

Changing gear mid-drive takes effect immediately on the next motor command sent by the active direction button.

### Keyboard shortcuts (classic Jupyter Notebook)

| Key | Action |
|---|---|
| `W` / Arrow Up | Forward (hold = continuous) |
| `S` / Arrow Down | Backward |
| `A` / Arrow Left | Turn left |
| `D` / Arrow Right | Turn right |
| `Space` | Stop |
| `1` – `5` | Set gear G1–G5 |

The keyboard listener uses `IPython.notebook.kernel.execute()`. This works in **classic Jupyter Notebook**. In JupyterLab the global `IPython.notebook` object is not exposed — use the D-pad buttons instead.

### Detection in manual mode

YOLOv8 inference continues in manual mode. Bounding boxes and confidence bars update normally. However, the fire state machine is **paused** — no auto-stop, no alert transition, no patrol drive commands. The frame overlay shows `MANUAL G<n>` in yellow so the operator can confirm which mode is active at a glance on the dashboard.

---

## 14. Alert System

### GPIO hardware connections

```
Jetson Nano 40-pin header:

  Pin 18 (GPIO BCM mode) --- [buzzer +] --- [buzzer -] --- GND
  Pin 16 (GPIO BCM mode) --- [LED +] --- [220 ohm] --- GND
```

### Alert pulse pattern

```
Trigger: 5 pulses, non-blocking (daemon thread)

  ON  150ms | OFF 100ms | ON 150ms | OFF 100ms | ... (x5 total)

Total duration: ~1.25 seconds
```

The pulse runs in a daemon thread so the camera loop and inference are not blocked during the alert.

### Graceful degradation

```python
try:
    import Jetson.GPIO as GPIO
    # ... setup ...
    gpio_available = True
except Exception:
    gpio_available = False   # continues in dashboard-only mode
```

If GPIO is unavailable (running without hardware, or Docker device not passed through), the system prints a warning and operates with dashboard alerts only. No code changes required.

### Detection log format

```
[HH:MM:SS] FIRE  | Zone A-Center | conf=0.87
[HH:MM:SS] SMOKE | Zone B-Left   | conf=0.63
```

Entries are prepended (newest first), capped at 30. They appear in both the Jupyter textarea widget and the Flask SSE stream.

---

## 15. Key Parameters Reference

### Inference parameters

| Parameter | Default | File | Effect |
|---|---|---|---|
| `CONF_THRESH` | `0.45` | `code-00` config | Minimum detection confidence. Lower = more sensitive, more false positives. Reduce to 0.35 in dim lighting. |
| `IOU_THRESH` | `0.45` | `code-00` config | NMS overlap threshold. Higher = fewer merged boxes for clustered flames. |
| `IMGSZ` | `640` | Training + TRT | Must match ONNX export and TRT engine. Do not change without full retrain + recompile. |
| `TARGET_FPS` | `15` | `code-00` config | Loop cap. 15 FPS gives smooth detection. Raise to 20 on a cooled Jetson; lower to 10 if widget updates lag. |
| `WEBCAM_INDEX` | `0` | `code-00` config | OpenCV VideoCapture device index. Run `v4l2-ctl --list-devices` to find the USB webcam index. |

### Patrol parameters

| Parameter | Default | Effect |
|---|---|---|
| `PATROL_FORWARD_SEC` | `2.5 s` | Time robot drives straight. Increase for larger rooms. |
| `PATROL_TURN_SEC` | `0.7 s` | Duration of each turn. Increase if sweep is too shallow. |
| Turn speed multiplier | `0.6x` | Turns at 60% of patrol speed to avoid wheel slip. |

### Fire turn-to-face parameters

| Parameter | Default | Effect |
|---|---|---|
| Dead zone | `0.12` | Fire within ±12% of frame centre triggers no turn. Prevents oscillation on centred detections. |
| Turn speed | `0.3` | Fixed slow turn for accuracy. |
| Max turn time | `0.5 s` | Caps rotation. Prevents over-rotating past the fire on extreme-edge detections. |
| Duration formula | `min(offset * 0.6, 0.5)` | Linear map from normalised offset to seconds. |

### Model and engine parameters

| Parameter | Value | Notes |
|---|---|---|
| Input tensor shape | `(1, 3, 640, 640)` | Batch=1, RGB channels, 640x640 |
| Output tensor shape | `(1, 6, 8400)` | 4 box coords + 2 class confs x 8400 anchors |
| Precision (runtime) | FP16 | TRT engine; host buffers remain FP32 |
| ONNX opset | 12 | Max supported by TRT 8.2.1 / JetPack 4.6.4 |
| TRT workspace | 4096 MB | Build-time only — not resident at inference |
| Classes (`nc`) | 2 | `fire` (index 0), `smoke` (index 1) |

### Gear speeds

| Gear | `speed` value | Approx. ground speed |
|---|---|---|
| G1 | 0.15 | Creep |
| G2 | 0.25 | Slow patrol (default) |
| G3 | 0.35 | Normal |
| G4 | 0.45 | Fast |
| G5 | 0.55 | Maximum |

---

## 16. File Structure

```
fire_detection_patrol/
|
|-- laptop_train.ipynb          [LAPTOP]  Train YOLOv8n, export ONNX
|-- 1_build_engine.ipynb        [JETBOT]  ONNX -> TRT FP16 engine
|-- 2_live_demo.ipynb           [JETBOT]  Original live demo (CSI camera)
|-- 3_live_demo.ipynb           [JETBOT]  Improved: USB webcam + manual mode
|-- laptop_demo.py              [LAPTOP]  Standalone webcam test (no JetBot hardware)
|
|-- dashboard.py                          Flask web server (imported by demo notebooks)
|-- README.md                             This file
|
|-- fire_yolov8n.onnx           [generated - not in git]  FP32 ONNX from laptop
|-- fire_yolov8n.trt            [generated - not in git]  FP16 TRT engine (JetBot-specific)
|
|-- fire-and-smoke-detection-2/ [generated - not in git]  Roboflow dataset
|   |-- data.yaml
|   |-- train/images/           13,423 images
|   |-- valid/images/            1,277 images
|   `-- test/images/               637 images
|
`-- runs/detect/fire_patrol/    [generated - not in git]  Training outputs
    `-- weights/
        |-- best.pt                                        Best mAP checkpoint
        `-- last.pt                                        Final epoch checkpoint
```

---

## 17. Setup & Run Order

### Step 1 — Laptop: set up environment and train

```bash
conda create -n fire-detection python=3.10 -y
conda activate fire-detection
pip install ultralytics roboflow onnx onnxsim jupyter

jupyter notebook laptop_train.ipynb
# Run all cells top-to-bottom
# Output: fire_yolov8n.onnx  (~12 MB)
```

### Step 2 — Copy ONNX to JetBot

```bash
# Option A: scp (replace IP with your JetBot's address)
scp fire_yolov8n.onnx jetbot@<JETBOT_IP>:~/jetbot-master/notebooks/fire_detection_patrol/

# Option B: Jupyter file browser
# Open http://<JETBOT_IP>:8888 -> fire_detection_patrol/ -> drag-drop file
```

### Step 3 — JetBot: verify Docker webcam passthrough

```bash
# On JetBot terminal — plug in USB webcam FIRST, then run:
ls /dev/video*
# Expected: /dev/video0  /dev/video1

# Restart the Jupyter container so Docker re-evaluates --device /dev/video*
sudo docker restart jetbot_jupyter

# Confirm devices are visible inside the container
sudo docker exec jetbot_jupyter ls /dev/video*
sudo docker exec jetbot_jupyter v4l2-ctl --list-devices
# Note which /dev/videoN is your USB webcam -> set WEBCAM_INDEX in config cell
```

The JetBot Docker `enable.sh` scripts already include `--device /dev/video*` and `--privileged`, so no manual Docker reconfiguration is needed. The container just needs to restart with the webcam already connected.

### Step 4 — JetBot: build TRT engine

```
Open http://<JETBOT_IP>:8888
Navigate to fire_detection_patrol/
Open 1_build_engine.ipynb
Run all cells — takes 3-8 minutes
Expected output: "Engine built in Xs  ->  fire_yolov8n.trt  (~6 MB)"
```

### Step 5 — JetBot: run patrol demo

```
Open 3_live_demo.ipynb
Set WEBCAM_INDEX in config cell (from Step 3)
Run cells in order:
  1. Config cell
  2. TRT class definition
  3. ONNX fallback class definition
  4. Load model + warm-up
  5. Camera check  <-- VERIFY FRAME BEFORE STARTING MOTORS
  6. Robot init
  7. GPIO setup
  8. Dashboard start
  9. Jupyter widgets display
  10. Patrol helpers
  11. Start patrol (camera loop begins)
```

### Step 6 — Monitor

```
Web dashboard:   http://<JETBOT_IP>:5000   (any browser, same Wi-Fi)
Jupyter panel:   visible in notebook output cell
```

To stop: run the **last cell** (`code-11`) which sets `_running = False`, joins the thread, releases the camera, stops motors, and cleans up GPIO.

---

## 18. Design Decisions & Trade-offs

### YOLOv8n over a classifier

Earlier versions used a ResNet18 image classifier. A classifier answers "is there fire somewhere in this frame?" — it gives no spatial information about *where*. YOLOv8n provides bounding boxes, which enables the turn-to-face steering, zone labelling, and confidence bars per class. The trade-off is higher model complexity, but YOLOv8n is small enough to run in real-time on the Jetson Nano.

### Train on laptop, compile TRT on JetBot

Training on a laptop GPU (e.g. RTX 5070 Ti) takes 15–30 minutes. Training on a Jetson Nano would take many hours and risks thermal throttling. ONNX is the standard intermediate format: portable across hardware, supported by all major inference runtimes.

TRT compilation must happen on the JetBot because TRT engines are architecture-specific. The Maxwell GPU in Jetson Nano has different SM count, memory bandwidth, and supported CUDA kernels compared to any desktop GPU. A TRT engine compiled on a desktop will not load on Jetson.

### trtexec over torch2trt

`torch2trt` requires the original PyTorch model object at conversion time. Since training produces a `.pt` file and we export to ONNX (losing the live Python model object), `trtexec` is the correct tool — it compiles directly from ONNX and is the official NVIDIA-recommended path.

### FP16 over INT8

INT8 quantisation requires a calibration dataset (hundreds of representative images run through the model to determine per-tensor scale factors). FP16 requires no calibration, is always safe for detection models, and typically loses less than 1% mAP compared to FP32. On the Jetson Nano's Maxwell GPU, FP16 roughly doubles throughput vs FP32.

### Raw pycuda over ultralytics TRT loading

Ultralytics' TRT loader (`YOLO('model.engine')`) only works with engines generated by `ultralytics.export(format='engine')` — those engines contain proprietary metadata that ultralytics reads at load time. Engines from `trtexec` do not contain this metadata and will fail to load through ultralytics. Raw pycuda inference works with any valid TRT engine, has zero framework overhead, and exposes the full async DMA pipeline.

### USB webcam over CSI camera

The JetBot's stock CSI camera (Sony IMX219) has a 3280x2464 native sensor but the JetBot library captures it at 300x300 using a GStreamer pipeline that is slow to initialise and often hangs if the camera is already open. A standard 1080p USB webcam captured at 640x480 via OpenCV `VideoCapture` provides more detail, better colour fidelity, and is far simpler to debug. The trade-off is slightly higher USB bus overhead, offset by the `TARGET_FPS` cap.

### Time-based patrol over frame-count-based

Frame-count patrol assumes constant FPS. In practice, TRT inference time varies (cold GPU, Python GC pauses, widget updates), and any variance makes the robot's physical movement unpredictable. Time-based patrol (`time.time()` comparisons) produces consistent physical behaviour regardless of throughput.

### Sticky ALERT state

The robot does not resume patrol automatically after clearing a detection. It holds stopped until a human clicks Reset Patrol. This is a deliberate safety design: a false negative (fire still burning but no longer detected due to camera angle or confidence variation) after the initial alert could lead the robot to resume patrol and drive away from an active fire while an operator is responding. Human acknowledgement is mandatory.

---

## 19. Known Limitations & Future Work

| Limitation | Current impact | Potential solution |
|---|---|---|
| No depth / range sensing | Robot cannot estimate distance to fire; will not approach | Add ultrasonic or ToF sensor; use bbox area as soft proxy for relative distance |
| No floor map / localisation | Zone labels are relative, not absolute coordinates | Add SLAM (cartographer or RTAB-Map with a small LiDAR) |
| Single-camera FOV | Fire behind or beside the robot is invisible during patrol | Wide-angle or 360deg camera; multiple cameras |
| Keyboard in JupyterLab | `IPython.notebook.kernel` not exposed in JupyterLab | Use ipywidgets comm API for kernel-JS bridge |
| No smoke-obscured detection | Dense smoke blocks the visible-light camera | Add FLIR Lepton thermal module (detects heat through smoke) |
| Static patrol route | Does not adapt to room shape or obstacles | Waypoint planner; learned patrol from SLAM map |
| Single JetBot | One robot covers one zone | ROS2 multi-agent with shared fire location broadcast |
| No approach to safe monitoring distance | Robot stops wherever it detects fire | Combine range sensor + thermal camera to autonomously approach to a calibrated safe distance |
| GPIO Docker passthrough | Buzzer/LED may not work if Docker lacks device access | Add `--device /dev/gpiochip0` to Docker run command |

---

*Report and README for the JetBot Fire Detection Patrol project.*
*Model: YOLOv8n (ultralytics). Dataset: Fire and Smoke Detection (Roboflow / METU, 15,337 images, 2 classes).*
*Platform: NVIDIA Jetson Nano, JetPack 4.6.4, TensorRT 8.2.1, CUDA 10.2, Python 3.6.9.*
