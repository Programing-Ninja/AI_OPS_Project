# ConeOps — User Manual

ConeOps finds traffic cones in camera images from a driverless race car. It tells you where each cone is and what colour it is, so the car knows where the track edges are:

| Colour | Meaning on track |
|---|---|
| **Blue** | left edge |
| **Yellow** | right edge |
| **Orange** (small) | entry/exit lanes |
| **Large orange** | start / finish line |

You do not need to know anything about machine learning to use it.

## 1. Opening the app

Ask the operator to start ConeOps (they run one command, see the README), then open a web browser at:

**http://localhost:3000**

At the top right there is a status pill:
- green **ok · model v2** means everything works, and shows which model version is answering;
- red **degraded** or **gateway unreachable** means part of the system is down. Detection may still work; tell the operator.

## 2. Detecting cones (Detect tab)

1. Drag a camera image onto the dashed box, or click **browse** and pick a file. JPEG, PNG and WebP images up to 10 MB are accepted.
2. After a moment the image appears with a coloured box around every cone found, with its colour name and a confidence score (0–1, higher is surer).
3. The panel on the right shows:
   - how many cones of each colour were found;
   - how long it took (in milliseconds);
   - which model version answered;
   - the drift status (see section 5).
4. **Confidence slider**: move it left to also show cones the model is less sure about (more boxes, more mistakes), or right to show only the surest ones. The image updates automatically.
5. **Backend**: *Laptop GPU* uses the model on this computer. *Jetson Orin Nano* uses the car's own computer. It only works when the car is connected; otherwise you get a clear error.

**Tips for good results:** use images from a forward-facing camera at roughly driver height; cones further than ~30 m or smaller than ~10 pixels are often missed.

## 3. Pipeline tab

This shows each step the system goes through to turn raw camera images into a trained model: collecting, cleaning, splitting, training, testing, packaging and approving. Each box shows:
- **ok** (green edge) if the last run succeeded, **failed** (red edge) if it did not;
- how long it took and how fast it processed data.

Below it is a list of recent runs with their scores. You only look here; nothing can be changed from this page.

## 4. Models tab

Every model version that has been trained and approved, with its test scores. The higher the **mAP** numbers, the better. The version tagged **production** is the one answering your requests, and **previous** is the one before it, kept so the operator can switch back in seconds.

A new model only becomes **production** if it beats the current one on real-world test images by a clear margin and is fast enough.

## 5. Monitoring tab

The model was trained on certain kinds of images. If the images you send start to look different (much darker, foggier, blurrier, or from a simulator instead of a real camera), its answers become less reliable. ConeOps measures this as **drift**:

- each bar compares one property of recent images (brightness, colour, sharpness, model confidence, cone size) against the training images;
- a bar turning **red** (score above 0.2) means the recent images differ noticeably;
- when this lasts over a minute, an alert is raised automatically and the model is put on the retraining list.

The live charts below (Grafana) show request rates, speed, errors, detections per colour, drift over time and the pipeline's last runs.

## 6. When something goes wrong

Every error shows a short message and a **request id**, for example:

> INVALID_IMAGE: could not decode image (request 3f9c1a2b7d4e)

| Message starts with | What it means | What to do |
|---|---|---|
| `INVALID_IMAGE` | the file is not a readable picture | try another file |
| `UNSUPPORTED_TYPE` | not a JPEG/PNG/WebP | convert the image |
| `FILE_TOO_LARGE` | over 10 MB | resize or compress it |
| `BACKEND_UNAVAILABLE` | the selected model computer is off | pick *Laptop GPU*, or tell the operator |
| `BACKEND_TIMEOUT` | the model took more than 5 s | try again; tell the operator if it repeats |
| `INTERNAL` | unexpected problem | send the request id to the operator |

The operator can find the exact log line using the request id.
