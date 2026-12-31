const state = {
  lastJson: null,
  camStream: null,
  camTimer: null,
  camBusy: false,
  camSeen: new Map(),
};

const $ = (id) => document.getElementById(id);

function getConf() { return parseFloat($("confSlider").value); }
function getOcr() { return $("ocrToggle").checked; }

$("confSlider").addEventListener("input", () => {
  $("confValue").textContent = parseFloat($("confSlider").value).toFixed(2);
});

// Tabs
document.querySelectorAll(".tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`panel-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "model") loadModelInfo();
  });
});

// Load health / model info / sample images
async function loadModelInfo() {
  const pill = $("modelStatusPill");
  const statusText = $("modelStatusText");
  try {
    const res = await fetch("/api/info");
    const data = await res.json();

    pill.classList.remove("ready", "error");
    if (data.model_ready) {
      pill.classList.add("ready");
      const map50 = data.metrics?.test_mAP50 ?? data.metrics?.val_mAP50;
      statusText.textContent = map50 != null
        ? `Model Ready · mAP50 ${(map50 * 100).toFixed(1)}%`
        : "Model Ready (best.pt)";
    } else {
      pill.classList.add("error");
      statusText.textContent = "Model Not Trained Yet";
    }

    // Populate samples on image tab
    if (data.sample_images?.length) {
      $("samplesRow").hidden = false;
      const list = $("samplesList");
      list.innerHTML = "";
      data.sample_images.forEach((name) => {
        const b = document.createElement("button");
        b.className = "sample-btn";
        b.type = "button";
        b.title = `Test ${name}`;
        b.innerHTML = `<img src="/api/sample/${encodeURIComponent(name)}" alt="${name}" />`;
        b.addEventListener("click", () => runSampleDetection(name));
        list.appendChild(b);
      });
    }

    // Populate Model & Dataset tab
    const m = data.metrics || {};
    const d = data.dataset || {};
    const metricBoxes = [
      ["Test mAP@50", m.test_mAP50 != null ? `${(m.test_mAP50 * 100).toFixed(1)}%` : "—"],
      ["Test mAP@50-95", m.test_mAP50_95 != null ? `${(m.test_mAP50_95 * 100).toFixed(1)}%` : "—"],
      ["Test Precision", m.test_precision != null ? `${(m.test_precision * 100).toFixed(1)}%` : "—"],
      ["Test Recall", m.test_recall != null ? `${(m.test_recall * 100).toFixed(1)}%` : "—"],
      ["Unique Images", d.unique_images ?? "—"],
      ["Dups Removed", d.exact_duplicates_removed != null ? (d.exact_duplicates_removed + (d.near_duplicates_removed || 0)) : "—"],
    ];
    $("metricsRow").innerHTML = metricBoxes
      .map(([lbl, val]) => `<div class="stat-box"><div class="label">${lbl}</div><div class="val">${val}</div></div>`)
      .join("");

    const modelRows = [
      ["Base Model", m.base_model || "yolov8n.pt"],
      ["Image Size", m.imgsz ? `${m.imgsz}×${m.imgsz}` : "—"],
      ["Epochs Completed", m.epochs_completed ?? "—"],
      ["Best Epoch", m.best_epoch ?? "—"],
      ["Model Size", m.model_size_mb ? `${m.model_size_mb} MB` : "—"],
      ["ONNX Export", data.onnx_ready ? "Available (best.onnx)" : "Not exported"],
      ["Device", m.device || "—"],
    ];
    $("modelDetails").innerHTML = modelRows
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    const sp = d.splits || {};
    const dsRows = [
      ["Raw Total Images", d.raw_total ?? "—"],
      ["Exact MD5 Dups Removed", d.exact_duplicates_removed ?? "—"],
      ["Near pHash Dups Removed", d.near_duplicates_removed ?? "—"],
      ["Train Split", sp.train ? `${sp.train.images} imgs` : "—"],
      ["Validation Split", sp.val ? `${sp.val.images} imgs` : "—"],
      ["Test Split (Held-Out)", sp.test ? `${sp.test.images} imgs` : "—"],
      ["Avg Resolution", d.avg_width ? `${d.avg_width}×${d.avg_height} px` : "—"],
    ];
    $("datasetDetails").innerHTML = dsRows
      .map(([k, v]) => `<div class="kv-row"><span>${k}</span><strong>${v}</strong></div>`)
      .join("");

    const plotLabels = {
      "results.svg": "Training Loss & Validation Curves",
      "results.png": "Training Loss & Validation Curves",
      "confusion_matrix.svg": "Confusion Matrix",
      "confusion_matrix.png": "Confusion Matrix",
      "BoxPR_curve.svg": "Precision-Recall Curve",
      "BoxPR_curve.png": "Precision-Recall Curve",
      "BoxF1_curve.svg": "F1-Confidence Curve",
      "PR_curve.png": "Precision-Recall Curve",
    };
    $("plotsGrid").innerHTML = (data.plots || [])
      .map((name) => `<div class="card plot-card"><h4>${plotLabels[name] || name}</h4><img src="/api/plots/${name}?t=${Date.now()}" alt="${name}" /></div>`)
      .join("");
  } catch (err) {
    pill.classList.add("error");
    statusText.textContent = "Server unreachable";
  }
}

function renderPlateCards(container, detections) {
  if (!detections.length) {
    container.innerHTML = `<p class="muted tiny">No number plates detected at current confidence threshold (${getConf().toFixed(2)}). Try lowering Conf.</p>`;
    return;
  }
  container.innerHTML = detections.map((det) => {
    const detPct = Math.round((det.confidence || 0) * 100);
    const ocrPct = Math.round((det.ocr_confidence || 0) * 100);
    const badge = det.is_indian_format
      ? `<span class="badge valid">IND Format ✓</span>`
      : (det.text ? `<span class="badge raw">OCR Read</span>` : `<span class="badge raw">Box Only</span>`);
    const cropHtml = det.crop_b64 ? `<img class="plate-crop" src="${det.crop_b64}" alt="Cropped plate" />` : "";
    const textHtml = det.text ? `<div class="plate-number">${det.text}</div>` : `<div class="muted tiny">Text unreadable / OCR off</div>`;
    return `
      <div class="plate-card">
        <div class="plate-card-top">
          ${textHtml}
          ${badge}
        </div>
        ${cropHtml}
        <div class="bars">
          <div>
            <div class="bar-label"><span>Detection</span><span>${detPct}%</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${detPct}%"></div></div>
          </div>
          <div>
            <div class="bar-label"><span>OCR Conf</span><span>${ocrPct}%</span></div>
            <div class="bar-track"><div class="bar-fill ocr" style="width:${ocrPct}%"></div></div>
          </div>
        </div>
      </div>`;
  }).join("");
}

function showImageResult(payload) {
  state.lastJson = payload;
  $("imageResults").hidden = false;
  $("annotatedPreview").src = payload.annotated_b64;
  $("imgTimeChip").textContent = `${payload.inference_ms} ms`;
  $("imgCountChip").textContent = `${payload.count} plate${payload.count === 1 ? "" : "s"}`;
  renderPlateCards($("plateCardsList"), payload.detections || []);
}

async function runImageDetection(file) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("conf", String(getConf()));
  fd.append("run_ocr", String(getOcr()));
  $("imageLoading").hidden = false;
  try {
    const res = await fetch("/api/detect/image", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detection failed");
    showImageResult(data);
  } catch (err) {
    alert(err.message);
  } finally {
    $("imageLoading").hidden = true;
  }
}

async function runSampleDetection(filename) {
  const fd = new FormData();
  fd.append("conf", String(getConf()));
  fd.append("run_ocr", String(getOcr()));
  $("imageLoading").hidden = false;
  try {
    const res = await fetch(`/api/detect/sample/${encodeURIComponent(filename)}`, { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Detection failed");
    showImageResult(data);
  } catch (err) {
    alert(err.message);
  } finally {
    $("imageLoading").hidden = true;
  }
}

// Image dropzone
const dropzone = $("imageDropzone");
const imageInput = $("imageInput");
$("imageBrowseBtn").addEventListener("click", () => imageInput.click());
imageInput.addEventListener("change", () => {
  if (imageInput.files[0]) runImageDetection(imageInput.files[0]);
});
["dragenter", "dragover"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.add("dragover"); })
);
["dragleave", "drop"].forEach((ev) =>
  dropzone.addEventListener(ev, (e) => { e.preventDefault(); dropzone.classList.remove("dragover"); })
);
dropzone.addEventListener("drop", (e) => {
  const file = e.dataTransfer?.files?.[0];
  if (file) runImageDetection(file);
});

$("downloadJsonBtn").addEventListener("click", () => {
  if (!state.lastJson) return;
  const copy = { ...state.lastJson };
  delete copy.annotated_b64;
  if (copy.detections) copy.detections = copy.detections.map(({ crop_b64, ...rest }) => rest);
  const blob = new Blob([JSON.stringify(copy, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "anpr_result.json";
  a.click();
});

// Video upload
const videoInput = $("videoInput");
$("videoBrowseBtn").addEventListener("click", () => videoInput.click());
videoInput.addEventListener("change", async () => {
  const file = videoInput.files[0];
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("conf", String(getConf()));
  fd.append("frame_skip", $("frameSkipInput").value || "4");
  fd.append("max_frames", $("maxFramesInput").value || "300");
  fd.append("run_ocr", String(getOcr()));
  $("videoLoading").hidden = false;
  $("videoResults").hidden = true;
  try {
    const res = await fetch("/api/detect/video", { method: "POST", body: fd });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || "Video processing failed");

    $("videoResults").hidden = false;
    $("videoPreview").src = data.video_url;
    $("downloadVideoBtn").href = data.video_url;
    $("downloadCsvBtn").href = data.csv_url;
    $("videoCodecNote").textContent = `Codec: ${data.codec} · If preview doesn't play in browser, use Download MP4 (VLC).`;

    const stats = [
      ["Frames Written", data.frames_written],
      ["Frames Inferred", data.frames_inferred],
      ["Total Detections", data.total_detections],
      ["Unique Plates", data.unique_plate_count],
      ["Process Time", `${data.processing_seconds} s`],
    ];
    $("videoStatsRow").innerHTML = stats
      .map(([l, v]) => `<div class="stat-box"><div class="label">${l}</div><div class="val">${v}</div></div>`)
      .join("");

    const body = $("videoPlatesBody");
    if (!data.unique_plates?.length) {
      body.innerHTML = `<tr><td colspan="5" class="muted">No readable unique plates logged.</td></tr>`;
    } else {
      body.innerHTML = data.unique_plates
        .map((p) => `
          <tr>
            <td><img class="thumb" src="${p.crop_b64}" alt="${p.text}" /></td>
            <td><strong>${p.text}</strong> ${p.is_indian_format ? "✓" : ""}</td>
            <td>${p.first_seen_s}–${p.last_seen_s}</td>
            <td>${p.appearances}</td>
            <td>${Math.round(p.best_det_conf * 100)}% / ${Math.round(p.best_ocr_conf * 100)}%</td>
          </tr>`)
        .join("");
    }
  } catch (err) {
    alert(err.message);
  } finally {
    $("videoLoading").hidden = true;
    videoInput.value = "";
  }
});

// Live Webcam
const webcamVideo = $("webcamVideo");
const webcamOverlay = $("webcamOverlay");
const offscreen = document.createElement("canvas");

function stopWebcam() {
  if (state.camTimer) { clearInterval(state.camTimer); state.camTimer = null; }
  if (state.camStream) {
    state.camStream.getTracks().forEach((t) => t.stop());
    state.camStream = null;
  }
  webcamVideo.srcObject = null;
  const ctx = webcamOverlay.getContext("2d");
  ctx.clearRect(0, 0, webcamOverlay.width, webcamOverlay.height);
  $("webcamPlaceholder").hidden = false;
  $("startCamBtn").disabled = false;
  $("stopCamBtn").disabled = true;
  $("camStatus").textContent = "Stopped";
}

function drawOverlay(detections, srcW, srcH) {
  webcamOverlay.width = srcW;
  webcamOverlay.height = srcH;
  const ctx = webcamOverlay.getContext("2d");
  ctx.clearRect(0, 0, srcW, srcH);

  detections.forEach((det) => {
    const [x1, y1, x2, y2] = det.bbox;
    const color = det.is_indian_format ? "#22c55e" : "#38bdf8";
    ctx.strokeStyle = color;
    ctx.lineWidth = 3;
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);

    const label = det.text ? `${det.text} (${Math.round(det.confidence * 100)}%)` : `Plate (${Math.round(det.confidence * 100)}%)`;
    ctx.font = "bold 16px Segoe UI, sans-serif";
    const tw = ctx.measureText(label).width;
    const ly = Math.max(24, y1 - 6);
    ctx.fillStyle = color;
    ctx.fillRect(x1, ly - 22, tw + 14, 24);
    ctx.fillStyle = "#0f172a";
    ctx.fillText(label, x1 + 7, ly - 5);
  });
}

function updateCamLog(detections) {
  let changed = false;
  const now = new Date().toLocaleTimeString();
  detections.forEach((det) => {
    if (!det.text || det.text.length < 4) return;
    if (!state.camSeen.has(det.text)) {
      state.camSeen.set(det.text, { ...det, time: now, count: 1 });
      changed = true;
    } else {
      const rec = state.camSeen.get(det.text);
      rec.count += 1;
      rec.time = now;
      if (det.ocr_confidence > rec.ocr_confidence) rec.ocr_confidence = det.ocr_confidence;
      changed = true;
    }
  });
  if (!changed) return;
  const list = $("webcamLogList");
  const items = Array.from(state.camSeen.values()).reverse();
  list.innerHTML = items.map((r) => `
    <div class="plate-card">
      <div class="plate-card-top">
        <div class="plate-number">${r.text}</div>
        <span class="badge ${r.is_indian_format ? "valid" : "raw"}">${r.count}× · ${r.time}</span>
      </div>
    </div>`).join("");
}

$("startCamBtn").addEventListener("click", async () => {
  try {
    state.camStream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 } });
    webcamVideo.srcObject = state.camStream;
    $("webcamPlaceholder").hidden = true;
    $("startCamBtn").disabled = true;
    $("stopCamBtn").disabled = false;
    $("camStatus").textContent = "Streaming…";

    state.camTimer = setInterval(async () => {
      if (state.camBusy || !webcamVideo.videoWidth) return;
      state.camBusy = true;
      try {
        offscreen.width = webcamVideo.videoWidth;
        offscreen.height = webcamVideo.videoHeight;
        offscreen.getContext("2d").drawImage(webcamVideo, 0, 0);
        const blob = await new Promise((res) => offscreen.toBlob(res, "image/jpeg", 0.78));
        if (!blob) return;
        const fd = new FormData();
        fd.append("file", blob, "frame.jpg");
        fd.append("conf", String(getConf()));
        fd.append("run_ocr", String(getOcr()));
        const resp = await fetch("/api/detect/frame", { method: "POST", body: fd });
        if (!resp.ok) return;
        const data = await resp.json();
        drawOverlay(data.detections || [], data.image_width, data.image_height);
        updateCamLog(data.detections || []);
        $("camStatus").textContent = `Live · ${data.inference_ms} ms/frame · ${data.count} plate(s)`;
      } finally {
        state.camBusy = false;
      }
    }, 450);
  } catch (err) {
    alert("Could not access webcam: " + err.message);
  }
});

$("stopCamBtn").addEventListener("click", stopWebcam);
$("clearLogBtn").addEventListener("click", () => {
  state.camSeen.clear();
  $("webcamLogList").innerHTML = `<p class="muted tiny">Recognized plates will appear here in real time.</p>`;
});

// Init
loadModelInfo();
