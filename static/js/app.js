const form = document.querySelector("#analysisForm");
const submitButton = document.querySelector("#submitButton");
const statusPill = document.querySelector("#statusPill");
const progressLabel = document.querySelector("#progressLabel");
const progressValue = document.querySelector("#progressValue");
const progressFill = document.querySelector("#progressFill");
const messageText = document.querySelector("#messageText");
const resultLayout = document.querySelector("#resultLayout");
const resultVideo = document.querySelector("#resultVideo");
const metricList = document.querySelector("#metricList");
const notes = document.querySelector("#notes");

let pollTimer = null;

const metricLabels = {
  sampled_frames: "Sampled frames",
  analyzed_seconds: "Analyzed seconds",
  avg_players_detected: "Avg players",
  table_detection_frames: "Table frames",
  ball_visibility_pct: "Ball visibility %",
  estimated_ball_speed_px_s: "Ball speed px/s",
  rally_direction_changes: "Direction changes",
  ball_tracking_gaps: "Tracking gaps",
};

function setProgress(job) {
  const progress = Math.max(0, Math.min(100, job.progress || 0));
  progressFill.style.width = `${progress}%`;
  progressValue.textContent = `${progress}%`;
  progressLabel.textContent = job.status || "Working";
  statusPill.textContent = job.status || "Working";
  messageText.textContent = job.error || job.message || "";
  messageText.classList.toggle("is-error", job.status === "failed");
}

function renderResult(result) {
  resultLayout.hidden = false;
  resultVideo.src = result.video_url;
  resultVideo.load();
  resultLayout.scrollIntoView({ behavior: "smooth", block: "start" });
  metricList.innerHTML = "";
  notes.innerHTML = "";

  Object.entries(result.metrics || {}).forEach(([key, value]) => {
    const item = document.createElement("div");
    item.className = "metric";
    item.innerHTML = `<span>${metricLabels[key] || key}</span><strong>${value}</strong>`;
    metricList.appendChild(item);
  });

  (result.notes || []).forEach((note) => {
    const p = document.createElement("p");
    p.textContent = note;
    notes.appendChild(p);
  });
}

async function pollJob(jobId) {
  const response = await fetch(`/api/jobs/${jobId}`);
  const job = await response.json();
  setProgress(job);

  if (job.status === "complete") {
    clearInterval(pollTimer);
    pollTimer = null;
    submitButton.disabled = false;
    renderResult(job.result);
  }

  if (job.status === "failed") {
    clearInterval(pollTimer);
    pollTimer = null;
    submitButton.disabled = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  clearInterval(pollTimer);
  resultLayout.hidden = true;
  submitButton.disabled = true;
  submitButton.querySelector("span").textContent = "Analyzing...";

  const payload = Object.fromEntries(new FormData(form).entries());
  setProgress({ status: "queued", progress: 1, message: "Creating analysis job" });

  try {
    const response = await fetch("/api/analyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();
    if (!response.ok) {
      throw new Error(data.error || "Could not start analysis.");
    }

    await pollJob(data.job_id);
    pollTimer = setInterval(() => pollJob(data.job_id), 1500);
  } catch (error) {
    setProgress({ status: "failed", progress: 0, error: error.message });
    submitButton.disabled = false;
  } finally {
    submitButton.querySelector("span").textContent = "Start analysis";
  }
});
