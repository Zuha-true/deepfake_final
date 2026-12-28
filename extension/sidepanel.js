const API = "http://127.0.0.1:5002";
const MAX = 20 * 1024 * 1024;
const $ = (id) => document.getElementById(id);
const AUDIO_EXT = {
  "audio/mpeg": "mp3", "audio/mp3": "mp3", "audio/wav": "wav", "audio/x-wav": "wav",
  "audio/wave": "wav", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/x-m4a": "m4a",
  "audio/aac": "aac", "audio/flac": "flac", "audio/webm": "webm", "audio/opus": "opus",
};
const IMAGE_EXT = { "image/jpeg": "jpg", "image/png": "png", "image/webp": "webp", "image/bmp": "bmp" };
let latest = 0;      // only the newest request may update the panel
let lastJob = null;

async function checkServer() {
  try {
    const h = await (await fetch(`${API}/api/health`)).json();
    const word = (ready) => (ready ? "ready" : "not loaded yet");
    $("status").textContent = `Server on. Image model ${word(h.image_ready)}, audio model ${word(h.audio_ready)}.`;
  } catch {
    $("status").textContent = "Server is off. Run python app.py in the project folder.";
  }
}

function show(verdict, cls, score = "", note = "", value = null) {
  $("result").hidden = false;
  $("verdict").textContent = verdict;
  $("verdict").className = cls;
  $("score").textContent = score;
  $("note").textContent = note;
  $("meter").hidden = value === null;
  if (value !== null) $("meter").value = value;
}

// Name the file by its real type (the server checks the extension).
async function prepare(blob, kind, url) {
  if (kind === "audio") {
    const fromUrl = url.split(/[?#]/)[0].split(".").pop().toLowerCase();
    const ext = AUDIO_EXT[blob.type] || (Object.values(AUDIO_EXT).includes(fromUrl) ? fromUrl : null);
    if (!ext) throw new Error("This audio type is not supported.");
    return new File([blob], `clip.${ext}`);
  }
  if (IMAGE_EXT[blob.type]) return new File([blob], `image.${IMAGE_EXT[blob.type]}`);
  let bitmap;
  try { bitmap = await createImageBitmap(blob); }
  catch { throw new Error("This image type is not supported (SVG, for example)."); }
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  canvas.getContext("2d").drawImage(bitmap, 0, 0);
  return new File([await canvas.convertToBlob({ type: "image/png" })], "image.png");
}

async function analyse(blob, kind, url, id) {
  const file = await prepare(blob, kind, url);
  if (file.size > MAX) throw new Error("The file is larger than 20 MB.");
  if (id !== latest) return;
  if (kind === "image") {
    $("preview").src = URL.createObjectURL(file);
    $("preview").hidden = false;
  }
  show("Checking…", "", "", "The first check can take a while as the model loads.");
  const body = new FormData();
  body.append("file", file);
  let response;
  try {
    response = await fetch(`${API}/api/${kind === "image" ? "analyse" : "analyse_audio"}`, { method: "POST", body });
  } catch {
    throw new Error("Could not reach the server. Check that python app.py is running.");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.error || `The server returned error ${response.status}.`);
  if (id !== latest) return;

  const r = kind === "image" ? data.model : data;
  const p = kind === "image" ? r.prob_fake : r.fake_probability;
  const label = { FAKE: "Likely fake", REAL: "Likely real", UNCERTAIN: "Uncertain" }[r.verdict];
  const scope = kind === "image"
    ? "Trained on ChatGPT-generated faces. Other images may be judged wrongly."
    : `Scored ${data.analysed_seconds} s of a ${data.duration_seconds} s clip.`;
  show(label, r.verdict, `Fake score ${p.toFixed(3)}, threshold ${r.threshold.toFixed(3)}`,
       `${scope} This is a model's opinion, not proof.`, p);
}

async function run(getBlob, kind, url) {
  const id = ++latest;
  $("preview").hidden = true;
  show("Reading file…", "");
  try {
    await analyse(await getBlob(), kind, url, id);
  } catch (error) {
    if (id === latest) show("Could not check", "", error.message);
  }
}

function runJob(job) {
  lastJob = job;
  run(async () => {
    try {
      const response = await fetch(job.url, { credentials: "include" });
      if (!response.ok) throw new Error();
      return await response.blob();
    } catch {
      throw new Error("Could not download this media. Allow access below, or save the file and choose it here. Streamed (blob:) audio is not supported.");
    }
  }, job.type, job.url);
}

async function takeJob() {
  const { job } = await chrome.storage.session.get("job");
  if (!job) return;
  await chrome.storage.session.remove("job");
  runJob(job);
}

async function updateAllow() {
  $("allow").hidden = await chrome.permissions.contains({ origins: ["<all_urls>"] });
}

$("allow").addEventListener("click", async () => {
  const granted = await chrome.permissions.request({ origins: ["<all_urls>"] });
  await updateAllow();
  if (granted && lastJob) runJob(lastJob);
});

$("file").addEventListener("change", () => {
  const file = $("file").files[0];
  if (!file) return;
  const kind = file.type.startsWith("image/") ? "image" : "audio";
  lastJob = null;
  run(async () => file, kind, file.name);
  $("file").value = "";
});

chrome.storage.session.onChanged.addListener((changes) => { if (changes.job?.newValue) takeJob(); });
takeJob();
updateAllow();
checkServer();
setInterval(checkServer, 5000);
