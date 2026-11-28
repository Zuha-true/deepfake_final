const $ = (id) => document.getElementById(id);
const cfg = window.CFG;

function bandHelp() {
  const b = parseFloat($("band").value), t = cfg.threshold;
  $("bandVal").textContent = b.toFixed(2);
  const lo = Math.max(0, t - b).toFixed(2), hi = Math.min(1, t + b).toFixed(2);
  $("bandHelp").textContent = b === 0
    ? "Band off: every image gets FAKE or REAL, even when the score is close to the threshold."
    : `Scores from ${lo} to ${hi} are reported as UNCERTAIN instead of forcing FAKE or REAL.`;
}
$("band").addEventListener("input", bandHelp);
bandHelp();

$("file").addEventListener("change", () => {
  const f = $("file").files[0];
  if (!f) { $("preview").hidden = true; return; }
  $("preview").src = URL.createObjectURL(f);
  $("preview").hidden = false;
});

function showErr(msg) { $("err").textContent = msg; $("err").hidden = false; $("out").hidden = true; $("empty").hidden = true; }

$("form").addEventListener("submit", async (e) => {
  e.preventDefault();
  $("err").hidden = true;
  if (!$("file").files[0]) { showErr("Choose an image first."); return; }
  const fd = new FormData($("form"));
  $("go").disabled = true; $("go").textContent = "Analysing...";
  try {
    const r = await fetch("/api/analyse", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) { showErr(j.error || "Request failed."); return; }
    render(j);
  } catch (err) {
    showErr("Could not reach the server: " + err);
  } finally {
    $("go").disabled = false; $("go").textContent = "Analyse image";
  }
});

function render(j) {
  const m = j.model;
  $("empty").hidden = true; $("out").hidden = false;
  $("meta").textContent = `Completed in ${j.seconds} seconds. Report ${j.report_id}`;
  const label = { FAKE: "Likely fake", REAL: "Likely real", UNCERTAIN: "Uncertain" }[m.verdict];
  $("badge").textContent = label;
  $("badge").className = "badge " + { FAKE: "fake", REAL: "real", UNCERTAIN: "unc" }[m.verdict];

  const pc = (x) => (x * 100) + "%";
  $("zReal").style.width = pc(m.uncertain_low);
  $("zUnc").style.width = pc(m.uncertain_high - m.uncertain_low);
  $("zFake").style.width = pc(1 - m.uncertain_high);
  $("marker").style.left = `calc(${pc(m.prob_fake)} - 1px)`;
  $("thrLabel").textContent = `threshold ${m.threshold.toFixed(2)}, band ±${m.band.toFixed(2)}`;
  $("scoreLine").textContent = `${m.name}: P(fake) = ${m.prob_fake.toFixed(3)}`;

  const body = $("cmpBody"); body.innerHTML = "";
  $("cmpWrap").hidden = j.baselines.length === 0;
  j.baselines.forEach((b) => {
    const tr = document.createElement("tr");
    const cells = b.error ? [b.name, "-", "error: " + b.error] : [b.name, b.prob_fake.toFixed(3), b.verdict];
    cells.forEach((c) => { const td = document.createElement("td"); td.textContent = c; tr.appendChild(td); });
    body.appendChild(tr);
  });
}
