"use strict";
const $ = (id) => document.getElementById(id);
const put = (id, text) => ($(id).textContent = text);
const show = (id, visible) => ($(id).hidden = !visible);
const el = (tag, text, parent) => {
  const e = document.createElement(tag);
  e.textContent = text;
  parent.append(e);
  return e;
};
const on = (id, fn) => ($(id).onclick = fn);
let token = "",
  ws,
  info = {},
  capture,
  decision,
  reply,
  receipt,
  sessionSource,
  attempt = 0;
const urls = [];
const makeURL = (blob) => {
  const url = URL.createObjectURL(blob);
  urls.push(url);
  return url;
};
function fail(msg) {
  put("error", msg);
  show("error", true);
  $("error").scrollIntoView({ block: "nearest" });
}
window.addEventListener("unhandledrejection", (e) =>
  fail(e.reason.message || "Connection failed"),
);
async function api(path, body, method = body ? "POST" : "GET") {
  show("error", false);
  const headers = token ? { Authorization: "Bearer " + token } : {};
  if (body) headers["Content-Type"] = "application/json";
  const identity = token;
  const res = await fetch("/v2/" + path, {
    headers,
    method,
    body: body ? JSON.stringify(body) : undefined,
  });
  if (identity !== token) throw Error("Workspace changed. Reload this panel.");
  if (!res.ok) {
    const reason = (await res.json().catch(() => ({}))).detail;
    throw Error(
      res.status === 403
        ? "Connect the appropriate private token in the top right."
        : typeof reason === "string"
          ? reason
          : "Check the input or service configuration.",
    );
  }
  return path.endsWith("/audio") ? res.blob() : res.json();
}
const cases = [
  [
    "Paanch nahi, pandrah packet chahiye.",
    "Mujhe paanch packet chahiye.",
    "hi",
    "pandrah",
  ],
  ["Recipient name is Neha", "Recipient name is Sneha", "en", "Neha"],
  ["Do not cancel the booking", "Cancel the booking", "en", "Keep my booking"],
  ["Thanks for your help", "Thanks for your help", "en", ""],
];
function drawWave() {
  for (let i = 0; i < 96; i++) {
    const height =
      4 +
      55 *
        Math.pow(Math.sin(0.052 * i), 2) *
        (0.15 + 0.85 * Math.abs(Math.cos(i * 8.63)));
    const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    for (const [k, v] of Object.entries({
      x: i * 5,
      y: 38 - height / 2,
      width: 3,
      height,
      rx: 1.5,
      fill: i > 66 ? "#5b8c79" : "#c9f3a1",
    }))
      bar.setAttribute(k, v);
    $("wave").append(bar);
  }
}
function clearAudio() {
  if (!capture) return;
  capture.stream.getTracks().forEach((track) => track.stop());
  capture.ctx.close();
  clearTimeout(capture.timer);
  capture = null;
  show("stop", false);
}
function reset() {
  attempt++;
  clearAudio();
  if (ws) {
    const old = ws;
    ws = null;
    old.close();
  }
  window.speechSynthesis?.cancel();
  decision = reply = receipt = null;
  for (const id of [
    "turn",
    "verification",
    "receipt",
    "retain",
    "error",
    "stop",
  ])
    show(id, false);
  for (const id of ["consent", "keep", "training", "collab", "asr", "partner"])
    $(id).checked = false;
  for (const id of ["reply", "speaker", "clip"]) $(id).value = "";
  $("participants").value = "";
  $("variety").value = "unspecified";
  $("save").disabled = false;
  $("run").disabled = false;
  put("badge", "Waiting");
  put("state", "Ready to listen");
  put(
    "reason",
    "Analyze the instruction to see which details might need clarification.",
  );
  put("tracefoot", "No decision yet");
  put("heard", "");
  put("saved", "");
}
function example(i) {
  reset();
  $("provider").value = "text";
  show("voice", false);
  show("primaryText", true);
  put("run", "Analyze instruction →");
  [
    $("text").value,
    $("other").value,
    $("language").value,
    $("reply").placeholder,
  ] = cases[i];
  [...$("examples").children].forEach((btn, j) =>
    btn.classList.toggle("selected", j === i),
  );
}
[...$("examples").children].forEach(
  (btn, i) => (btn.onclick = () => example(i)),
);
on("reset", () => example(0));
$("provider").onchange = () => {
  reset();
  const p = $("provider").value;
  show("voice", p !== "text");
  show("rehearsal", p === "rehearsal");
  if (p === "rehearsal") $("language").value = "en";
  show("primaryText", ["text", "integration"].includes(p));
  $("text").value = $("other").value = "";
  put("run", p === "text" ? "Analyze instruction →" : "Start audio →");
};
for (const id of ["text", "other", "language", "clip", "consent"]) {
  $(id).oninput = () => {
    for (const btn of $("examples").children) btn.classList.remove("selected");
    if (ws) reset();
  };
}
function usingSample() {
  return sessionSource === "rehearsal" && $("useSample").checked;
}
async function record(connection, useFile) {
  const ctx = new AudioContext({ sampleRate: 16000 });
  let stream;
  try {
    if (useFile || usingSample()) {
      const file = usingSample()
        ? await (await fetch(decision ? "/reply.wav" : "/order.wav")).blob()
        : $("clip").files[0];
      if (file.size > 10000000) throw Error("File exceeds 10 MB");
      const audio = await ctx.decodeAudioData(await file.arrayBuffer());
      if (audio.duration > 30 || audio.duration < 0.1)
        throw Error("Use a clip between 0.1 and 30 seconds");
      const pcm = Int16Array.from(
        audio.getChannelData(0),
        (x) => Math.min(1, Math.max(-1, x)) * 32767,
      );
      for (let i = 0; i < pcm.length; i += 1600) {
        if (connection !== ws) return;
        connection.send(pcm.slice(i, i + 1600));
        if (sessionSource === "prisma")
          await new Promise((done) => setTimeout(done, 100));
      }
      connection.send("end");
      return;
    }
    await ctx.audioWorklet.addModule("/pcm.js");
    stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    if (connection !== ws) return;
    await ctx.resume();
    const node = new AudioWorkletNode(ctx, "pcm");
    const chunks = [];
    let n = 0;
    node.port.onmessage = (e) => {
      if (connection !== ws || !capture) return;
      chunks.push(e.data);
      n += e.data.length;
      if (n >= 1024) {
        connection.send(new Blob(chunks));
        chunks.length = 0;
        n = 0;
      }
    };
    ctx.createMediaStreamSource(stream).connect(node);
    node.connect(ctx.destination);
    const finish = () => {
      if (connection !== ws || !capture) return;
      if (n) connection.send(new Blob(chunks));
      clearAudio();
      connection.send("end");
      put("badge", "Transcribing");
    };
    capture = { ctx, stream, timer: setTimeout(finish, 29000) };
    on("stop", finish);
    show("stop", true);
    put("badge", "Recording");
  } finally {
    if (capture?.ctx !== ctx) {
      stream?.getTracks().forEach((t) => t.stop());
      ctx.close();
    }
  }
}
async function monitor() {
  const stats = await api("monitor");
  $("totals").replaceChildren();
  put(
    "drift",
    stats.drift_warning
      ? "Intervention rate changed by " +
          Math.round(100 * stats.intervention_rate_delta) +
          " points. Review the last 200 decisions."
      : "",
  );
  for (const [k, v] of Object.entries({
    Questions: stats.counts.clarify || 0,
    Confirmed: stats.counts.confirmed || 0,
    "Decision p95": stats.p95_ms + " ms",
  })) {
    const node = el("div", "", $("totals"));
    el("strong", v, node);
    el("small", k, node);
  }
}
function send(op, fields = {}) {
  if (ws?.readyState !== 1) {
    fail("Start a new session.");
    return;
  }
  ws.send(JSON.stringify({ op, ...fields }));
}
async function display(data, connection) {
  const s = data.state;
  if (s === "ready") {
    try {
      await record(connection, !decision && $("clip").files.length > 0);
    } catch (e) {
      if (ws === connection) {
        reset();
        fail(e.message);
      }
    }
    return;
  }
  if (s === "partial") {
    put("heard", data.text);
    return;
  }
  if (s === "speech") {
    const bytes = Uint8Array.from(atob(data.wav), (c) => c.charCodeAt(0));
    return new Audio(makeURL(new Blob([bytes], { type: "audio/wav" }))).play();
  }
  if (s === "retained") {
    put("saved", "Evidence ID for revocation: " + data.id);
    $("save").disabled = true;
    return;
  }
  $("run").disabled = false;
  if (data.version) {
    decision = data;
    put(
      "heard",
      sessionSource !== "text" && data.transcript
        ? "Heard: " + data.transcript
        : "",
    );
    show(
      "retain",
      !["text", "rehearsal"].includes(sessionSource) && s !== "hold",
    );
  }
  show("turn", s === "clarify");
  show("verification", s === "verify");
  show("receipt", s === "confirmed");
  put("recordReply", usingSample() ? "Use sample reply" : "Record reply");
  show(
    "recordReply",
    ["rehearsal", "prisma", "whisper"].includes(sessionSource),
  );
  show("timbre", !!token && info.gnani && sessionSource === "prisma");
  put(
    "badge",
    {
      clarify: "Question " + data.questions + " / 2",
      verify: "Check value",
      confirmed: "Confirmed",
      hold: "On hold",
      observe: "No prompt",
    }[s],
  );
  put(
    "state",
    {
      clarify: data.question,
      verify: "Did you mean “" + data.candidate + "”?",
      confirmed: "Confirmed · " + data.candidate,
      hold: "Manual review required",
      observe: "No clarification triggered",
    }[s],
  );
  const reason = {
    clarify: decision?.signals?.join(" · ") || "Learned risk score",
    verify: "Waiting for the speaker’s explicit confirmation.",
    confirmed: "Only this field is verified. No transaction was made.",
    hold: "Do not proceed. Use a trusted confirmation channel.",
    observe:
      "No supported risk was flagged. Normal application safeguards still apply.",
  }[s];
  put("reason", data.error || reason);
  if (data.error) show("retain", false);
  if (s === "verify") reply = data.candidate;
  if (s === "confirmed")
    receipt = {
      scope: data.scope,
      value: data.candidate,
      speaker_confirmed: true,
      training_authorized: false,
      version: decision.version,
    };
  if (decision)
    put(
      "tracefoot",
      (decision.version === "rules"
        ? "Rules"
        : "Model " + decision.version.slice(0, 8)) +
        " · " +
        decision.ms +
        " ms" +
        (decision.risk === null ? "" : " · risk " + decision.risk),
    );
  await monitor();
}
on("run", () => {
  const provider = $("provider").value;
  if (provider !== "text" && !$("consent").checked)
    return fail("Confirm audio processing permission.");
  if (!["text", "rehearsal"].includes(provider) && !token)
    return fail("Connect an app token.");
  if (["text", "integration"].includes(provider) && !$("text").value.trim())
    return fail("Enter a primary transcript.");
  if (ws) {
    ws.close();
    clearAudio();
  }
  for (const id of ["turn", "verification", "receipt", "retain", "error"])
    show(id, false);
  for (const id of ["keep", "training", "collab", "asr", "partner"])
    $(id).checked = false;
  $("participants").value = "";
  $("variety").value = "unspecified";
  $("save").disabled = false;
  put("saved", "");
  $("speaker").value = "";
  $("reply").value = "";
  decision = reply = receipt = null;
  sessionSource = provider;
  $("run").disabled = true;
  put("badge", "Connecting");
  put("state", "Checking instruction…");
  put("reason", "");
  put("heard", "");
  const c = (ws = new WebSocket(
    (location.protocol === "https:" ? "wss://" : "ws://") +
      location.host +
      "/v2/session",
  ));
  c.onopen = () => {
    if (c === ws)
      c.send(
        JSON.stringify({
          token,
          provider,
          language: $("language").value,
          text: $("text").value,
          other: $("other").value,
          process: $("consent").checked,
        }),
      );
  };
  c.onmessage = (e) => {
    if (c === ws) display(JSON.parse(e.data), c);
  };
  c.onclose = () => {
    if (ws === c) {
      clearAudio();
      $("run").disabled = false;
      show("retain", false);
      if (
        !receipt &&
        (!$("turn").hidden || !$("verification").hidden || !decision)
      ) {
        show("turn", false);
        show("verification", false);
        put("badge", "Closed");
        put("state", "Session closed · no action");
        put("reason", "Check access and start a fresh session.");
      }
    }
  };
});
on("speak", () => {
  const msg = new SpeechSynthesisUtterance(decision.question);
  msg.lang = $("language").value === "hi" ? "hi-IN" : "en-IN";
  speechSynthesis.speak(msg);
});
on("timbre", () => send("speak"));
on("respond", () => {
  send("reply", { value: $("reply").value });
  $("reply").value = "";
});
on("recordReply", () => send("audio_reply"));
on("confirm", () => send("confirm", { value: reply, verified: true }));
on("decline", () => {
  reset();
  put("state", "Rejected · no action");
  put("reason", "Verify manually or begin a fresh session.");
});
on("receipt", () => {
  const link = document.createElement("a");
  link.href = makeURL(
    new Blob([JSON.stringify(receipt, null, 2)], { type: "application/json" }),
  );
  link.download = "bolifix-receipt.json";
  link.click();
});
on("save", () => {
  if (
    !$("keep").checked ||
    !/^spk-[a-zA-Z0-9_-]{1,24}$/.test($("speaker").value)
  )
    return fail("Confirm retention and provide a pseudonym like spk-001.");
  const participants = $("collab").checked
    ? $("participants")
        .value.split(",")
        .map((x) => x.trim())
    : [];
  if (
    $("collab").checked &&
    (new Set(participants).size < 2 ||
      participants.some((a) => !/^[A-Za-z0-9]{1,24}$/.test(a)))
  )
    return fail("List the authorized participating apps including yours.");
  if (($("collab").checked || $("asr").checked) && !$("training").checked)
    return fail("Additional model permissions require training consent.");
  send("retain", {
    permissions: {
      retain: true,
      participants,
      speaker: $("speaker").value,
      variety: $("variety").value,
      training: $("training").checked,
      collaborate: $("collab").checked,
      independent_asr: $("asr").checked,
      partner_research: $("partner").checked,
    },
  });
});
function showReport(r) {
  put(
    "labTitle",
    r.synthetic
      ? "Synthetic experiment · offline only"
      : "Candidate " + r.id.slice(0, 8),
  );
  put(
    "labInfo",
    Object.entries(r.splits)
      .map(
        ([k, v]) =>
          k +
          " " +
          v.clips +
          " clips / " +
          v.speakers +
          (r.synthetic ? " simulated IDs" : " speakers"),
      )
      .join(" · "),
  );
  $("metrics").replaceChildren();
  const table = el("table", "", $("metrics"));
  const pct = (n) => (n == null ? "—" : (n * 100).toFixed(1) + "%");
  for (const [index, cells] of [
    ["Policy", "Misses", "False alarms", "Recall", "Unnecessary prompts"],
    ...["rules", "candidate"].map((k) => [
      k,
      r[k].fn,
      r[k].fp,
      pct(r[k].recall),
      pct(r[k].unnecessary_rate),
    ]),
  ].entries()) {
    const row = el("tr", "", table);
    cells.forEach((v) => el(index ? "td" : "th", v, row));
  }
  el(
    "p",
    "Scorer p95 " +
      r.scorer_p95_ms +
      " ms · Threshold " +
      r.model.threshold +
      " · " +
      (r.blocked_by.length
        ? "Blocked: " + r.blocked_by.join(", ")
        : "Eligible for operator review"),
    $("metrics"),
  );
  $("slices").replaceChildren();
  const details = el("details", "", $("slices"));
  el("summary", "Test slices and learned weights", details);
  Object.entries(r.slices).forEach(([key, v]) =>
    el(
      "p",
      key +
        " · " +
        v.candidate.n +
        " examples · " +
        v.candidate.fn +
        " misses · " +
        v.candidate.fp +
        " false alarms",
      details,
    ),
  );
  r.features.forEach((k, i) =>
    el("p", k + " · " + r.model.weights[i].toFixed(3), details),
  );
}
on("simulate", async () => showReport(await api("example")));
on("train", async () => showReport(await api("train", {})));
async function deploy(id) {
  await api("activate/" + id, {});
  put("registry", "Active version: " + id);
}
on("rollback", () => deploy("rules"));
on("versions", async () => {
  const rows = await api("versions");
  put("registry", rows.length ? "" : "No trained candidates.");
  rows.forEach((v) => {
    const a = el("article", "", $("registry"));
    el("code", v.id, a);
    el("p", JSON.stringify(v.metrics), a);
    const b = el("button", v.eligible ? "Activate" : "Blocked", a);
    b.disabled = !v.eligible;
    b.onclick = () => deploy(v.id);
  });
});
function check(parent, txt) {
  const label = el("label", "", parent);
  label.className = "check";
  const box = el("input", "", label);
  box.type = "checkbox";
  label.append(txt);
  return box;
}
async function loadQueue() {
  const epoch = attempt;
  const rows = await api("records");
  if (epoch !== attempt) return;
  put("queue", rows.length ? "" : "No recordings available to this identity.");
  for (const row of rows) {
    const path = "records/" + row.id;
    const a = el("article", "", $("queue"));
    el(
      "h3",
      row.language.toUpperCase() +
        " · " +
        row.status +
        " · " +
        row.reviews +
        " / 2 independent reviews",
      a,
    );
    el("code", row.id, a);
    el(
      "p",
      "Expires " +
        new Date(row.expires * 1000).toLocaleString() +
        " · Training permission: " +
        (row.training_opt_in ? "yes" : "no"),
      a,
    );
    if (row.status === "pending" && row.can_review) {
      el("button", "Listen to original", a).onclick = async (e) => {
        const blob = await api(path + "/audio");
        if (epoch !== attempt) return;
        e.target.remove();
        const audio = el("audio", "", a);
        audio.src = makeURL(blob);
        audio.controls = true;
        const ref = el("textarea", "", a);
        ref.placeholder = "Type the exact words you heard";
        const listened = check(a, "I listened independently to the original");
        el("button", "Lock transcript", a).onclick = async (e) => {
          const data = await api(path + "/reference", {
            reference: ref.value,
            listened: listened.checked,
          });
          e.target.remove();
          ref.disabled = true;
          el("p", "ASR hypothesis: " + data.hypothesis, a);
          const category = el("select", "", a);
          for (const k of [
            "uncertain",
            "clean",
            "quantity",
            "person",
            "action",
            "other",
          ])
            el("option", k, category);
          el("button", "Submit assessment", a).onclick = async () => {
            await api(path + "/review", { category: category.value });
            await loadQueue();
          };
        };
      };
    }
    if (!row.can_review) {
      if (row.status === "agreed" && row.training_opt_in) {
        const screened = check(a, "Personal information screened"),
          rights = check(a, "Provider terms permit use"),
          verified = check(a, "Verified speaker grouping"),
          shared = check(a, "Allow separately authorized collaboration");
        el("button", "Approve for training", a).onclick = async () => {
          await api(path + "/approve", {
            screened: screened.checked,
            rights: rights.checked,
            speaker_verified: verified.checked,
            collaborate: shared.checked,
          });
          await loadQueue();
        };
      }
      el("button", "Erase and revoke", a).onclick = async () => {
        if (confirm("Delete evidence and dependent detector versions?")) {
          await api(path, null, "DELETE");
          await loadQueue();
        }
      };
    }
  }
}
on("load", loadQueue);
async function learn(topic) {
  const data = await api("coach/" + topic);
  put("retrieval", data.mode + " · Ranked by relevance");
  $("articles").replaceChildren();
  if (data.explanation)
    el(
      "p",
      "AI study note · check against the first source: " + data.explanation,
      $("articles"),
    );
  for (const v of data.cards) {
    const a = el("article", "", $("articles"));
    el("h2", v.title, a);
    el("p", v.body, a);
    el("code", v.source, a);
  }
  for (const b of $("topics").children)
    b.classList.toggle("selected", b.textContent === topic);
}
const tabs = document.querySelectorAll("[data-page]");
for (const btn of tabs)
  btn.onclick = () => {
    show("error", false);
    for (const other of tabs) {
      other.classList.toggle("active", btn === other);
      show(other.dataset.page, btn === other);
    }
    if (btn.dataset.page !== "live" && capture) reset();
    if (btn.dataset.page === "guide") learn("quantity");
  };
on("connect", () => $("settings").showModal());
$("settings").oncancel = () => { $("token").value = ""; };
$("settings").querySelector("form").onsubmit = (event) => {
  if (event.submitter?.value === "apply") {
    token = $("token").value.trim();
    example(0);
    urls.splice(0).forEach((url) => URL.revokeObjectURL(url));
    put("mode", token ? "Private token" : "Demo mode");
    put("queue", "Load your private queue.");
    put("registry", "");
    put("metrics", "");
    put("slices", "");
    put("labInfo", "Run an experiment or train on approved clips.");
    put("labTitle", "Evaluation");
    put("totals", "");
  }
  $("token").value = "";
};
async function init() {
  drawWave();
  example(0);
  info = await api("health");
  put(
    "availability",
    info.private
      ? "Private workspace enabled. Use your assigned role."
      : "Text and offline rehearsal enabled. Private audio and review require the vault setup in the README.",
  );
  for (const topic of info.topics)
    el("button", topic, $("topics")).onclick = () => learn(topic);
  await monitor();
}
init();
