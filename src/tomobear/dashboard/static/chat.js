"use strict";

// The chat with the terminal assistant (src/tomobear/dashboard/chat.py): Claude Code or
// Codex, each under the person's own sign-in on the cluster. The server adds what the
// page shows to every question; the page sends the person's words and the view.

const chat = {
  open: false,
  provider: localStorage.getItem("tomobear-chat-provider") || "claude",
  providers: [],
  id: null,
  next: 0,
  running: false,
  turn: null,
  streaming: false,
};

const LABEL = { claude: "Claude Code", codex: "Codex" };

function chatEl(id) { return document.getElementById(id); }

function aboutView(view) {
  if (!view) return "the project";
  const cut = view.indexOf("/");
  const kind = view.slice(0, cut);
  const name = view.slice(cut + 1);
  return kind === "series" ? `tomogram and picks of ${name}`
    : kind === "ctf" ? `CTF of ${name}`
      : kind === "mra" ? `classification run ${name}`
        : kind === "fsc" ? `FSC ${name}` : "the project";
}

function showAbout() {
  chatEl("chat-about").textContent = `Sent with your question: you are looking at ${aboutView(live.view)}.`;
}

// ---- providers and their sign-in ----------------------------------------------------------

async function loadProviders(fresh = false) {
  chatEl("chat-provider-note").textContent = "Asking the clients whether you are signed in…";
  try {
    const answer = await api(`/api/chat/providers${fresh ? "?fresh=1" : ""}`);
    chat.providers = answer.providers;
  } catch (error) {
    chatEl("chat-provider-note").textContent = error.message;
    return;
  }
  drawProviders();
}

function drawProviders() {
  for (const name of ["claude", "codex"]) {
    const button = chatEl(`chat-${name}`);
    const found = chat.providers.find((one) => one.name === name);
    button.classList.toggle("active", chat.provider === name);
    button.classList.toggle("signed-in", Boolean(found && found.signed_in));
    button.classList.toggle("signed-out", Boolean(found && !found.signed_in));
    button.setAttribute("aria-pressed", String(chat.provider === name));
  }
  const found = chat.providers.find((one) => one.name === chat.provider);
  const note = chatEl("chat-provider-note");
  note.replaceChildren();
  if (!found) return;
  note.append(document.createTextNode(found.detail || ""));
  if (!found.signed_in && found.sign_in) {
    const how = document.createElement("p");
    how.className = "how";
    inline(how, found.sign_in);
    note.append(how);
  }
  chatEl("chat-send").disabled = chat.running || !found.signed_in;
}

function chooseProvider(name) {
  if (name === chat.provider) return;
  chat.provider = name;
  localStorage.setItem("tomobear-chat-provider", name);
  // A chat stays with the client it began with: another client starts a new one.
  if (chat.id && !chat.running) newChat();
  drawProviders();
}

// ---- chats ----------------------------------------------------------------------------------

async function loadChats() {
  let answer;
  try {
    answer = await api("/api/chats");
  } catch (error) {
    return;
  }
  const select = chatEl("chat-history");
  select.replaceChildren(new Option("New chat", ""));
  for (const one of answer.chats) {
    const when = one.id.slice(0, 8).replace(/(\d{4})(\d{2})(\d{2})/, "$3.$2.") + " "
      + one.id.slice(9, 11) + ":" + one.id.slice(11, 13);
    select.append(new Option(`${when} · ${LABEL[one.provider]} · ${one.title || "(empty)"}`, one.id));
  }
  select.value = chat.id || "";
}

function newChat() {
  chat.id = null;
  chat.next = 0;
  chat.turn = null;
  localStorage.removeItem("tomobear-chat-id");
  chatEl("chat-messages").replaceChildren();
  chatEl("chat-history").value = "";
  setRunning(false);
}

async function openChat(id) {
  if (!id) { newChat(); return; }
  let document_;
  try {
    document_ = await api(`/api/chat/${encodeURIComponent(id)}`);
  } catch (error) {
    newChat();
    return;
  }
  chat.id = id;
  chat.next = 0;
  chat.turn = null;
  localStorage.setItem("tomobear-chat-id", id);
  chat.provider = document_.provider;
  drawProviders();
  chatEl("chat-messages").replaceChildren();
  for (const event of document_.events) apply(event);
  chatEl("chat-history").value = id;
  if (document_.running) follow(`/api/chat/${encodeURIComponent(id)}/events?after=${chat.next}`);
  else setRunning(false);
}

function setRunning(running) {
  chat.running = running;
  chatEl("chat-stop").hidden = !running;
  chatEl("chat-send").hidden = running;
  const found = chat.providers.find((one) => one.name === chat.provider);
  chatEl("chat-send").disabled = running || !(found && found.signed_in);
  chatEl("chat-claude").disabled = running;
  chatEl("chat-codex").disabled = running;
  chatEl("chat-history").disabled = running;
  chatEl("chat-new").disabled = running;
}

// ---- asking and following the answer --------------------------------------------------------

async function send() {
  const box = chatEl("chat-input");
  const text = box.value.trim();
  if (!text || chat.running) return;
  setRunning(true);
  let response;
  try {
    response = await fetch("/api/chat", {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ chat: chat.id, provider: chat.provider, text, view: live.view || "" }),
    });
  } catch (error) {
    failed(`The server did not answer: ${error.message}`);
    return;
  }
  if (!response.ok) {
    let said = response.statusText;
    try { said = (await response.json()).error || said; } catch { /* the status says it */ }
    failed(said);
    return;
  }
  box.value = "";
  // A new chat's ID comes with its first answer.
  chat.id = response.headers.get("X-Chat-Id") || chat.id;
  if (chat.id) localStorage.setItem("tomobear-chat-id", chat.id);
  await read(response);
}

async function follow(path) {
  setRunning(true);
  let response;
  try {
    response = await fetch(path, { credentials: "same-origin" });
  } catch (error) {
    failed(`The server did not answer: ${error.message}`);
    return;
  }
  if (!response.ok) { failed(response.statusText); return; }
  await read(response);
}

// The answer comes as JSON lines; a blank line now and then keeps the tunnel open.
async function read(response) {
  chat.streaming = true;
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let held = "";
  let ended = false;
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      held += decoder.decode(value, { stream: true });
      let cut;
      while ((cut = held.indexOf("\n")) >= 0) {
        const line = held.slice(0, cut).trim();
        held = held.slice(cut + 1);
        if (!line) continue;
        const event = JSON.parse(line);
        apply(event);
        if (event.type === "end") ended = true;
      }
    }
  } catch (error) {
    // The stream broke (the tunnel, say): the turn goes on at the server.
  }
  chat.streaming = false;
  if (!ended && chat.id) {
    // The server ends a stream after an hour, or the connection broke: take it up again.
    setTimeout(() => follow(`/api/chat/${encodeURIComponent(chat.id)}/events?after=${chat.next}`), 2000);
    return;
  }
  setRunning(false);
  loadChats();
}

function failed(text) {
  line("error", text);
  setRunning(false);
}

async function stop() {
  if (!chat.id) return;
  chatEl("chat-stop").disabled = true;
  try {
    await fetch(`/api/chat/${encodeURIComponent(chat.id)}/stop`, {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json" }, body: "{}",
    });
  } finally {
    chatEl("chat-stop").disabled = false;
  }
}

// ---- drawing the events -------------------------------------------------------------------

function apply(event) {
  if (typeof event.n === "number") {
    if (event.n < chat.next) return; // seen already
    chat.next = event.n + 1;
  }
  const messages = chatEl("chat-messages");
  const atEnd = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 40;
  if (event.type === "question") {
    const block = document.createElement("div");
    block.className = "question";
    const about = document.createElement("p");
    about.className = "about";
    about.textContent = `about ${event.about}`;
    const text = document.createElement("p");
    text.textContent = event.text;
    block.append(text, about);
    messages.append(block);
    chat.turn = { text: null, tools: null, toolCount: 0, raw: "" };
  } else if (event.type === "text") {
    const turn = currentTurn();
    if (!turn.text) {
      turn.text = document.createElement("div");
      turn.text.className = "answer";
      turn.raw = "";
      messages.append(turn.text);
    }
    turn.raw += event.text;
    renderMarkdown(turn.text, turn.raw);
  } else if (event.type === "tool") {
    const turn = currentTurn();
    if (!turn.tools) {
      turn.tools = document.createElement("details");
      turn.tools.className = "tools";
      turn.tools.dataset.count = "0";
      turn.tools.dataset.failed = "0";
      turn.tools.append(document.createElement("summary"), document.createElement("ul"));
      messages.append(turn.tools);
    }
    turn.tools.dataset.count = String(Number(turn.tools.dataset.count) + 1);
    countTools(turn.tools);
    const item = document.createElement("li");
    if (event.id) item.dataset.tool = event.id;
    if (typeof event.t === "number") item.dataset.t = String(event.t);
    const code = document.createElement("code");
    code.textContent = event.detail ? `${event.name}: ${event.detail}` : event.name;
    item.append(code);
    turn.tools.querySelector("ul").append(item);
    turn.text = null; // text after a command starts a new paragraph block
  } else if (event.type === "started") {
    if (typeof event.t === "number") currentTurn().started = event.t;
  } else if (event.type === "tool-done") {
    const item = toolItem(messages, event.tool);
    if (item) toolTime(item, event);
  } else if (event.type === "tool-error") {
    // A command that failed or was refused: said under it, in the list.
    const item = toolItem(messages, event.tool);
    if (item) {
      toolTime(item, event);
      item.classList.add("failed");
      const said = document.createElement("span");
      said.className = "tool-error";
      said.textContent = event.text;
      item.append(said);
      const tools = item.closest(".tools");
      tools.dataset.failed = String(Number(tools.dataset.failed) + 1);
      countTools(tools);
    }
  } else if (event.type === "permission") {
    messages.append(questionBox(event));
    if (chat.turn) chat.turn.text = null;
  } else if (event.type === "permission-answer") {
    const box = [...messages.querySelectorAll(".chat-permission")]
      .find((one) => one.dataset.question === event.id);
    if (box) answered(box, event);
  } else if (event.type === "note" || event.type === "error") {
    line(event.type, event.text);
    // Text after a note goes below it, not into the answer block above.
    if (chat.turn) chat.turn.text = null;
  } else if (event.type === "end") {
    const words = { done: "answered", stopped: "stopped", failed: "failed" };
    const started = chat.turn && typeof chat.turn.started === "number"
      ? `, ${chat.turn.started} s of them starting the client` : "";
    line("end", `${words[event.state] || event.state} after ${event.seconds} s${started}`);
    chat.turn = null;
  }
  if (atEnd) messages.scrollTop = messages.scrollHeight;
}

function toolItem(messages, id) {
  return [...messages.querySelectorAll(".tools li")]
    .find((one) => one.dataset.tool && one.dataset.tool === id);
}

function toolTime(item, event) {
  // How long the command took, from the events' seconds since the question.
  if (typeof event.t !== "number" || !item.dataset.t || item.querySelector(".tool-time")) return;
  const time = document.createElement("span");
  time.className = "tool-time";
  time.textContent = `${(event.t - Number(item.dataset.t)).toFixed(1)} s`;
  item.querySelector("code").after(time);
}

function currentTurn() {
  if (!chat.turn) chat.turn = { text: null, tools: null, toolCount: 0, raw: "" };
  return chat.turn;
}

function countTools(tools) {
  const count = Number(tools.dataset.count);
  const failed = Number(tools.dataset.failed);
  tools.querySelector("summary").textContent =
    `ran ${count} ${count === 1 ? "command" : "commands"}`
    + (failed ? `, ${failed} failed or refused` : "");
}

// ---- the client's questions: what a terminal would ask, asked here ---------------------------

const ASKS = {
  Bash: "to run a command",
  Write: "to write a file",
  Edit: "to change a file",
  shell: "to run a command outside its sandbox",
  patch: "to change files",
  permissions: "for more permissions",
};

function questionBox(event) {
  const box = document.createElement("div");
  box.className = "chat-permission";
  box.dataset.question = event.id;
  const title = document.createElement("p");
  title.className = "title";
  title.textContent = `${LABEL[chat.provider] || "The assistant"} asks ${ASKS[event.tool] || `to use ${event.tool}`}`;
  box.append(title);
  if (event.reason) {
    const reason = document.createElement("p");
    reason.className = "reason";
    reason.textContent = event.reason;
    box.append(reason);
  }
  if (event.detail) {
    const detail = document.createElement("pre");
    detail.textContent = event.detail;
    box.append(detail);
  }
  if (event.path) {
    const path = document.createElement("p");
    path.className = "path";
    const code = document.createElement("code");
    code.textContent = event.path;
    path.append(document.createTextNode(event.tool === "shell" ? "in " : "path: "), code);
    box.append(path);
  }
  const buttons = document.createElement("div");
  buttons.className = "buttons";
  for (const [label, allow] of [["Allow", true], ["Deny", false]]) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.className = allow ? "allow" : "deny";
    button.addEventListener("click", () => answerQuestion(event.id, allow, box));
    buttons.append(button);
  }
  box.append(buttons);
  return box;
}

async function answerQuestion(id, allow, box) {
  const buttons = box.querySelectorAll(".buttons button");
  for (const button of buttons) button.disabled = true;
  let said = null;
  try {
    const response = await fetch(`/api/chat/${encodeURIComponent(chat.id)}/permission`, {
      method: "POST", credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: id, allow }),
    });
    if (!response.ok) {
      said = response.statusText;
      try { said = (await response.json()).error || said; } catch { /* the status says it */ }
    }
  } catch (error) {
    said = `The server did not answer: ${error.message}`;
    for (const button of buttons) button.disabled = false;
  }
  // When it went through, the answer comes back in the stream and replaces the buttons.
  if (said) {
    const error = document.createElement("p");
    error.className = "chat-error";
    error.textContent = said;
    box.append(error);
  }
}

function answered(box, event) {
  const buttons = box.querySelector(".buttons");
  if (buttons) buttons.remove();
  const said = document.createElement("p");
  said.className = `answer ${event.allow ? "allowed" : "denied"}`;
  said.textContent = event.allow ? "Allowed"
    : event.by === "stop" ? "Not answered: Stop ended the answer"
      : event.by === "end" ? "Not answered: the answer had ended" : "Denied";
  box.append(said);
}

function line(kind, text) {
  const element = document.createElement("p");
  element.className = `chat-${kind}`;
  element.textContent = text;
  chatEl("chat-messages").append(element);
}

// A small subset of Markdown, built as elements (never as HTML from the answer): code
// blocks, tables, headings, lists, `code` and **bold**.
function renderMarkdown(target, text) {
  target.replaceChildren();
  const lines = text.split("\n");
  let i = 0;
  while (i < lines.length) {
    const current = lines[i];
    if (current.trim().startsWith("```")) {
      const block = [];
      i += 1;
      while (i < lines.length && !lines[i].trim().startsWith("```")) block.push(lines[i++]);
      i += 1;
      const pre = document.createElement("pre");
      pre.textContent = block.join("\n");
      target.append(pre);
    } else if (current.trim().startsWith("|")) {
      const rows = [];
      while (i < lines.length && lines[i].trim().startsWith("|")) rows.push(lines[i++].trim());
      target.append(table(rows));
    } else if (/^\s*([-*]|\d+\.)\s+/.test(current)) {
      const list = document.createElement(/^\s*\d+\./.test(current) ? "ol" : "ul");
      while (i < lines.length && /^\s*([-*]|\d+\.)\s+/.test(lines[i])) {
        const item = document.createElement("li");
        inline(item, lines[i].replace(/^\s*([-*]|\d+\.)\s+/, ""));
        list.append(item);
        i += 1;
      }
      target.append(list);
    } else if (/^#{1,4}\s/.test(current)) {
      const heading = document.createElement("p");
      heading.className = "heading";
      inline(heading, current.replace(/^#{1,4}\s/, ""));
      target.append(heading);
      i += 1;
    } else if (current.trim() === "") {
      i += 1;
    } else {
      const paragraph = [];
      while (i < lines.length && lines[i].trim() !== "" && !/^(\s*```|\s*\||\s*([-*]|\d+\.)\s|#{1,4}\s)/.test(lines[i])) {
        paragraph.push(lines[i++].trim());
      }
      const element = document.createElement("p");
      inline(element, paragraph.join("\n"));
      target.append(element);
    }
  }
}

function table(rows) {
  const element = document.createElement("table");
  const cells = (row) => row.replace(/^\|/, "").replace(/\|$/, "").split("|").map((cell) => cell.trim());
  rows.forEach((row, index) => {
    if (/^\|?\s*:?-{2,}/.test(row)) return; // the line under the heading
    const tr = document.createElement("tr");
    for (const cell of cells(row)) {
      const td = document.createElement(index === 0 ? "th" : "td");
      inline(td, cell);
      tr.append(td);
    }
    element.append(tr);
  });
  return element;
}

// A link's target is a file on the cluster, which the browser cannot open: its text,
// then the path as code.
function inline(target, text) {
  const pattern = /(`[^`]+`|\*\*[^*]+\*\*|\[[^\]]+\]\([^)\s]+\))/g;
  let last = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > last) target.append(document.createTextNode(text.slice(last, match.index)));
    const piece = match[0];
    if (piece.startsWith("[")) {
      const cut = piece.indexOf("](");
      const code = document.createElement("code");
      code.textContent = piece.slice(cut + 2, -1);
      target.append(document.createTextNode(`${piece.slice(1, cut)} (`), code,
        document.createTextNode(")"));
    } else {
      const element = document.createElement(piece.startsWith("`") ? "code" : "strong");
      element.textContent = piece.startsWith("`") ? piece.slice(1, -1) : piece.slice(2, -2);
      target.append(element);
    }
    last = match.index + piece.length;
  }
  if (last < text.length) target.append(document.createTextNode(text.slice(last)));
}

// ---- the panel ------------------------------------------------------------------------------

function toggleChat(open = !chat.open) {
  chat.open = open;
  chatEl("chat").hidden = !open;
  document.body.classList.toggle("chat-open", open);
  if (!open) return;
  showAbout();
  if (!chat.providers.length) loadProviders();
  loadChats();
  chatEl("chat-input").focus();
}

function setUpChat() {
  if (!chatEl("chat")) return;
  chatEl("chat-toggle").addEventListener("click", () => toggleChat());
  chatEl("chat-close").addEventListener("click", () => toggleChat(false));
  chatEl("chat-claude").addEventListener("click", () => chooseProvider("claude"));
  chatEl("chat-codex").addEventListener("click", () => chooseProvider("codex"));
  chatEl("chat-recheck").addEventListener("click", () => loadProviders(true));
  chatEl("chat-new").addEventListener("click", newChat);
  chatEl("chat-history").addEventListener("change", (event) => openChat(event.target.value));
  chatEl("chat-send").addEventListener("click", send);
  chatEl("chat-stop").addEventListener("click", stop);
  chatEl("chat-input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); send(); }
  });
  window.addEventListener("hashchange", showAbout);
  drawProviders();
  const kept = localStorage.getItem("tomobear-chat-id");
  if (kept) openChat(kept);
}

setUpChat();
