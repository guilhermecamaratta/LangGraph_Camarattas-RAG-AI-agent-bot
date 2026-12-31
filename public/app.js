// Everything from users or the AI is added as text nodes, never as HTML, so it cannot run scripts.

const MAX_FILE_MB = 4; // Same limit as docchat/config.py.
const SAMPLE_NAME = "guilherme_camaratta_resume.md";

const $ = (id) => document.getElementById(id);
let files = [];
// Starts busy: acting before the first response, which sets the session cookie, would create a
// second session and lose the first one.
let busy = true;

function element(tag, { className = "", text = "" } = {}, ...children) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  node.append(...children);
  return node;
}

async function request(path, options) {
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Could not reach the server. Check your connection and try again.");
  }
  if (response.ok) return response;
  const body = await response.json().catch(() => ({}));
  const known = typeof body.detail === "string";
  throw new Error(known ? body.detail : "Something went wrong on the server. Please try again.");
}

function render(uploading = "") {
  $("file-list").replaceChildren(
    ...files.map((name) => element("li", { text: name })),
    ...(uploading ? [element("li", { className: "busy", text: `Reading ${uploading}...` })] : []),
  );
  const started = $("messages").childElementCount > 0;
  const ready = files.length > 0 && !busy;
  $("question").disabled = files.length === 0;
  $("question").placeholder = files.length ? "Ask about your documents" : "Add a document to start";
  $("send").disabled = !ready;
  $("sample").hidden = files.length > 0;
  $("sample").disabled = busy;
  $("files").disabled = busy;
  $("suggestions").hidden = started || !files.includes(SAMPLE_NAME);
  $("welcome").hidden = started;
  $("reset").hidden = files.length === 0 || busy;
}

// Documents

async function addDocument(name, path, body) {
  busy = true;
  render(name);
  try {
    files = (await (await request(path, { method: "POST", body })).json()).files;
  } catch (error) {
    const alert = $("file-error");
    alert.textContent = [alert.textContent, error.message].filter(Boolean).join(" ");
    alert.hidden = false;
  }
  busy = false;
  render();
}

async function addFiles(list) {
  if (busy) return;
  $("file-error").textContent = "";
  $("file-error").hidden = true;
  for (const file of list) {
    if (file.size > MAX_FILE_MB * 1024 * 1024) {
      $("file-error").textContent += `${file.name}: larger than the ${MAX_FILE_MB} MB limit. `;
      $("file-error").hidden = false;
      continue;
    }
    const form = new FormData();
    form.append("file", file);
    await addDocument(file.name, "/api/documents", form);
  }
}

// Answers

const TOKENS = /(\*\*[^*]+\*\*|`[^`]+`|\[[^\]\n]+\.(?:pdf|docx|txt|md)(?:, page \d+)?\])/gi;

/** Turn one line with **bold**, `code`, and [file.pdf, page 2] citations into nodes. */
function inline(text, onCite) {
  return text.split(TOKENS).filter(Boolean).map((part) => {
    if (/^\*\*.+\*\*$/.test(part)) return element("strong", { text: part.slice(2, -2) });
    if (/^`.+`$/.test(part)) return element("code", { text: part.slice(1, -1) });
    if (/^\[.+\]$/.test(part)) {
      const button = element("button", { className: "cite", text: part.slice(1, -1) });
      button.type = "button";
      button.addEventListener("click", onCite);
      return button;
    }
    return document.createTextNode(part);
  });
}

function markdown(text, onCite) {
  const nodes = [];
  for (const line of text.split("\n")) {
    const item = line.match(/^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$/);
    if (item) {
      const tag = item[1] ? "OL" : "UL";
      if (nodes.at(-1)?.tagName !== tag) nodes.push(element(tag));
      nodes.at(-1).append(element("li", {}, ...inline(item[2], onCite)));
    } else if (line.trim()) {
      nodes.push(element("p", {}, ...inline(line.replace(/^#+\s*/, ""), onCite)));
    }
  }
  return nodes;
}

function addMessage(role, text = "") {
  const message = element("div", { className: role === "user" ? "question" : "answer" });
  if (role === "user") message.textContent = text;
  else message.append(...markdown(text, () => {}));
  $("messages").append(message);
  return message;
}

function sources(steps, searches, passages) {
  const list = passages.map(({ source, text }) =>
    element("blockquote", {}, element("cite", { text: source }), element("p", { text })));
  return element("details", {},
    element("summary", { text: `How this was answered: ${passages.length} passages read` }),
    element("p", { className: "searches", text: `Steps in the graph: ${steps.join(" → ")}` }),
    element("p", { className: "searches", text: `Searched for: ${searches.join("; ")}` }),
    ...list);
}

/** Read a response that contains one JSON object per line. */
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const lines = buffer.split("\n");
    buffer = lines.pop();
    yield* lines.map((line) => JSON.parse(line));
  }
}

async function ask(question) {
  if (busy || !question.trim()) return;
  busy = true;
  addMessage("user", question).scrollIntoView({ behavior: "smooth" });
  const message = addMessage("assistant");
  const content = element("div");
  const status = element("p", { className: "status", text: "Thinking..." });
  message.append(content, status);
  render();

  let text = "";
  const steps = [];
  const searches = [];
  const passages = new Map(); // By text, because two searches can find the same passage.
  const openSources = () => {
    const details = message.querySelector("details");
    if (!details) return;
    details.open = true;
    details.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  try {
    const response = await request("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    for await (const event of readEvents(response)) {
      if (event.type === "error") throw new Error(event.text);
      if (event.type === "text") {
        text += event.text;
        content.replaceChildren(...markdown(text, openSources));
      } else if (event.type === "step") {
        // Parallel searches count as one step.
        if (steps.at(-1) !== event.name) steps.push(event.name);
      } else if (event.type === "search") {
        searches.push(event.query);
        status.textContent = `Searching for "${event.query}"...`;
      } else if (event.type === "passages") {
        event.passages.forEach((passage) => passages.set(passage.text, passage));
        status.textContent = "Reading the passages...";
      }
    }
  } catch (error) {
    message.append(element("p", { className: "alert", text: error.message }));
  }
  status.remove();
  if (passages.size) message.append(sources(steps, searches, [...passages.values()]));
  busy = false;
  render();
}

// Events

$("files").addEventListener("change", async (event) => {
  const selected = [...event.target.files];
  event.target.value = ""; // Lets the same file be chosen again after an error.
  await addFiles(selected);
});
for (const type of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(type, (event) => {
    event.preventDefault();
    $("drop").classList.toggle("over", type === "dragover");
    if (type === "drop") addFiles([...event.dataTransfer.files]);
  });
}
$("sample").addEventListener("click", () => addDocument(SAMPLE_NAME, "/api/sample"));
$("suggestions").addEventListener("click", (event) => {
  if (event.target.matches("button")) ask(event.target.textContent);
});
$("form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (busy) return;
  const question = $("question").value;
  $("question").value = "";
  ask(question);
});
$("reset").addEventListener("click", async () => {
  if (!confirm("Delete your files and this conversation?")) return;
  try {
    await request("/api/session", { method: "DELETE" });
    files = [];
    $("messages").replaceChildren();
  } catch (error) {
    $("file-error").textContent = error.message;
    $("file-error").hidden = false;
  }
  render();
});

render();
try {
  const session = await (await request("/api/session")).json();
  files = session.files;
  session.messages.forEach(({ role, text }) => addMessage(role, text));
} catch (error) {
  $("file-error").textContent = error.message;
  $("file-error").hidden = false;
}
busy = false;
render();
