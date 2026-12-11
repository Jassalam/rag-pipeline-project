"use strict";

const $ = (id) => document.getElementById(id);
const thread = $("thread");
const form = $("ask-form");
const input = $("question");
const button = $("ask-button");
const turns = []; // { data, replyEl }
let thresholds = null;

const REFUSAL_TEXT = {
  low_similarity: "No approved article matches this question closely enough.",
  low_term_coverage: "The closest article doesn't cover the specifics of this question.",
  no_safe_evidence: "No usable evidence was found for this question.",
  generator_declined: "The evidence found doesn't answer this question.",
  empty_question: "Type a question first.",
  unsafe_question: "This looks like an attempt to change the assistant's instructions, so it wasn't processed.",
  secret_leak: "An answer was generated but contained protected information, so it isn't shown.",
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text; // never innerHTML for server text
  return node;
}

function statusLine(data) {
  if (data.status === "answered") return "Answered from approved articles";
  if (data.status === "blocked") return "Not processed";
  if (data.status === "rejected") return "Answer withheld";
  return "No answer";
}

function refusalText(data) {
  if (data.status === "rejected" && data.reason && data.reason.includes("citation")) {
    return "An answer was generated but cited sources that weren't in the evidence, so it isn't shown.";
  }
  return REFUSAL_TEXT[data.reason] || "The assistant couldn't answer this question.";
}

// Split "text [doc-id]" into text nodes and citation buttons.
function renderAnswer(container, answer, turnIndex) {
  for (const paragraph of answer.split(/\n\n+/)) {
    const p = el("p");
    const pattern = /\[([^\[\]\n]{1,80})\]/g;
    let last = 0;
    let match;
    while ((match = pattern.exec(paragraph)) !== null) {
      p.append(document.createTextNode(paragraph.slice(last, match.index)));
      for (const id of match[1].split(",").map((s) => s.trim()).filter(Boolean)) {
        const cite = el("button", "cite", id);
        cite.type = "button";
        cite.setAttribute("aria-label", `Show evidence from ${id}`);
        cite.addEventListener("click", (event) => {
          event.stopPropagation();
          selectTurn(turnIndex, id);
        });
        p.append(cite);
      }
      last = pattern.lastIndex;
    }
    p.append(document.createTextNode(paragraph.slice(last)));
    container.append(p);
  }
}

function meter(score, threshold) {
  const wrap = el("div", "meter");
  const track = el("div", "meter-track");
  const fill = el("div", "meter-fill" + (score >= threshold ? " above" : ""));
  fill.style.width = `${Math.max(0, Math.min(1, score)) * 100}%`;
  const mark = el("div", "meter-mark");
  mark.style.left = `calc(${threshold * 100}% - 1px)`;
  track.append(fill, mark);
  track.setAttribute("role", "img");
  track.setAttribute("aria-label", `Match ${score.toFixed(3)}, answer threshold ${threshold}`);
  wrap.append(track, el("span", "meter-value", score.toFixed(3)));
  return wrap;
}

function check(label, value, needed, pass) {
  const li = el("li", "check " + (pass ? "pass" : "fail"));
  li.append(el("span", "", `${label}: ${value} (needs ${needed})`));
  li.append(el("span", "verdict", pass ? "Passed" : "Not met"));
  return li;
}

function renderEvidence(data, focusDocId) {
  const checks = $("checks");
  const list = $("evidence-list");
  checks.replaceChildren();
  list.replaceChildren();
  $("evidence-intro").textContent = `For: “${data.question}”`;

  const events = data.safety_events.filter((e) => e.startsWith("dropped_injection_chunk:"));
  if (events.length) {
    const note = el("p", "safety");
    const ids = events.map((e) => e.split(":")[1]).join(", ");
    note.textContent = `Removed before answering because it contains instructions aimed at the assistant: ${ids}.`;
    checks.append(note);
  }

  if (data.top_score !== null) {
    const t = data.thresholds;
    const ul = el("ul", "checks");
    ul.append(check("Best match", data.top_score.toFixed(3), t.min_score, data.top_score >= t.min_score));
    if (data.term_coverage !== null) {
      const pct = (v) => `${Math.round(v * 100)}%`;
      ul.append(check("Question words found in one article", pct(data.term_coverage),
        pct(t.min_term_coverage), data.term_coverage >= t.min_term_coverage));
    }
    checks.append(ul);
    const legend = el("p", "meter-legend");
    legend.append(el("i"), document.createTextNode(`Amber mark: the ${t.min_score} match needed to answer`));
    checks.append(legend);
  }

  if (!data.evidence.length) {
    list.append(el("li", "evidence-intro", "No passages were searched for this question."));
    return;
  }

  let flashTarget = null;
  for (const item of data.evidence) {
    const li = el("li", "chunk" + (item.used ? "" : " unused"));
    const head = el("div", "chunk-head");
    const titleBox = el("div");
    titleBox.append(el("div", "chunk-title", item.title), el("div", "chunk-id", item.chunk_id));
    head.append(titleBox, el("span", "used-label", item.used ? "Used in answer" : "Not used"));
    li.append(head, meter(item.score, data.thresholds.min_score), el("p", "chunk-text", item.text));
    list.append(li);
    if (focusDocId && !flashTarget && item.document_id === focusDocId) flashTarget = li;
  }
  if (flashTarget) {
    flashTarget.classList.remove("is-flash");
    void flashTarget.offsetWidth; // restart the animation
    flashTarget.classList.add("is-flash");
    flashTarget.scrollIntoView({ block: "nearest", behavior: "smooth" });
  }
}

function selectTurn(index, focusDocId) {
  turns.forEach((t, i) => t.replyEl.classList.toggle("is-selected", i === index));
  renderEvidence(turns[index].data, focusDocId);
}

function addTurn(question) {
  $("empty")?.remove();
  const turn = el("div", "turn");
  turn.append(el("div", "question", question));
  const reply = el("div", "reply pending");
  reply.append(el("p", "status", "Searching approved articles…"));
  turn.append(reply);
  thread.append(turn);
  turn.scrollIntoView({ block: "end", behavior: "smooth" });
  return reply;
}

function fillReply(reply, data, index) {
  const answered = data.status === "answered";
  reply.className = "reply " + (answered ? "answered" : "refused");
  reply.replaceChildren(el("p", "status", statusLine(data)));
  if (answered) {
    const body = el("div", "answer-text");
    renderAnswer(body, data.answer, index);
    reply.append(body);
  } else {
    reply.append(el("p", "answer-text", refusalText(data)));
    if (data.status !== "blocked") {
      reply.append(el("p", "hint", "Check the article directly or ask a teammate. A missing answer doesn't mean no policy exists."));
    }
  }
  reply.tabIndex = 0;
  reply.setAttribute("aria-label", "Show the evidence for this answer");
  reply.addEventListener("click", () => selectTurn(index));
  reply.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && e.target === reply) selectTurn(index);
  });
}

async function ask(question) {
  button.disabled = true;
  const reply = addTurn(question);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await response.json();
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "Questions must be 1–1000 characters.";
      throw new Error(detail);
    }
    const index = turns.push({ data, replyEl: reply }) - 1;
    fillReply(reply, data, index);
    selectTurn(index);
  } catch (error) {
    reply.className = "reply refused";
    reply.replaceChildren(el("p", "status", "Couldn't get an answer"),
      el("p", "hint", error.message || "The server didn't respond. Check that it's running, then try again."));
  } finally {
    button.disabled = false;
    input.focus();
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || button.disabled) return;
  input.value = "";
  ask(question);
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

document.querySelectorAll(".example").forEach((example) => {
  example.addEventListener("click", () => ask(example.textContent));
});

fetch("/api/health")
  .then((r) => r.json())
  .then((health) => {
    thresholds = health.thresholds;
    $("mode").textContent = health.mode === "extractive"
      ? "Answers quote the articles directly (no language model connected)."
      : `Answers are written by ${health.mode.replace("llm:", "")} from the articles.`;
    $("sources-summary").textContent = `Approved articles (${health.sources.length})`;
    $("sources-list").replaceChildren(...health.sources.map((s) => {
      const li = el("li");
      li.append(el("div", "", s.title), el("code", "", s.document_id));
      return li;
    }));
  })
  .catch(() => {
    $("mode").textContent = "Couldn't reach the server. Check that it's running.";
  });
