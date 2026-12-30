const GLYPHS = { k: "\u265A", q: "\u265B", r: "\u265C", b: "\u265D", n: "\u265E", p: "\u265F" };
const SOURCES = { book: "book", rl: "RL", you: "you" };
const $ = id => document.getElementById(id);
let state = null, selected = null, busy = false, rated = null;
let pollTimer = null, shownLog = "";

async function api(path, data) {
  const res = await fetch(path, data && {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
  const json = await res.json();
  if (!res.ok) throw new Error(json.error);
  return json;
}

function row(values) {
  const tr = document.createElement("tr");
  for (const value of values) tr.insertCell().append(value);
  return tr;
}

/* ---------- board ---------- */

function pieces(fen) {
  const map = {};
  fen.split(" ")[0].split("/").forEach((rank, r) => {
    let file = 0;
    for (const ch of rank) {
      if (ch >= "1" && ch <= "8") file += Number(ch);
      else map["abcdefgh"[file++] + (8 - r)] = ch;
    }
  });
  return map;
}

function drawBoard() {
  const map = pieces(state.fen), flip = state.human === "black";
  const squares = [];
  for (let r = 0; r < 8; r++) {
    for (let f = 0; f < 8; f++) {
      const file = flip ? 7 - f : f, rank = flip ? r + 1 : 8 - r;
      const name = "abcdefgh"[file] + rank, piece = map[name];
      const el = document.createElement("button");
      el.className = "sq " + ((file + rank) % 2 ? "dark" : "light");
      el.setAttribute("aria-label", name + (piece ? " " + piece : ""));
      if (state.last && (state.last.startsWith(name) || state.last.slice(2, 4) === name)) el.classList.add("last");
      if (selected === name) el.classList.add("selected");
      if (selected && state.legal.some(m => m.startsWith(selected + name))) el.classList.add("target");
      if (piece) {
        const span = document.createElement("span");
        span.className = piece === piece.toUpperCase() ? "w" : "b";
        span.textContent = GLYPHS[piece.toLowerCase()] + "\uFE0E";
        el.append(span);
      }
      el.onclick = () => click(name);
      squares.push(el);
    }
  }
  $("board").replaceChildren(...squares);
}

/* ---------- dashboard: current game ---------- */

// No scrolling: drop the oldest rows until the newest ones fit in the card.
function trimMoves() {
  const box = $("moves"), body = $("moveRows");
  while (body.rows.length > 1 && box.scrollHeight > box.clientHeight) body.deleteRow(0);
}

function moveCell(i) {
  const cell = document.createElement("span");
  if (i < state.history.length) {
    const source = document.createElement("small");
    source.textContent = SOURCES[state.sources[i]];
    cell.append(state.history[i], source);
  }
  return cell;
}

function drawGame() {
  const mine = state.turn === state.human;
  $("gameNumber").textContent = `#${state.id}`;
  $("trained").textContent = `bot trained on ${state.trained} games`;
  $("status").textContent = state.result ||
    (mine ? "Your move" : "Bot is thinking...") + (state.check ? " (check)" : "");
  document.querySelectorAll("[data-color]").forEach(
    b => b.classList.toggle("active", b.dataset.color === state.human));

  const names = side => state.human === "none" ? `${side} (bot)`
    : `${side} (${state.human === side.toLowerCase() ? "you" : "bot"})`;
  $("whiteName").textContent = names("White");
  $("blackName").textContent = names("Black");

  const rows = [];
  for (let i = 0; i < state.history.length; i += 2) rows.push(row([i / 2 + 1, moveCell(i), moveCell(i + 1)]));
  $("moveRows").replaceChildren(...rows);
  trimMoves();
  $("source").textContent = `${state.history.length} plies, ${state.book} book`;
}

function drawRating() {
  // Keep the last rating on screen as more moves are played.
  if (state.rating) rated = { ...state.rating, id: state.id, move: Math.ceil(state.history.length / 2) };
  const r = rated && rated.id === state.id ? rated : null;
  $("whiteElo").textContent = r ? r.white : "–";
  $("blackElo").textContent = r ? r.black : "–";
  $("rating").textContent = r
    ? `Rated at move ${r.move}. A rough guess, typically off by ${r.error}.`
    : "Shown when the game ends, or press Rate this game.";
}

function render() {
  drawBoard();
  drawGame();
  drawRating();
}

/* ---------- playing ---------- */

async function click(name) {
  if (busy || state.result || state.turn !== state.human) return;
  const options = selected ? state.legal.filter(m => m.startsWith(selected + name)) : [];
  if (!options.length) {
    selected = state.legal.some(m => m.startsWith(name)) ? name : null;
    return drawBoard();
  }
  const move = options.length > 1 ? selected + name + $("promo").value : options[0];
  selected = null;
  busy = true;
  try {
    state = await api("/api/move", { move, id: state.id });
    render();
  } catch (e) {
    $("status").textContent = e.message;
  }
  busy = false;
  botTurns(state.id);
}

// Lets the bot move until it is the human's turn, or the game ends or is replaced.
async function botTurns(id) {
  while (state.id === id && !state.result && state.turn !== state.human) {
    await new Promise(done => setTimeout(done, state.human === "none" ? 600 : 250));
    if (state.id !== id) return;
    try {
      const next = await api("/api/engine-move", { id });
      if (state.id !== id) return;
      state = next;
      render();
    } catch (e) {
      if (state.id === id) $("status").textContent = e.message;
      return;
    }
  }
}

async function start(color) {
  selected = null;
  busy = false;
  state = await api("/api/new", { color });
  render();
  botTurns(state.id);
}

async function rateGame() {
  const id = state.id;
  try {
    const next = await api("/api/rate", { id });
    if (state.id !== id || !next.rating) return;
    // More moves may have arrived while this was in flight, so record the move it rated.
    rated = { ...next.rating, id, move: Math.ceil(next.history.length / 2) };
    drawRating();
  } catch (e) {
    $("rating").textContent = e.message;
  }
}

/* ---------- dashboard: training ---------- */

function svg(tag, attrs, text) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [key, value] of Object.entries(attrs)) el.setAttribute(key, value);
  if (text !== undefined) el.textContent = text;
  return el;
}

function drawEloLog(log) {
  $("ratings").replaceChildren(...log.slice(-3).reverse().map(e => row([e.game, e.elo])));
  $("latestElo").textContent = log.length ? `latest bot Elo ${log.at(-1).elo}` : "";
  const chart = $("chart"), w = chart.clientWidth, h = chart.clientHeight;
  chart.replaceChildren();
  if (!log.length) {
    chart.append(svg("text", { x: w / 2, y: h / 2, "text-anchor": "middle" }, "No rated training games yet"));
    return;
  }
  const left = 40, top = 8, bottom = h - 20, right = w - 6;
  const max = Math.max(...log.map(e => e.elo)) * 1.1 || 1;
  const x = i => log.length === 1 ? (left + right) / 2 : left + i * (right - left) / (log.length - 1);
  const y = elo => bottom - elo / max * (bottom - top);
  for (const value of [0, max / 2, max]) {
    chart.append(svg("line", { x1: left, x2: right, y1: y(value), y2: y(value), stroke: "#34342f" }),
                 svg("text", { x: left - 6, y: y(value) + 4, "text-anchor": "end" }, Math.round(value)));
  }
  const dot = svg("circle", { r: 4, fill: "#3987e5", visibility: "hidden" });
  const tip = svg("text", { x: right, y: top + 10, "text-anchor": "end" });
  chart.append(
    svg("text", { x: left, y: h - 4 }, `game ${log[0].game}`),
    svg("text", { x: right, y: h - 4, "text-anchor": "end" }, `game ${log.at(-1).game}`),
    svg("polyline", { points: log.map((e, i) => `${x(i)},${y(e.elo)}`).join(" "),
                      fill: "none", stroke: "#3987e5", "stroke-width": 2 }),
    dot, tip);
  const show = i => {
    dot.setAttribute("cx", x(i));
    dot.setAttribute("cy", y(log[i].elo));
    dot.setAttribute("visibility", "visible");
    tip.textContent = `game ${log[i].game}: ${log[i].elo}`;
  };
  if (log.length === 1) show(0);
  chart.onmousemove = event => {
    const at = (event.offsetX - left) / (right - left) * (log.length - 1);
    show(Math.max(0, Math.min(log.length - 1, Math.round(at))));
  };
}

// Refreshes the training card, and keeps polling while training runs.
async function pollTraining() {
  clearTimeout(pollTimer);
  try {
    const t = await api("/api/train");
    $("train").disabled = t.running;
    $("stop").disabled = !t.running;
    $("trainStatus").textContent = t.error ? `Training failed: ${t.error}`
      : t.running ? `Training: game ${t.done} of ${t.total} done`
      : t.total ? `Finished ${t.done} games. Start a new game to play the updated bot.` : "";
    $("eloNote").textContent = t.elo_error === null
      ? "Train the Elo model first: python main.py elo-data, then python main.py elo-train."
      : `The estimator is off by about ${t.elo_error} Elo on human games.`;
    const next = JSON.stringify(t.log);
    if (next !== shownLog) {
      shownLog = next;
      drawEloLog(t.log);
    }
    if (t.running) pollTimer = setTimeout(pollTraining, 2000);
  } catch (e) {
    $("trainStatus").textContent = "Cannot reach the server.";
    pollTimer = setTimeout(pollTraining, 5000);
  }
}

async function trainingAction(path, data) {
  try {
    await api(path, data);
    await pollTraining();
  } catch (e) {
    $("trainStatus").textContent = e.message;
  }
}

$("train").onclick = () => trainingAction("/api/train", { games: Number($("games").value) });
$("stop").onclick = () => {
  $("stop").disabled = true;
  trainingAction("/api/train/stop", {});
};
$("rate").onclick = rateGame;
document.querySelectorAll("[data-color]").forEach(b => b.onclick = () => start(b.dataset.color));
addEventListener("resize", () => { if (state) drawGame(); shownLog = ""; pollTraining(); });
pollTraining();
start("white");
