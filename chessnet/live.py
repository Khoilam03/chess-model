"""Watch games in progress.

    python -m chessnet.live          then open http://localhost:8765

Training workers and rating matches write the games they are playing to
runs/live/*.json about once a second (see LiveWriter). This serves a page that
redraws those boards every second. It listens on this computer only.
"""
import argparse
import glob
import http.server
import json
import os
import time

LIVE_DIR = os.path.join("runs", "live")


class LiveWriter:
    """Writes a snapshot of games in progress, at most once per `every` seconds."""

    def __init__(self, name, every=1.0):
        os.makedirs(LIVE_DIR, exist_ok=True)
        self.path = os.path.join(LIVE_DIR, f"{name}.json")
        self.every = every
        self.last = 0.0

    def update(self, make_games, force=False):
        now = time.time()
        if not force and now - self.last < self.every:
            return
        self.last = now
        try:
            tmp = self.path + ".tmp"
            with open(tmp, "w") as f:
                json.dump({"time": now, "games": make_games()}, f)
            os.replace(tmp, self.path)
        except OSError:  # the viewer reading the file at the same moment is harmless
            pass

    def close(self):
        try:
            os.remove(self.path)
        except OSError:
            pass


def game_snapshot(board, white, black, eval_white=None, label="", white_rating=None, black_rating=None):
    last = board.peek().uci() if board.move_stack else None
    return {"fen": board.fen(), "last": last, "ply": board.ply(), "white": white, "black": black,
            "white_rating": white_rating, "black_rating": black_rating,
            "eval_white": None if eval_white is None else round(float(eval_white), 3), "label": label}


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>khoifriend live</title>
<style>
:root{--bg:#1d1813;--panel:#27211b;--line:#3d342b;--ink:#f3ece2;--mute:#b9ab98;--light:#ecd8b4;--dark:#a26f47;--hi:#f2c94c;--white:#fbf7f0;--black:#14110e}
*{box-sizing:border-box;min-width:0}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 "Segoe UI",system-ui,sans-serif;padding:20px max(3vw,16px)}
h1{font-size:30px;line-height:1.1;margin:0 0 4px}
#status{color:var(--mute);margin:0 0 18px}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:18px}
.g{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:10px}
.p{display:flex;gap:8px;align-items:center;font-weight:600;font-size:14px;margin:4px 0}
.p i{width:12px;height:12px;border-radius:50%;border:1px solid var(--mute);flex:none}
.p i.w{background:var(--white)}.p i.b{background:var(--black)}
.p .rt{margin-left:auto;background:var(--hi);color:var(--black);border-radius:5px;padding:0 6px;font-size:13px;font-weight:800;white-space:nowrap}
.bd{display:grid;grid-template-columns:repeat(8,minmax(0,1fr));grid-template-rows:repeat(8,minmax(0,1fr));aspect-ratio:1;border:4px solid #3a2a1c;border-radius:4px}
.s{position:relative;display:grid;place-items:center;aspect-ratio:1;overflow:hidden}
.s.l{background:var(--light)}.s.d{background:var(--dark)}
.s.m::after{content:"";position:absolute;inset:0;background:var(--hi);opacity:.42}
.pc{position:relative;z-index:1;font-size:clamp(20px,3.2vw,30px);line-height:1;font-variant-emoji:text}
.pc.w{color:var(--white);-webkit-text-stroke:1.2px var(--black)}.pc.b{color:var(--black)}
.meta{display:flex;justify-content:space-between;color:var(--mute);font-size:13px;margin-top:6px;font-variant-numeric:tabular-nums}
.empty{color:var(--mute);padding:40px 0}
</style></head><body>
<h1>khoifriend: games in progress</h1>
<p id="status">Connecting...</p>
<div id="grid"></div>
<script>
{
const G = {k:"♚",q:"♛",r:"♜",b:"♝",n:"♞",p:"♟"};
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));
const idx = sq => (8 - +sq[1]) * 8 + (sq.charCodeAt(0) - 97);
function board(fen, last) {
  const cells = [];
  for (const ch of fen.split(" ")[0].replace(/\//g, "")) {
    if (/\d/.test(ch)) for (let k = 0; k < +ch; k++) cells.push(null); else cells.push(ch);
  }
  const hl = last ? new Set([idx(last.slice(0, 2)), idx(last.slice(2, 4))]) : new Set();
  return cells.map((p, i) => {
    const cls = ((Math.floor(i / 8) + i % 8) % 2 ? "d" : "l") + (hl.has(i) ? " m" : "");
    const pc = p ? `<span class="pc ${p === p.toUpperCase() ? "w" : "b"}">${G[p.toLowerCase()]}︎</span>` : "";
    return `<div class="s ${cls}">${pc}</div>`;
  }).join("");
}
function player(name, rating, dot) {
  return `<div class="p"><i class="${dot}"></i><span>${esc(name)}</span>${rating ? `<span class="rt">${esc(rating)}</span>` : ""}</div>`;
}
async function tick() {
  try {
    const r = await fetch("/state", {cache: "no-store"});
    const games = await r.json();
    document.getElementById("status").textContent = games.length
      ? `${games.length} games shown, updating every second. Highlighted squares are the last move.`
      : "No games in progress. Start training or a rating match, and boards appear here.";
    document.getElementById("grid").innerHTML = games.length ? games.map(g => `<div class="g">
        ${player(g.black, g.black_rating, "b")}
        <div class="bd">${board(g.fen, g.last)}</div>
        ${player(g.white, g.white_rating, "w")}
        <div class="meta"><span>${esc(g.label)}</span><span>move ${Math.floor(g.ply / 2) + 1}${g.eval_white == null ? "" : `, eval ${g.eval_white >= 0 ? "+" : ""}${g.eval_white.toFixed(2)}`}</span></div>
      </div>`).join("") : "";
  } catch (e) {
    document.getElementById("status").textContent = "Lost contact with the live server; retrying...";
  }
}
tick();
setInterval(tick, 1000);
}
</script></body></html>"""


class Handler(http.server.BaseHTTPRequestHandler):
    max_games = 12

    def do_GET(self):
        if self.path == "/state":
            games = []
            for path in sorted(glob.glob(os.path.join(LIVE_DIR, "*.json"))):
                try:
                    with open(path) as f:
                        snap = json.load(f)
                except (OSError, ValueError):
                    continue
                if time.time() - snap.get("time", 0) < 30:  # ignore files left by stopped runs
                    games += snap["games"]
            body = json.dumps(games[: self.max_games]).encode()
            ctype = "application/json"
        elif self.path in ("/", "/index.html"):
            body, ctype = PAGE.encode(), "text/html; charset=utf-8"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--max-games", type=int, default=12, help="boards shown at once")
    args = ap.parse_args()
    Handler.max_games = args.max_games
    server = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"live view at http://localhost:{args.port}  (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
