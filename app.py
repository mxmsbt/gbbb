"""quicker than manako? - a retro arcade duel between a human and Manako's object detectors.

Read top to bottom:
  1. the six detectors, loaded from the hub and warmed up
  2. the image set and its human ground truth
  3. usernames and the daily leaderboard (stored in a hub dataset repo)
  4. the game: four functions the browser calls (new_game, next_image, shoot, leaderboard)
  5. the gradio page: one custom HTML/JS component (arcade.html)
"""

import base64
import contextlib
import importlib.util
import io
import json
import os
import random
import re
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

HERE = Path(__file__).parent
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", HERE / "images"))
LEADERBOARD_REPO = os.environ.get("LEADERBOARD_REPO", "manako/quicker-than-manako-leaderboard")
HF_TOKEN = os.environ.get("HF_TOKEN")  # space secret with write access to LEADERBOARD_REPO

ROUNDS = 3
IMAGES_PER_ROUND = 8
CLICK_TIMEOUT_MS = 5000
IOU_HIT = 0.5


# ---------------------------------------------------------------- 1. detectors
# Every manako repo ships the same entry point in main.py: load_model(data_dir) and
# run_model(model, bgr_image) -> [[{"bbox": [x1, y1, x2, y2], "class": name, ...}]].
# Calling it keeps each repo's own preprocessing (input size, letterbox, thresholds, NMS).
#   person        Detect-Person-winner             onnxruntime, 736x736,  person
#   vehicle       Detect-Vehicle-winner            onnxruntime, 736x736,  car bus truck motorcycle
#   number plate  Detect-number-plates-1-0-winner  onnxruntime, 1280x1280, numberplate
#   fire          Detect-fire-winner               onnxruntime, 704x704,  fire smoke "fire extinguisher"
#   road sign     Detect-road-signs-winner         ultralytics-yolo onnx, 704x704, road sign
#   beverage      Detect-beverage-detect-winner    onnxruntime, 864x864,  cup can bottle
# The second value lists the detector classes that count for the target (None = all of them).
DETECTORS = {
    "person": ("manako/Detect-Person-winner", None),
    "vehicle": ("manako/Detect-Vehicle-winner", None),
    "number plate": ("manako/Detect-number-plates-1-0-winner", None),
    "fire": ("manako/Detect-fire-winner", {"fire"}),  # smoke and extinguishers are not fire
    "road sign": ("manako/Detect-road-signs-winner", None),
    "beverage": ("manako/Detect-beverage-detect-winner", None),
}


def load_detector(repo_id):
    # local_dir (not the cache) because main.py resolves its own path to find miner.py
    folder = snapshot_download(repo_id, allow_patterns=["*.py", "*.onnx"],
                               local_dir=HERE / "models" / repo_id.split("/")[1])
    spec = importlib.util.spec_from_file_location(repo_id.replace("/", "_").replace("-", "_"),
                                                  Path(folder) / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    with contextlib.redirect_stdout(io.StringIO()):  # the miners print a lot while loading
        model = module.load_model(data_dir=folder)
    return module, model


def detect(target, bgr):
    """Run the target's detector. Returns (boxes in pixels, inference ms). Only run_model is timed."""
    module, model = MODELS[target]
    start = time.perf_counter()
    detections = module.run_model(model, bgr)[0]
    ms = (time.perf_counter() - start) * 1000
    wanted = DETECTORS[target][1]
    return [d["bbox"] for d in detections if wanted is None or d["class"] in wanted], ms


print("loading detectors...")
MODELS = {target: load_detector(repo) for target, (repo, _) in DETECTORS.items()}
warmup = np.random.default_rng(0).integers(0, 255, (853, 1280, 3), dtype=np.uint8)  # noise, never a game image
for target in MODELS:
    for _ in range(3):
        _, ms = detect(target, warmup)
    print(f"  {target:13s} warm, {ms:.0f} ms")

# One detector runs at a time, so a player's time never includes another player's inference.
INFERENCE = ThreadPoolExecutor(max_workers=1)


# ---------------------------------------------------------------- 2. images + ground truth
# images/ground_truth.json: [{"image": "plate_001.jpg", "class": "number plate", "boxes": [[x1, y1, x2, y2], ...]}]
# boxes in pixels of the original image, drawn by humans. One target class per image.
GROUND_TRUTH = json.loads((IMAGES_DIR / "ground_truth.json").read_text())
BY_CLASS = {}
for item in GROUND_TRUTH:
    BY_CLASS.setdefault(item["class"], []).append(item)
PLAYABLE = [c for c in DETECTORS if len(BY_CLASS.get(c, [])) >= IMAGES_PER_ROUND]
if len(PLAYABLE) < ROUNDS:
    raise SystemExit(f"need {IMAGES_PER_ROUND}+ images for at least {ROUNDS} classes, have {PLAYABLE}")


def inside(x, y, box):
    return box[0] <= x <= box[2] and box[1] <= y <= box[3]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / union if union > 0 else 0.0


# ---------------------------------------------------------------- 3. usernames + leaderboard
NAME_RULE = re.compile(r"^[A-Za-z0-9]{3,12}$")
LEET = str.maketrans("0134578@$", "oieastbas")
BLOCKED_ANYWHERE = ("fuck", "fuk", "shit", "cunt", "bitch", "nigg", "nigr", "fagg", "whore", "slut", "rapist",
                    "nazi", "hitler", "penis", "vagina", "porn", "retard", "twat", "wank", "kike", "dildo",
                    "pussy", "jizz", "asshole", "bastard", "boner", "cumshot", "blowjob", "molest", "pedo")
BLOCKED_WHOLE = {"ass", "arse", "cock", "dick", "fag", "rape", "spic", "tits", "cum", "anal", "sex", "kkk", "hoe"}


def check_name(name):
    if not NAME_RULE.match(name):
        return "3 TO 12 LETTERS OR NUMBERS"
    plain = name.lower().translate(LEET)
    if plain in BLOCKED_WHOLE or any(word in plain for word in BLOCKED_ANYWHERE):
        return "PICK ANOTHER NAME"
    return None


class Leaderboard:
    """Today's games, one JSON file per UTC day in a hub dataset repo (space storage is wiped on restart)."""

    def __init__(self):
        self.api = HfApi(token=HF_TOKEN)
        self.lock = threading.Lock()
        self.uploads = ThreadPoolExecutor(max_workers=1)  # one writer, in order
        self.day, self.games = None, []
        if HF_TOKEN:
            self.api.create_repo(LEADERBOARD_REPO, repo_type="dataset", private=True, exist_ok=True)
        else:
            print("no HF_TOKEN: leaderboard kept in memory only")

    def _today(self):
        day = datetime.now(timezone.utc).date().isoformat()
        if day != self.day:  # midnight UTC: a fresh board
            self.day, self.games = day, []
            with contextlib.suppress(Exception):
                path = hf_hub_download(LEADERBOARD_REPO, f"days/{day}.json", repo_type="dataset", token=HF_TOKEN)
                self.games = json.loads(Path(path).read_text())
        return self.day

    def add(self, entry):
        with self.lock:
            day = self._today()
            self.games.append(entry)
            data = json.dumps(self.games).encode()
        if HF_TOKEN:
            self.uploads.submit(self.api.upload_file, path_or_fileobj=data, path_in_repo=f"days/{day}.json",
                                repo_id=LEADERBOARD_REPO, repo_type="dataset", commit_message=f"{entry['name']}")

    def top(self, n=20):
        """Best game per player: most images won against manako, then fastest average reaction."""
        with self.lock:
            self._today()
            ranked = sorted(self.games, key=lambda g: (-g["won"], g["avg_ms"] or 1e9))
        best, seen = [], set()
        for game in ranked:
            if game["name"].lower() not in seen:
                seen.add(game["name"].lower())
                best.append(game)
        return best[:n]


LEADERBOARD = Leaderboard()


# ---------------------------------------------------------------- 4. the game
GAMES = {}  # game id -> state. The ground truth never leaves the server before the shot.


def new_game(args):
    name = str(args.get("name", "")).strip().upper()
    error = check_name(name)
    if error:
        return {"error": error}
    for gid in [g for g, s in GAMES.items() if time.time() - s["started"] > 900]:  # abandoned games
        GAMES.pop(gid, None)
    targets = random.sample(PLAYABLE, ROUNDS)
    game = {"id": uuid.uuid4().hex, "name": name, "started": time.time(), "targets": targets,
            "plan": [item for t in targets for item in random.sample(BY_CLASS[t], IMAGES_PER_ROUND)],
            "results": [], "pending": None}
    GAMES[game["id"]] = game
    return {"game": game["id"], "name": name, "rounds": [
        {"target": t, "detector": DETECTORS[t][0], "url": f"https://huggingface.co/{DETECTORS[t][0]}"}
        for t in targets]}


def next_image(args):
    """Send the next photo and start manako on it at the same moment."""
    game = GAMES[args["game"]]
    item = game["plan"][len(game["results"])]
    path = IMAGES_DIR / item["image"]
    data = path.read_bytes()
    bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    game["size"] = bgr.shape[1], bgr.shape[0]
    game["pending"] = INFERENCE.submit(detect, item["class"], bgr)  # live, never cached
    mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
    return {"src": f"data:{mime};base64,{base64.b64encode(data).decode()}"}


def shoot(args):
    """The human fired (or timed out). Judge both shooters and reveal the image."""
    game = GAMES[args["game"]]
    item = game["plan"][len(game["results"])]
    boxes, manako_ms = game["pending"].result()
    w, h = game["size"]

    ms = args.get("ms")
    x, y = args.get("x"), args.get("y")
    clicked = ms is not None and x is not None and 0 <= ms <= CLICK_TIMEOUT_MS
    you_hit = clicked and any(inside(x * w, y * h, box) for box in item["boxes"])
    manako_hit = any(iou(p, t) > IOU_HIT for p in boxes for t in item["boxes"])
    if you_hit and manako_hit:
        winner = "you" if ms < manako_ms else "manako" if manako_ms < ms else "draw"
    else:
        winner = "you" if you_hit else "manako" if manako_hit else "draw"
    game["results"].append({"you_hit": you_hit, "you_ms": ms if clicked else None,
                            "manako_hit": manako_hit, "manako_ms": manako_ms, "winner": winner})

    scale = lambda b: [b[0] / w, b[1] / h, b[2] / w, b[3] / h]  # the browser draws in 0..1
    reply = {"winner": winner, "you_hit": you_hit, "you_ms": round(ms) if clicked else None,
             "manako_hit": manako_hit, "manako_ms": round(manako_ms),
             "truth": [scale(b) for b in item["boxes"]], "manako": [scale(b) for b in boxes]}

    done = len(game["results"])
    if done % IMAGES_PER_ROUND == 0:
        reply["round"] = summarize(game["results"][-IMAGES_PER_ROUND:])
    if done == ROUNDS * IMAGES_PER_ROUND:
        reply["game"] = finish(game)
    return reply


def summarize(results):
    def side(prefix):
        hits = [r[f"{prefix}_ms"] for r in results if r[f"{prefix}_hit"]]
        return {"won": sum(r["winner"] == prefix for r in results), "found": len(hits),
                "avg_ms": round(sum(hits) / len(hits)) if hits else None}

    you, manako = side("you"), side("manako")
    manako["avg_ms"] = round(sum(r["manako_ms"] for r in results) / len(results))  # every image ran
    winner = "you" if you["won"] > manako["won"] else "manako" if manako["won"] > you["won"] else "draw"
    return {"winner": winner, "you": you, "manako": manako, "of": len(results)}


def finish(game):
    GAMES.pop(game["id"], None)
    rounds = [summarize(game["results"][i:i + IMAGES_PER_ROUND])
              for i in range(0, len(game["results"]), IMAGES_PER_ROUND)]
    you_rounds = sum(r["winner"] == "you" for r in rounds)
    manako_rounds = sum(r["winner"] == "manako" for r in rounds)
    total = summarize(game["results"])
    entry = {"name": game["name"], "won": total["you"]["won"], "avg_ms": total["you"]["avg_ms"],
             "rounds": you_rounds, "at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    LEADERBOARD.add(entry)
    winner = "you" if you_rounds > manako_rounds else "manako" if manako_rounds > you_rounds else "draw"
    return {"winner": winner, "you_rounds": you_rounds, "manako_rounds": manako_rounds,
            "won": entry["won"], "avg_ms": entry["avg_ms"], "leaderboard": LEADERBOARD.top()}


def leaderboard(_args=None):
    return {"top": LEADERBOARD.top()}


# ---------------------------------------------------------------- 5. the page
page = (HERE / "arcade.html").read_text()
script = re.search(r"<script>(.*)</script>", page, re.S)
FONT = '<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Press+Start+2P&display=swap">'
CSS = "footer { display: none !important; }"

with gr.Blocks(title="quicker than manako?") as demo:
    gr.HTML(page.replace(script.group(0), ""), js_on_load=script.group(1), apply_default_css=False,
            server_functions=[new_game, next_image, shoot, leaderboard])

if __name__ == "__main__":
    demo.launch(head=FONT, css=CSS)
