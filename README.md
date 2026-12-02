---
title: quicker than manako?
emoji: 🤠
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: A retro arcade duel. Spot the object before the AI does.
---

# quicker than manako?

A 90s arcade quick-draw duel. You are on the left, Manako's object detectors are on the right.
A photo appears, you tap the object, the detector looks for it, and the faster correct shooter wins.

**Ground truth labelled by humans, not by the models.**
**Detectors run live on images they have never seen.**

## The duel

- 3 rounds. Each round picks one target class at random, for example `round 1. find: number plate`, and plays 8 photos of it. No photo repeats within a game.
- For each photo, `draw!` appears after a random 0.5 to 1.5 s delay, together with the photo.
- **You hit** if your tap lands inside any human-drawn box of the target. If the photo holds several instances, any of them counts. No tap within 5 s is a miss.
- **Manako hits** if any box from its detector overlaps a human-drawn box with IoU over 0.5.
- **Image winner:** a hit beats a miss. If both hit, the faster one wins. If both miss, it's a tie.
- **Round winner:** whoever won more of the 8 images. **Game winner:** whoever won more of the 3 rounds.
- The number of instances is never shown before your tap. The ground truth stays on the server until you have fired.
- After each photo, a 1 s reveal shows the human boxes (solid green), Manako's boxes (dashed pink) and both times in ms.

## How each time is measured

- **Your time** is measured in your browser. The clock starts on the animation frame that paints the photo and stops at the timestamp of your tap (`pointerdown`, so touch screens have no tap delay). Network time is not involved.
- **Manako's time** is measured on the server. It covers only the detector call, `run_model(model, image)`, timed with `time.perf_counter()`. Upload, download, JPEG decoding and queueing are excluded. The detector starts on the photo when the photo is sent to your screen. Only one detector runs at a time, so another player's game never slows yours.
- All six detectors are downloaded and run on a random-noise image at startup, so the first photo is not slower than the rest. Nothing is cached between photos and no result is precomputed.

## The detectors

| target | detector | runtime | input | classes that count |
|---|---|---|---|---|
| person | [manako/Detect-Person-winner](https://huggingface.co/manako/Detect-Person-winner) | onnxruntime | 736 × 736 | person |
| vehicle | [manako/Detect-Vehicle-winner](https://huggingface.co/manako/Detect-Vehicle-winner) | onnxruntime | 736 × 736 | car, bus, truck, motorcycle |
| number plate | [manako/Detect-number-plates-1-0-winner](https://huggingface.co/manako/Detect-number-plates-1-0-winner) | onnxruntime | 1280 × 1280 | numberplate |
| fire | [manako/Detect-fire-winner](https://huggingface.co/manako/Detect-fire-winner) | onnxruntime | 704 × 704 | fire (not smoke, not fire extinguisher) |
| road sign | [manako/Detect-road-signs-winner](https://huggingface.co/manako/Detect-road-signs-winner) | ultralytics-yolo ONNX | 704 × 704 | road sign |
| beverage | [manako/Detect-beverage-detect-winner](https://huggingface.co/manako/Detect-beverage-detect-winner) | onnxruntime | 864 × 864 | cup, can, bottle |

The runtime and classes come from each repo's model card and `main.py`. The input sizes were read from each ONNX graph. The Space calls each repo's own `main.py` (`load_model`, `run_model`), so every detector keeps its own preprocessing, thresholds and NMS.

## Images

The demo set in `images/` has 60 photos, 10 per class with 114 boxes in all. The photos were generated with an image model, so no detector was trained on them, and every box was drawn by hand. Each game draws 8 of a class's 10 photos at random.

To use another set, put the photos and `ground_truth.json` in `images/` (or point `IMAGES_DIR` at another folder):

```json
[
  {"image": "plate_001.jpg", "class": "number plate", "boxes": [[412, 530, 618, 588]]},
  {"image": "fire_004.jpg", "class": "fire", "boxes": [[80, 120, 300, 410], [520, 90, 700, 380]]}
]
```

- `class` is one of `person`, `vehicle`, `number plate`, `fire`, `road sign`, `beverage`.
- `boxes` are `[x1, y1, x2, y2]` in pixels of the original image, drawn by humans.
- Each photo has one target class. A class needs at least 8 photos to be playable, and at least 3 classes must be playable.

## Leaderboard

The leaderboard is daily and resets at 00:00 UTC. Players are ranked by images won against Manako, then by average reaction time on hits. The top 20 appear on the start screen and the end screen, one line per player name.

Space storage is not persistent, so each day is stored as `days/YYYY-MM-DD.json` in a Hugging Face dataset repo:

- `HF_TOKEN` (secret): a token with write access.
- `LEADERBOARD_REPO` (variable, optional): defaults to `manako/quicker-than-manako-leaderboard`. A private dataset repo is created if it is missing.

Without a token the leaderboard is kept in memory and is lost when the Space restarts.

## Booth mode

- Tap anywhere on the `insert coin` screen to start. Names are entered on the arcade keyboard (or a real keyboard): 3 to 12 letters or numbers, with a profanity filter.
- After 30 s with no tap, any screen goes back to `insert coin`, so the screen is always ready for the next player.
- A full game takes about 70 seconds.
- The end screen headline is "if you can't beat them, join them" for every player. The game result sits below it.
- The sound is synthesized 8-bit tones. The mute button in the top right remembers its setting.

## Files

- `app.py`: detectors, scoring, leaderboard and the Gradio page, readable top to bottom.
- `arcade.html`: the one custom component (style, markup and script), mounted with `gr.HTML(js_on_load=..., server_functions=[...])`.
- `requirements.txt`

Run locally: `pip install -r requirements.txt && python app.py`
