# Securita

Flags suspicious shoplifting behavior from store camera footage using pose estimation, and hands every flag to a human for review.

Securita does not decide anything. It watches a camera, turns people into skeletons, applies a small set of transparent rules, and saves a short clip for a person to look at.

## What it does / What it does not do

**Does**

- Reads a video file, webcam or RTSP stream (reconnects when RTSP drops) and estimates a 17-keypoint (COCO) skeleton per person.
- Tracks people across frames and tests their hands, torso and feet against polygon zones you draw: shelf, checkout, exit.
- Estimates whether a tracked person is holding an item taken from a shelf, by comparing a patch of the shelf before and after a reach. There is no object model: it does not know what the item is, only that the shelf changed.
- Scores a short sequence of behaviors and raises an alert worded "suspicious behavior - review".
- Saves a clip (5 s before and after, skeleton overlay, optional face blurring), stores the alert in SQLite, and optionally sends a Telegram message.
- Serves a local review panel where a reviewer plays the clip and marks it as a true or false positive.
- Deletes alerts and clips after a retention period (7 days by default), at start and then hourly while `securita run` is running.
- Measures itself: `securita eval` (event-level precision/recall on labeled clips) and `securita bench` (FPS).

**Does not**

- Recognize faces or identities. There is no face recognition and no cross-camera matching.
- Detect theft. It detects a pattern (reach to a shelf, hand to torso, leaving without visiting the checkout) that innocent customers also produce.
- Decide, accuse or act. Output is "suspicious behavior - review", never a verdict.
- Detect or classify products, bags or carried items.
- Ship any footage, labels or trained weights.

## Demo

`docs/demo.gif` is a placeholder: it will be recorded from clips staged with consenting actors (see [Evaluation](#evaluation)). No footage is committed to this repository.

## How it works

```mermaid
flowchart LR
    S["Source<br/>file / webcam / RTSP"] --> P["Pose<br/>RTMPose via rtmlib + ONNX Runtime"]
    P --> T["Tracker<br/>greedy IoU (PersonTracker)"]
    T --> Z["Zones<br/>shelf / checkout / exit polygons"]
    Z --> I["Item tracker<br/>shelf patch before / after"]
    I --> E["Event extractor<br/>per-track time series"]
    Z --> E
    I -. "holding" .-> R["Rule engine<br/>score + cooldown"]
    E --> R
    R --> A[Alert]
    A --> C["Clip<br/>skeleton overlay, optional face blur"]
    A --> D[(SQLite)]
    A --> N["Telegram<br/>optional, async"]
    D --> W["Web panel<br/>FastAPI"]
    C --> W
```

- **Pose:** RTMPose through [rtmlib](https://github.com/Tau-J/rtmlib) and ONNX Runtime (Apache-2.0). Model weights download on first use. Modes: `lightweight`, `balanced`, `performance`; devices: `cpu`, `cuda`.
- **Tracking:** an in-house greedy IoU tracker behind a `PersonTracker` interface (swappable, e.g. for ByteTrack). A track that goes unmatched for more than `rules.tracker_max_gap_s` (1.5 s of source time) is dropped; a new, unconfirmed track is dropped on its first miss. Only people with at least 5 visible keypoints are tracked; when face blurring is on, it covers everyone the pose model finds.
- **Events and rules:** all timing uses source timestamps in seconds, not frame counts. A keypoint counts as visible at score >= `kp_min_score` (0.3).
  - Concealment: a wrist enters a shelf zone, then reaches the torso (shoulder-hip area) within 3.0 s and stays 0.5 s, or the wrist disappears there.
  - Checkout visit: the person stays 3.0 s in a checkout zone.
  - Exit: the person enters an exit zone.
  - Loitering: more than 60 s in the same shelf zone.
  - A concealment only counts while the person holds an item (`rules.require_item_for_concealment`, see below).
- **Item holding:** there is no object model and no training; the check is type-agnostic. When a wrist enters a shelf zone, a square patch is placed around the entry point, sized from the person's torso height (`rules.item_patch_scale`, at least 16 px) and kept inside the shelf zone's bounding rectangle, and its baseline is the newest recent raw frame in which no detected person's box covered it. After the wrist leaves, the patch is read as soon as no detected person's box covers it, at most `rules.item_settle_s` (2.0 s by default) later, and compared with the baseline: a difference of at least `rules.item_change_threshold` is a `TAKE`, and a restored shelf is a `PUT_BACK`. A clean read below the threshold means nothing was taken: the person is not holding, so their concealment does not count. If the patch stays covered until the deadline, or there was no clear baseline, the read is ambiguous and the person counts as holding (reach-only fallback). A concealment that happens while the person's shelf read is still pending waits until the read resolves (at most `rules.item_settle_s` + 1 s, after which it counts as holding) and is then scored with its original time. Checkout clears the holding state. Putting an item back before exit prevents the exit `high` alert. Holding state expires after `rules.track_ttl_s` without the person. The skeleton label reads `#<id> holding` in orange; `rules.item_debug_overlay: true` also boxes the patches (orange when changed, gray otherwise). With `rules.item_detection: false` the feature is off and behavior is as before.
- **Scoring:** each component flag counts once: concealment +0.5, exit without checkout after concealment +0.5, loitering +0.2. Score >= 0.5 raises a `medium` alert and >= 0.9 upgrades it to `high`. There is a 10 s cooldown per track between new alerts. Exit-without-checkout only makes sense when shelf, checkout and exit are visible in the same camera.
- **Incidents:** an episode runs from a concealment until the person exits or visits the checkout; a later concealment starts a new episode (never within the cooldown of the last alert). The `high` alert raised when the person exits is an *upgrade* of that episode's alert, however long they browsed in between: it updates the same row (one incident, one panel entry, counted once by `securita eval`) and Telegram sends a second message for it.
- **Clips:** the first codec your OpenCV build can open wins: H.264 (`avc1`, `.mp4`), then VP8 (`VP80`, `.webm`), then `mp4v` (`.mp4`, which browsers often cannot play; the panel then offers a download link). H.264 is skipped for odd frame sizes. If an incident is upgraded while its clip is still recording, the clip is extended to 5 s after the exit; if the clip has already closed, a second *upgrade clip* is saved and shown on the alert page.
- **Telegram:** optional and asynchronous (bounded queue), so a slow network never stalls the pipeline. It sends the alert frame (face-blurred when `storage.blur_faces` is on).

## Quickstart

### With uv

```bash
uv sync
cp config/example.yaml config/mystore.yaml     # edit the camera source and zones
uv run securita zones --config config/mystore.yaml --camera demo   # draw zones (needs a GUI)
uv run securita run   --config config/mystore.yaml --camera demo
uv run securita web   --config config/mystore.yaml                 # http://127.0.0.1:8000
```

Commands:

| Command | Purpose |
|---|---|
| `securita run --config C --camera ID [--show] [--debug]` | Process one camera; prints a line per alert. Purges expired data first. `--debug` logs securita debug messages (such as item reads). |
| `securita web --config C` | Serve the review panel on `web.host:web.port`. |
| `securita zones --config C --camera ID [--save-frame]` | Zone editor on the camera's first frame; saves into the YAML. |
| `securita purge --config C` | Delete alerts and clips older than `storage.retention_days`. |
| `securita eval --labels DIR --config C [--camera ID]` | Evaluate on labeled videos, print a Markdown table. |
| `securita bench --video V [--modes ..] [--devices ..] [--frames N]` | Measure pose + tracking FPS. |

### With Docker

The repository ships no video. Put footage you have the right to use at `data/demo.mp4`, or add a source whose license you have checked to `config/demo_sources.yaml` and run `uv run python scripts/fetch_demo.py` (https only; prints the license; verifies `sha256` if given).

```bash
mkdir -p data clips
docker compose up --build            # Linux: HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose up --build
```

The containers run as your host user (`HOST_UID`/`HOST_GID`, default 1000; set them on Linux as shown above or in a `.env` file with `HOST_UID=1000` and `HOST_GID=1000`) so they can write to `./data` and `./clips`. Docker Desktop on Windows/macOS needs no action. If `data/demo.mp4` is missing, the `pipeline` service exits with a "Video file not found" error while the `web` panel still starts (empty). Telegram can be enabled by exporting `SECURITA_TELEGRAM_BOT_TOKEN` and `SECURITA_TELEGRAM_CHAT_ID` and setting `telegram.enabled: true` in `config/demo.yaml`.

This builds a CPU image and starts two services sharing `./data` and `./clips`: `pipeline` runs `securita run --config config/demo.yaml --camera demo` (faces blurred, set in `config/demo.yaml`), and `web` serves the panel at <http://127.0.0.1:8000>. The port is published on localhost only. The first run downloads pose model weights into a Docker volume. The zones in `config/demo.yaml` are placeholders; for real footage draw your own with `securita zones` outside the container.

## Configuration

YAML, validated at load. See [config/example.yaml](config/example.yaml) (local) and [config/demo.yaml](config/demo.yaml) (Docker).

| Key | Default | Meaning |
|---|---|---|
| `cameras[].id` / `source` | - | Camera id and its file path, webcam index or RTSP URL |
| `cameras[].zones[]` | `[]` | `name`, `kind` (`shelf`, `checkout`, `exit`), `polygon` (>= 3 `[x, y]` pixel points) |
| `rules.kp_min_score` | 0.3 | Keypoint visibility threshold |
| `rules.reach_to_torso_window_s` | 3.0 | Shelf-to-torso window |
| `rules.torso_dwell_s` | 0.5 | Wrist dwell at the torso |
| `rules.checkout_dwell_s` | 3.0 | Dwell that counts as a checkout visit |
| `rules.loitering_s` | 60.0 | Loitering threshold |
| `rules.track_ttl_s` | 5.0 | How long a lost track is kept |
| `rules.score_concealment` / `score_exit_without_checkout` / `score_loitering` | 0.5 / 0.5 / 0.2 | Component scores |
| `rules.alert_threshold` / `high_threshold` | 0.5 / 0.9 | `medium` / `high` levels |
| `rules.cooldown_s` | 10.0 | Minimum seconds between new alerts (and new episodes) per track |
| `rules.tracker_max_gap_s` | 1.5 | Seconds a track may go unmatched before it is dropped |
| `rules.item_detection` | `true` | Estimate whether a person holds an item (shelf-patch check); `false` turns the feature off |
| `rules.require_item_for_concealment` | `true` | Count a concealment only while the person holds an item |
| `rules.item_patch_scale` | 0.35 | Shelf patch side as a fraction of the person's torso height (at least 16 px) |
| `rules.item_change_threshold` | 12.0 | Mean pixel difference (0-255, after blur and mean removal) that counts as a changed shelf |
| `rules.item_settle_s` | 2.0 | Longest wait for an uncovered shelf patch; past it the read is ambiguous (counts as holding) |
| `rules.item_debug_overlay` | `false` | Draw the item patches on the annotated frames (clips, `--show`) |
| `pose.mode` / `pose.device` | `balanced` / `cpu` | Model size; `cpu` or `cuda` |
| `storage.db_path` / `clips_dir` | `data/securita.db` / `clips` | Where alerts and clips go |
| `storage.retention_days` | 7 | Automatic deletion age (alerts, their clips, and orphaned clip files) |
| `storage.purge_interval_s` | 3600 | How often `securita run` re-applies retention |
| `storage.clip_pre_s` / `clip_post_s` | 5.0 / 5.0 | Clip padding |
| `storage.blur_faces` | `false` | Blur faces (from facial keypoints, else the top quarter of the person's box) in clips and snapshots |
| `web.host` / `web.port` | `127.0.0.1` / 8000 | Panel bind address |
| `telegram.enabled` | `false` | Enable notifications |
| `telegram.bot_token` / `chat_id` | none | Or set `SECURITA_TELEGRAM_BOT_TOKEN` / `SECURITA_TELEGRAM_CHAT_ID` |

**Zone editor.** `securita zones --config C --camera ID` opens the camera's first frame. Click to add polygon points (at least 3), then press `s` (shelf), `c` (checkout) or `e` (exit) to close the polygon as that kind (Enter first is optional; keys are case-insensitive and go to the editor window, so click it if nothing happens). `u` undoes, `q` saves and quits, Esc quits without saving. The result is written back to the YAML; comments in that file are not preserved.

**Calibrating item detection.** The default `rules.item_change_threshold` (12.0) is a starting point; the right value depends on the camera, the lighting and the item size. Set `rules.item_debug_overlay: true`, run `securita run --config C --camera ID --show --debug`, and at a typical shelf first reach in without taking anything, then take a typical item and put it back. Each read is logged as `item read track=<id> spot=<n> diff=<x.x> changed=<True|False>`. Set `rules.item_change_threshold` between the diffs of the empty reaches and those of the takes. If a typical item's diff is not clearly above the empty-reach diffs, item detection will miss it; consider `rules.require_item_for_concealment: false` (rules apply to every camera in a config file, so use a separate config file for that camera).

## Evaluation

**Method.** `securita eval` runs the full pipeline (no clips, no database) on each labeled video and compares alert times with the labeled `CONCEALMENT` intervals. Only new incidents count; upgrades of an existing alert do not. A prediction matches a truth interval when it falls within the interval +/- 2 s, and each truth and prediction matches at most once. Precision or recall is 1.0 when its denominator is 0. The table also reports false alarms per hour (FA/h). Labels are one JSON file per video: `{"video": "x.mp4", "events": [{"start": 4.0, "end": 6.5, "type": "CONCEALMENT"}]}`, with `video` relative to the JSON file and `"events": []` for normal-only videos. Stage clips with consenting actors, include hard negatives (putting items in a basket, returning items, pocketing a phone), and never commit footage.

**Results.** Not measured yet: no labeled footage exists in this repository.

| video | duration_s | truths | preds | TP | FP | FN | precision | recall | FA/h |
|---|---|---|---|---|---|---|---|---|---|
| TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD | TBD |

**Item detection on/off.** To measure what holding detection changes, evaluate the same labels with two configs that differ only in `rules.item_detection`: `true` (default) and `false`, which turns the item check off so every concealment counts as before. Compare the two tables on precision, recall and FA/h. For example, copy `config/mystore.yaml` to `config/mystore-noitems.yaml`, set `rules.item_detection: false` in the copy, and run both commands in [Reproduce](#evaluation). Results are not measured yet.

**Speed.** Pose estimation plus tracking, measured by `securita bench`.

| mode | device | frames | mean_fps |
|---|---|---|---|
| lightweight | cpu | TBD | TBD |
| balanced | cpu | TBD | TBD |

**Reproduce.**

```bash
uv run securita eval  --labels path/to/labels --config config/mystore.yaml
uv run securita eval  --labels path/to/labels --config config/mystore-noitems.yaml   # rules.item_detection: false
uv run securita bench --video path/to/clip.mp4 --modes lightweight,balanced --devices cpu
```

## Limitations & ethical use

- **False alarms are expected.** A customer who pockets an item and pays at the checkout produces the same concealment pattern. Other causes: adjusting clothes, using a phone, putting an item in a bag or basket, returning an item, occlusion by shelves or other people, poor camera angles, night/IR footage, tracker identity switches. Exit-without-checkout depends on shelf, checkout and exit being visible in one camera.
- **Human review only.** An alert means "look at this clip". Never treat it as evidence, and never confront, detain or accuse anyone because of an alert. Do not wire it to any automatic action.
- **No face recognition, no identity matching.** Face blurring is off by default; set `storage.blur_faces: true` for any real deployment, especially a store with customers. When on, faces are blurred in saved clips and Telegram frames; blurring relies on the pose model finding the person (any keypoint at score >= 0.1) and can miss a face it does not detect.
- **Rules, not a learned model.** Thresholds are untuned defaults until you evaluate on your own labeled footage.
- **Holding is inferred from shelf pixels, not seen.** It needs a fixed camera and stable lighting: a moved camera or a change of light on the shelf reads as a take or a put-back. Tiny items may not change the patch enough: a clean read below `rules.item_change_threshold` counts as nothing taken, so the person is not holding and their concealment is not alerted (see Calibrating item detection under Configuration). Placing an item somewhere else reads as a take, and two people at one shelf can be mis-attributed. Ambiguous reads count as holding, so an occluded shelf can keep someone marked as holding.
- **Legal duties are yours.** In Turkey, KVKK requires a privacy notice (aydinlatma) for people being recorded; in the EU, GDPR applies similarly (lawful basis, transparency, data minimization, and a data protection impact assessment where required). Get the store owner's written consent, post visible signage, keep footage local, set the shortest retention that works (default 7 days, enforced by `securita run` at start and every `storage.purge_interval_s`, and by `securita purge`), and never commit footage, clips or databases (`data/`, `clips/` and `*.db` are git-ignored). This is not legal advice.
- **The web panel has no authentication and no CSRF protection.** It is safe only on the default `127.0.0.1`. Do not bind it to other interfaces or expose it on a network without your own authenticated reverse proxy in front. The Docker setup publishes it on `127.0.0.1` only.
- **The panel loads HTMX from a CDN** (unpkg.com), so in-place review buttons need internet access. Without it the panel degrades: lists and clips work, and feedback is still saved by a plain form post, but the browser then shows only the small result fragment (go back to continue). Vendoring HTMX locally is left to the operator.
- **Telegram sends images off the machine** (the alert frame; turn on face blurring first). Leave it disabled unless the store owner agreed.

## Roadmap

- Learned action model: a skeleton-sequence classifier (ST-GCN style) compared with the rule engine on the same labeled clips.
- Rust engine: port the live pipeline to Rust with the same ONNX models and compare speed with the Python version.
- Cross-camera tracking.

## Development

```bash
uv sync
uv run ruff check . && uv run pyright && uv run pytest -q
```

CI (`.github/workflows/ci.yml`) runs the same three commands. Tests that need model weights are skipped by default; they download ONNX weights when enabled:

```bash
SECURITA_RUN_MODEL_TESTS=1 SECURITA_TEST_IMAGE=path/to/photo_with_a_person.jpg uv run pytest -q
```

## License

Apache-2.0, see [LICENSE](LICENSE).
