# CrabCam 

CrabCam is a camera at the door that takes attendance for the CrabBots FRC team. It recognizes people who stand in front of it or walk past it. You can add anyone by uploading one clear photo while it runs. 

Everything runs on one laptop. The face models run on the CPU, attendance is saved in a SQLite file, and you control it from a web page. Nothing leaves the machine.

## Demo

https://github.com/user-attachments/assets/30528b22-3878-4de5-9ba7-b915e587f069

This is CrabCam running live on a real camera. It shows how accurately and quickly it recognizes people in front-on shots, blurry shots, and sideways shots.

## Quick start

```bash
# 1. Install uv (one time)
# Windows PowerShell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
# macOS or Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Get the code
git clone https://github.com/BiglyNing/PersonDetector.git crabcam
cd crabcam

# 3. Run it
uv run crabcam
```

The last command installs everything, downloads the face models once, and opens the browser. If the browser does not open by itself, go to <http://localhost:8000>. The first start downloads about 280 MB of models into the `models/` folder.

### No webcam?

You can run CrabCam on a video instead.

```bash
uv run python scripts/make_synthetic.py
uv run crabcam --source data/synthetic/standard.mp4
```

Then drag `data/synthetic/enroll/A.jpg` onto **Add a person** and type a name. Watch the box turn green when that face comes around in the video. Any .mp4 or .avi file works as a source.

### Other ways to run

| Command | What it does |
| --- | --- |
| `uv run crabcam --source 1` | Uses camera 1 instead of camera 0 |
| `uv run crabcam run --source clip.mp4 --headless` | Runs without the web page and prints each check-in |
| `uv run crabcam enroll --name "Ada" photo.jpg` | Adds a person from the command line |
| `uv run pytest` | Runs the tests, which take about 2 minutes |

Settings live in `config.yaml`. Start by copying `config.example.yaml`. If you set `server.host` to `0.0.0.0`, a phone on the same network can open the page and upload photos.

## Using it

**Live** is the main camera view. A box is white while CrabCam is still scanning a face. It turns amber when it has a likely name and green once the person is confirmed and checked in. A pop-up also appears for each check-in. Press **D** to show the debug overlay with the scores behind each decision.

**Add a person** is where you enroll someone. Drop in a photo and type their name. JPEG, PNG, and iPhone HEIC photos all work. If the photo has more than one face, click the right one. If the face looks like someone already enrolled, CrabCam asks whether it is another photo of that person.

**Who is this?** tells you who a photo matches. It does not record anything.

**People** lists everyone who is enrolled. You can add photos, rename people, mark them present, or delete them. Deleting a person also deletes their photos and records. You can also enroll whoever is standing alone in front of the camera.

**Attendance** shows today's list and past meetings. You can mark people present, fix mistakes, and export a CSV.

**Review** holds faces the camera could not name. You can add one of these faces to a person's photos with a click.

## How it works

```
camera -> keep only the newest frame
       -> find faces (SCRFD-10G)
       -> follow each person across frames (ByteTrack)
       -> skip faces that are too small, blurry, or turned away
       -> turn each face into a list of numbers (ArcFace R50)
       -> compare those numbers with every enrolled photo
       -> check someone in after two matching looks
```

CrabCam reads the camera in its own thread and only ever works on the newest frame. This keeps it live even when a frame takes a while to process.

Next it finds every face in the frame with a face detector called SCRFD. A tracker called ByteTrack then gives each person an ID and follows them from frame to frame. Because of this, CrabCam makes decisions about people instead of single frames.

Not every frame of a face is useful. A quality check skips faces that are too small, too blurry, or turned too far away. The faces that pass get lined up to the same size and position.

A recognition model called ArcFace turns each lined-up face into a list of 512 numbers. Two photos of the same person give lists that are close together. Photos of different people give lists that are far apart. CrabCam compares each face against every enrolled photo and scores each person by their best-matching photo.

A match only counts as a vote if its score is high enough. When more than one person is enrolled, the best person also has to beat the second-best person by a clear margin. This stops CrabCam from guessing between two people who look alike.

One vote is not enough to check someone in. CrabCam waits for two votes that agree and are at least 0.3 seconds apart. A single bad frame can never record attendance this way.

Each person gets at most one attendance row per meeting. This stays true even if they walk past many times or the app restarts.

When you upload a new photo, CrabCam adds it right away without retraining. People already in view get compared again, but they still have to pass the same two-vote rule.

If the main face models fail to load, CrabCam switches to lighter OpenCV models called YuNet and SFace. A setting in `config.yaml` also turns on extra help for people walking past sideways. This includes a second look at sharper saved frames, which can check someone in a few seconds late.

More detail is in [docs/DESIGN.md](docs/DESIGN.md) and [docs/DECISIONS.md](docs/DECISIONS.md).
