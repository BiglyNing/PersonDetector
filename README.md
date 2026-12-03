# CrabCam

CrabCam is a camera at the door that takes attendance for the CrabBots FRC team. It recognizes people who stand in front of it or walk past it. You can add anyone by uploading one clear photo while it runs.

Everything runs on one laptop. The face models run on the CPU, attendance is saved in a SQLite file, and you control it from a web page. Nothing leaves the machine.

## Demo

https://github.com/user-attachments/assets/30528b22-3878-4de5-9ba7-b915e587f069

This is CrabCam running live on a real camera. It shows how accurately and quickly it recognizes people in front-on shots, blurry shots, and sideways shots.

## How it works

```
webcam (1080p, 30 fps, MJPG)
  -> 1. keep only the newest frame
  -> 2. find faces and landmarks            SCRFD-10G
  -> 3. follow each face across frames      ByteTrack
  -> 4. line up each face to 112 x 112      similarity transform
  -> 5. skip small, blurry, or unsure faces quality gate
  -> 6. turn each face into 512 numbers     ArcFace ResNet-50
  -> 7. compare with every enrolled photo   cosine similarity
  -> 8. vote only for clear winners
  -> 9. check in after two matching votes
```

### 1. Frame capture and compression

- The webcam records 1920 × 1080 frames at 30 fps.
- The camera sends each frame compressed as MJPG, which lets it keep up 30 fps at full resolution.
- A separate camera thread grabs the newest frame and drops any frames that have backed up. This keeps CrabCam live even when one frame takes a while to process.

### 2. Face detection

- Each frame is decoded into a NumPy array of shape 1080 × 1920 × 3 (height, width, color channels).
- SCRFD-10G (Sample and Computation Redistribution for Efficient Face Detection) is a convolutional neural network (CNN) that draws a box around every face in the frame.
- Each face gets a confidence score from 0 to 1 and 5 landmarks: the pixel positions of the two eyes, the tip of the nose, and the two corners of the mouth.
- SCRFD is one of the best detectors for small faces, and its landmarks are needed for alignment in step 4.

### 3. Face tracking

- ByteTrack gives each face an ID and follows it from frame to frame. This lets CrabCam make decisions about people instead of single frames.
- A Kalman filter predicts where each face box will be in the next frame.
- The Hungarian algorithm then matches the new boxes to the predicted ones. Each match is scored by IoU (intersection over union), which measures how much two boxes overlap.
- ByteTrack is not a neural network. It is the prediction and matching described above.
- ByteTrack also keeps low-confidence boxes instead of throwing them away. This makes it good at tracking faces that are blurry from motion.

### 4. Alignment

- Faces in a frame are tilted and come in different sizes.
- Alignment uses the 5 landmarks to rotate, scale, and shift each face so the eyes, nose, and mouth always land in the same spots.
- The result is a 112 × 112 crop of just the face in a standard position, so any two faces can be compared fairly.
- No model is used here. It is a geometric similarity transform.

### 5. Quality gate

A face is skipped if:

- it is too small (under 36 pixels wide)
- it is too blurry. Blur is measured with the variance of the Laplacian, a 3 × 3 filter that responds to sharp edges. A low variance means few sharp edges, so the face is blurry.
- the detector's confidence is under 0.5

### 6. Face embedding

- ArcFace ResNet-50, a CNN, takes each 112 × 112 face and outputs a 512-dimension vector, a kind of fingerprint for the face.
- ArcFace is the loss function the network was trained with. It trains the network to keep photos of the same person close together and different people far apart, which makes it especially good at telling faces apart.
- Every embedding is scaled to unit length, so the dot product of two embeddings is their cosine similarity.
- ResNet-50 is a widely used network that balances speed and accuracy.

### 7. Comparing faces

- Every enrolled photo goes through the same steps to get its own embedding.
- Together these embeddings form the gallery, an n × 512 matrix with one row per enrolled photo.
- CrabCam computes the cosine similarity between the live face and every photo in the gallery. Scores range from -1 to 1 and measure how closely two faces point in the same direction in 512-dimension space.
- Each person keeps their single best score across all of their photos.

### 8. Only name clear winners

A frame casts a vote for a person only if:

- their best score is above 0.4, and
- when more than one person is enrolled, they beat the second-best person by at least 0.08.

This stops CrabCam from guessing between two people who look alike.

### 9. Double check (rule R2)

- CrabCam checks someone in only after two votes for the same person on the same tracked face, at least 0.3 seconds apart, with no vote for anyone else in between. A single bad frame can never record attendance.
- Two other rules are built but not used, because R2 was more accurate in testing:
  - **R1** checks someone in from one very sharp frame with a good score.
  - **R3** averages the embeddings of 3 or more good frames into one pooled vector and votes once on that.

### Adding a person

- An uploaded photo goes through the same detection, alignment, and embedding steps as a live face.
- No training is needed. The new embedding is added to the gallery and can be matched right away.
- CrabCam checks for duplicates. If the new face scores 0.45 or higher against someone already enrolled, it asks whether this is another photo of that person.

More detail is in [docs/DESIGN.md](docs/DESIGN.md) and [docs/DECISIONS.md](docs/DECISIONS.md).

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

**Review** holds faces the camera could not name. You can add one of these faces to
