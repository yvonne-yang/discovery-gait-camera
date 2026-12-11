# Running the Kinect v2 data collection on macOS

## 1. Hardware

- Kinect v2 (Xbox One) with the **Kinect Adapter for Windows** (it has its own power supply).
- Plug it straight into a **USB 3** port on the Mac, not through a hub.

## 2. Build the Kinect driver (libfreenect2)

Install the Xcode command-line tools and Homebrew packages:

```bash
xcode-select --install
brew install cmake pkg-config libusb glfw
```

Build and install libfreenect2 into `~/freenect2`:

```bash
git clone https://github.com/OpenKinect/libfreenect2.git
cd libfreenect2 && mkdir build && cd build
cmake .. -DCMAKE_POLICY_VERSION_MINIMUM=3.5 -DENABLE_CXX11=ON \
         -DENABLE_OPENCL=OFF -DENABLE_CUDA=OFF \
         -DCMAKE_INSTALL_PREFIX=$HOME/freenect2
make -j8
make install
```

`-DCMAKE_POLICY_VERSION_MINIMUM=3.5` is needed because libfreenect2 is older
than current CMake versions.

Test the camera before going further:

```bash
./bin/Protonect cpu
```

You should see color, depth and IR windows. If this doesn't work, the Python
script won't either. Check the cable, adapter power and USB port first.

## 3. Python environment

```bash
conda env create -f kinect_mac.yml
conda activate kinect-mac
```

Then install the Python wrapper for libfreenect2 from GitHub. The PyPI release
is too old for current Python versions.

```bash
CC=/usr/bin/clang CXX=/usr/bin/clang++ \
LIBFREENECT2_INSTALL_PREFIX=$HOME/freenect2 \
  pip install git+https://github.com/r9y9/pylibfreenect2
```

`CC`/`CXX` make the build use Apple's compiler. Without them, an older
`clang` elsewhere on your `PATH` (from VMTK, for example) can get picked up
instead and fail with `invalid version number in 'MACOSX_DEPLOYMENT_TARGET=11.0'`.

**Intel Mac:** before creating the environment, edit `kinect_mac.yml` and change
`mediapipe` to `mediapipe==0.10.21`. Newer MediaPipe releases only support
Apple Silicon.

## 4. Run

```bash
python KinectDataCollect_mac.py
```

On the first run the script downloads the MediaPipe pose model, a small file
saved next to the script.

The window works like the original one: type a CSV file name, choose
**Body: Full / Upper / Lower** for the joints you want saved, then click
**Start Recording** and **Stop Recording**.

Recordings are saved in `~/kinect-data/`, whichever folder you start the
script from: the CSV as `~/kinect-data/<name>.csv` and its depth images in
`~/kinect-data/result/<name>/depth000001.tif`, ..., one per frame, numbered
from 1. Old images are never overwritten: recording `MyTrial.csv` again saves
its images to `result/MyTrial_2/`. To load a recording, see
`load_kinect_csv.py`.

**Recordings must not go in a folder synced with iCloud.** With **Desktop &
Documents** sync on, macOS may move saved files to the cloud and delete the
local copies, and writing over or reading them then means downloading each
one first, which slows recording to a crawl. The script checks this and
refuses to record into `~/Documents`, `~/Desktop` or iCloud Drive while they
sync. To save somewhere else, change `DATA_DIR` at the top of the script, or
type a full path as the file name. Recording uses about 3 MB per second, so
also make sure the disk has room.

**Left/right check (do this once):** stand facing the Kinect and raise your
right hand. The **R** label in the live view should follow that hand. If it
follows your left hand, open the script, set `FRAMES_ARE_MIRRORED = False`,
and check again.

## Differences from the Windows version

- **The skeleton comes from MediaPipe, not Microsoft's body tracker.** Hands,
  elbows, shoulders, hips, knees and ankles match up directly. Head, Neck,
  SpineShoulder, SpineMid, SpineBase, HandLeft/HandRight and the hand tips are
  estimated from nearby landmarks, so they won't sit exactly where Kinect put
  them. Compare a short recording against an old one before relying on these
  joints.
- **The CSV now has a header row** (`Time_s, Head_x, Head_y, Head_z, ...`).
  After it, the layout is the same: Time, then x, y, Z per joint, in the same
  order. x and y are whole depth-image pixels; the Kinect
  SDK gave fractions of a pixel. Z is still the depth in mm at that pixel,
  and NaN when the joint isn't clearly visible.
- **Depth TIFFs are now 16-bit millimetres.** The original converted depth to
  8 bits, which wraps around every 256 mm and loses the real distance. To get
  the old format back, set `DEPTH_TIFF_16BIT = False`.
- **One person is tracked by default.** The original handled up to six. If you
  need more, raise `NUM_POSES`.
- **There is a Lower body option.** It saves only the 9 leg and hip joints.
  It isn't faster: MediaPipe always tracks the whole body.
- **The body part setting is fixed at the start of each recording.** Before,
  ticking the box mid-recording changed the row length partway through the file.
- **Closing the window stops recording and shuts the Kinect down cleanly.**
  The original disabled the close button.

## Settings

Change these at the top of the script:

| Setting | Default | What it does |
|---|---|---|
| `MODEL` | `"full"` | `"lite"` is faster, `"heavy"` is more accurate |
| `PIPELINE` | `"cpu"` | Kinect depth processing; `"opengl"` uses less CPU but may conflict with the window on macOS |
| `VISIBILITY_THRESHOLD` | `0.5` | How sure MediaPipe must be before a joint gets a Z value |
| `NUM_POSES` | `1` | Number of people to track |
