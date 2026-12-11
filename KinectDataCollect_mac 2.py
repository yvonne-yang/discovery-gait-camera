#!/usr/bin/env python3
"""
Kinect v2 skeleton data collection for macOS.

Port of KinectDataCollect_v2_1.py (Windows / pykinect2 / Kinect SDK 2.0).

What changed and why
--------------------
* Camera access: pykinect2 only works with Microsoft's Windows SDK, so the
  Kinect is read with libfreenect2 through pylibfreenect2.
* Skeleton tracking: Microsoft's body tracker has no macOS version. MediaPipe
  Pose finds the person in the color image, and each joint is matched to the
  Kinect depth image to get the same (x, y, Z) values the original saved.
  Several Kinect joints do not exist in MediaPipe and are estimated from
  nearby landmarks (see KINECT_FROM_MEDIAPIPE below).
* Window: the original mixed a pygame window with a Tkinter window. Those two
  toolkits fight over the main thread on macOS, so everything is now in one
  Tkinter window (live view, file name, Start/Stop, body part choice).
* Python 3 (the original was Python 2.7).

CSV output
----------
    A header row (Time_s, Head_x, Head_y, Head_z, ...), then one row per
    frame: Time, then x, y, Z for each joint of the chosen body part
    (BODY_PARTS: full = UPPER_JOINTS + LOWER_JOINTS, upper, or lower).
    The original had no header row.
    x, y : pixel position in the 512x424 Kinect depth image
    Z    : depth at that pixel in millimetres; NaN when the joint is not
           confidently visible (like an "inferred" joint in the original)
    A row of NaNs is written for frames where nobody is detected.
"""

import csv
import datetime as dt
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox
import urllib.request

import cv2
import numpy as np
from PIL import Image, ImageTk

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision

from pylibfreenect2 import (Freenect2, SyncMultiFrameListener, FrameType,
                            Registration, Frame, LoggerLevel,
                            createConsoleLogger, setGlobalLogger)

# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------
DEFAULT_CSV = "TestUpperBodyTrack.csv"

# Where recordings are saved: CSV files go straight in here, depth images in
# DATA_DIR/result/. Must not be in a folder synced with iCloud (with
# "Desktop & Documents" sync on, that includes ~/Documents and ~/Desktop):
# macOS may move saved files to the cloud, and writing over or reading them
# then means downloading each one first, which slows recording to a crawl.
# The script refuses to record into a synced folder.
DATA_DIR = os.path.expanduser("~/kinect-data")

# Depth images saved while recording. Each recording gets its own folder,
# e.g. DATA_DIR/result/MyTrial/depth000001.tif for MyTrial.csv, numbered
# from 1.
# Existing files are never overwritten: if the folder is already in use,
# MyTrial_2, MyTrial_3, ... is used instead.
SAVE_DEPTH_IMAGES = True
DEPTH_DIR = os.path.join(DATA_DIR, "result")
# The original saved depth as 8-bit, which wraps millimetre values every
# 256 mm. True saves the real depth in millimetres as 16-bit TIFFs.
# Set to False to reproduce the original 8-bit files exactly.
DEPTH_TIFF_16BIT = True

# Kinect frames come out mirrored (like looking in a mirror). MediaPipe needs
# an un-mirrored image to tell left from right, so frames are flipped before
# pose detection. If "R" in the live view follows your LEFT hand, set this to
# False.
FRAMES_ARE_MIRRORED = True

NUM_POSES = 1               # people to track (original tracked up to 6)
VISIBILITY_THRESHOLD = 0.5  # below this a joint counts as "not tracked"
MODEL = "lite"              # "lite" (fastest), "full", or "heavy" (most accurate)

# Depth processing: "cpu" (safest on macOS), "opengl" or "opencl".
# Can also be set with the KINECT_PIPELINE environment variable.
PIPELINE = os.environ.get("KINECT_PIPELINE", "cpu").lower()

PREVIEW_WIDTH = 960         # live view size (color frame is 1920x1080)
MAX_MATCH_DIST_PX = 8       # color-image search radius when matching to depth

COLOR_W, COLOR_H = 1920, 1080
DEPTH_W, DEPTH_H = 512, 424

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
             "pose_landmarker_{0}/float16/latest/pose_landmarker_{0}.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "pose_landmarker_{}.task".format(MODEL))

# --------------------------------------------------------------------------
# Joints (same names and CSV order as the original script)
# --------------------------------------------------------------------------
UPPER_JOINTS = [
    "Head", "Neck", "SpineShoulder", "SpineMid",
    "ShoulderRight", "ElbowRight", "WristRight", "HandRight", "HandTipRight",
    "ThumbRight",
    "ShoulderLeft", "ElbowLeft", "WristLeft", "HandLeft", "HandTipLeft",
    "ThumbLeft",
]
LOWER_JOINTS = [
    "SpineBase", "HipRight", "KneeRight", "AnkleRight", "FootRight",
    "HipLeft", "KneeLeft", "AnkleLeft", "FootLeft",
]

# Joints written to the CSV for each choice in the window.
BODY_PARTS = {
    "full": UPPER_JOINTS + LOWER_JOINTS,
    "upper": UPPER_JOINTS,
    "lower": LOWER_JOINTS,
}


def csv_header(joint_names):
    return ["Time_s"] + ["{}_{}".format(name, axis)
                         for name in joint_names for axis in ("x", "y", "z")]


# Each Kinect joint = average of these MediaPipe pose landmarks.
# MediaPipe indices: 0 nose, 7/8 ears, 9/10 mouth, 11/12 shoulders,
# 13/14 elbows, 15/16 wrists, 17/18 pinky, 19/20 index finger, 21/22 thumbs,
# 23/24 hips, 25/26 knees, 27/28 ankles, 31/32 foot tips (odd = left).
KINECT_FROM_MEDIAPIPE = {
    "Head":          [7, 8],             # between the ears ~ centre of head
    "Neck":          [11, 12, 9, 10],    # halfway from shoulders to mouth
    "SpineShoulder": [11, 12],
    "SpineMid":      [11, 12, 23, 24],
    "SpineBase":     [23, 24],
    "ShoulderRight": [12], "ElbowRight": [14], "WristRight": [16],
    "HandRight":     [16, 18, 20],       # middle of the hand
    "HandTipRight":  [20], "ThumbRight": [22],
    "ShoulderLeft":  [11], "ElbowLeft": [13], "WristLeft": [15],
    "HandLeft":      [15, 17, 19],
    "HandTipLeft":   [19], "ThumbLeft": [21],
    "HipRight": [24], "KneeRight": [26], "AnkleRight": [28], "FootRight": [32],
    "HipLeft":  [23], "KneeLeft":  [25], "AnkleLeft":  [27], "FootLeft":  [31],
}

UPPER_BONES = [
    ("Head", "Neck"), ("Neck", "SpineShoulder"),
    ("SpineShoulder", "SpineMid"), ("SpineMid", "SpineBase"),
    ("SpineShoulder", "ShoulderRight"), ("SpineShoulder", "ShoulderLeft"),
    ("ShoulderRight", "ElbowRight"), ("ElbowRight", "WristRight"),
    ("WristRight", "HandRight"), ("HandRight", "HandTipRight"),
    ("WristRight", "ThumbRight"),
    ("ShoulderLeft", "ElbowLeft"), ("ElbowLeft", "WristLeft"),
    ("WristLeft", "HandLeft"), ("HandLeft", "HandTipLeft"),
    ("WristLeft", "ThumbLeft"),
]
LOWER_BONES = [
    ("SpineBase", "HipRight"), ("SpineBase", "HipLeft"),
    ("HipRight", "KneeRight"), ("KneeRight", "AnkleRight"),
    ("AnkleRight", "FootRight"),
    ("HipLeft", "KneeLeft"), ("KneeLeft", "AnkleLeft"),
    ("AnkleLeft", "FootLeft"),
]

# Colors for different bodies (BGR): red, blue, green, orange, purple,
# yellow, violet
SKELETON_COLORS = [(0, 0, 255), (255, 0, 0), (0, 255, 0), (0, 165, 255),
                   (240, 32, 160), (0, 255, 255), (238, 130, 238)]


# --------------------------------------------------------------------------
# Pose detection
# --------------------------------------------------------------------------
def ensure_model():
    if not os.path.exists(MODEL_PATH):
        url = MODEL_URL.format(MODEL)
        print("Downloading pose model (one time):", url)
        urllib.request.urlretrieve(url, MODEL_PATH)
    return MODEL_PATH


class PoseTracker:
    """MediaPipe Pose, returning Kinect-named joints in color-image pixels."""

    def __init__(self):
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=ensure_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=NUM_POSES)
        self._landmarker = vision.PoseLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, color_bgrx):
        """color_bgrx: 1080x1920x4 Kinect color frame.

        Returns a list (one per person) of {joint: (cx, cy, visibility)},
        with cx, cy in pixels of the frame as delivered by the Kinect.
        """
        small = cv2.resize(color_bgrx, (COLOR_W // 2, COLOR_H // 2),
                           interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(small, cv2.COLOR_BGRA2RGB)
        if FRAMES_ARE_MIRRORED:
            rgb = cv2.flip(rgb, 1)
        ts = int(time.monotonic() * 1000)
        ts = max(ts, self._last_ts + 1)  # timestamps must keep increasing
        self._last_ts = ts
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB,
                     data=np.ascontiguousarray(rgb)), ts)
        return [landmarks_to_kinect(lms) for lms in result.pose_landmarks]

    def close(self):
        self._landmarker.close()


def landmarks_to_kinect(landmarks):
    xs = np.array([lm.x for lm in landmarks])
    ys = np.array([lm.y for lm in landmarks])
    vis = np.array([lm.visibility if lm.visibility is not None else 1.0
                    for lm in landmarks])
    joints = {}
    for name, idx in KINECT_FROM_MEDIAPIPE.items():
        u = xs[idx].mean() * COLOR_W
        v = ys[idx].mean() * COLOR_H
        if FRAMES_ARE_MIRRORED:
            u = COLOR_W - 1 - u
        joints[name] = (u, v, float(vis[idx].min()))
    return joints


# --------------------------------------------------------------------------
# Color pixel -> depth pixel matching
# --------------------------------------------------------------------------
class DepthLookup:
    """Finds the depth-image pixel that lands on a given color pixel.

    Built from libfreenect2's color_depth_map, which gives the color pixel for
    every depth pixel. Where several depth pixels land on the same color pixel
    the nearest one wins, so the background can't show through the body.
    """

    def __init__(self, color_depth_map, undistorted_mm):
        z = undistorted_mm.ravel()
        depth_idx = np.flatnonzero(color_depth_map >= 0)
        # write far-to-near so the nearest surface ends up on top
        depth_idx = depth_idx[np.argsort(-z[depth_idx], kind="stable")]
        lookup = np.full(COLOR_W * COLOR_H, -1, np.int32)
        lookup[color_depth_map[depth_idx]] = depth_idx
        self._lookup = lookup.reshape(COLOR_H, COLOR_W)
        self._depth = undistorted_mm

    def find(self, cx, cy):
        """Returns (depth_x, depth_y, Z_mm) or NaNs if no match."""
        if not (np.isfinite(cx) and np.isfinite(cy)):
            return np.nan, np.nan, np.nan
        x, y = int(round(cx)), int(round(cy))
        r = MAX_MATCH_DIST_PX
        x0, x1 = max(x - r, 0), min(x + r + 1, COLOR_W)
        y0, y1 = max(y - r, 0), min(y + r + 1, COLOR_H)
        if x0 >= x1 or y0 >= y1:
            return np.nan, np.nan, np.nan
        window = self._lookup[y0:y1, x0:x1]
        wy, wx = np.nonzero(window >= 0)
        if wy.size == 0:
            return np.nan, np.nan, np.nan
        d2 = (wx + x0 - cx) ** 2 + (wy + y0 - cy) ** 2
        k = int(np.argmin(d2))
        idx = int(window[wy[k], wx[k]])
        dx, dy = idx % DEPTH_W, idx // DEPTH_W
        z = float(self._depth[dy, dx])
        if not np.isfinite(z) or z <= 0:
            z = np.nan
        return float(dx), float(dy), z


def joint_values(joints, lookup, joint_names):
    """x, y, Z for each joint, in the original CSV layout."""
    values = []
    for name in joint_names:
        if joints is None or name not in joints:
            values += [np.nan, np.nan, np.nan]
            continue
        cx, cy, visibility = joints[name]
        x, y, z = lookup.find(cx, cy)
        if visibility < VISIBILITY_THRESHOLD:
            z = np.nan  # original: Z is NaN for joints that aren't tracked
        values += [x, y, z]
    return values


# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------
_ICLOUD_ROOT = os.path.expanduser("~/Library/Mobile Documents")


def icloud_synced(path):
    """True if path is (or would be created) inside a folder iCloud syncs."""
    path = os.path.realpath(os.path.expanduser(path))
    synced = [os.path.realpath(_ICLOUD_ROOT)]
    # "Desktop & Documents Folders" sync shows up as these two folders
    clouddocs = os.path.join(_ICLOUD_ROOT, "com~apple~CloudDocs")
    for name in ("Desktop", "Documents"):
        if os.path.isdir(os.path.join(clouddocs, name)):
            synced.append(os.path.realpath(os.path.expanduser("~/" + name)))
    return any(path == d or path.startswith(d + os.sep) for d in synced)


def csv_path(name):
    """The file name typed in the window, placed in DATA_DIR unless it is
    already a full path."""
    name = os.path.expanduser(name)
    if not name.lower().endswith(".csv"):
        name += ".csv"
    return os.path.join(DATA_DIR, name)  # join ignores DATA_DIR if absolute


def new_depth_dir(csv_filename):
    """Creates and returns an empty folder for one recording's depth images.

    Overwriting old images is slow when they live in an iCloud-synced folder
    (macOS downloads each one before replacing it), and it loses data, so
    an existing folder that has files in it is never reused.
    """
    stem = os.path.splitext(os.path.basename(csv_filename))[0] or "recording"
    base = os.path.join(DEPTH_DIR, stem)
    path, n = base, 1
    while os.path.isdir(path) and os.listdir(path):
        n += 1
        path = "{}_{}".format(base, n)
    os.makedirs(path, exist_ok=True)
    return path


class Recorder:
    def __init__(self):
        self._lock = threading.Lock()
        self._file = None
        self._writer = None
        self._t0 = None
        self.joint_names = BODY_PARTS["full"]
        self._depth_index = 1
        self.depth_dir = None

    @property
    def active(self):
        return self._file is not None

    def start(self, filename, body_part):
        with self._lock:
            self._close()
            self._file = open(filename, "w", newline="")
            self._writer = csv.writer(self._file, delimiter=",")
            self.joint_names = BODY_PARTS[body_part]
            self._writer.writerow(csv_header(self.joint_names))
            self._t0 = dt.datetime.now()
            if SAVE_DEPTH_IMAGES:
                self.depth_dir = new_depth_dir(filename)
                self._depth_index = 1
        print("Recording to {}".format(filename))
        if SAVE_DEPTH_IMAGES:
            print("  depth images: {}".format(self.depth_dir))

    def stop(self):
        with self._lock:
            was_active = self._file is not None
            self._close()
        if was_active:
            print("Recording Stopped")

    def _close(self):
        if self._file is not None:
            self._file.close()
        self._file = self._writer = None

    def write_frame(self, frame_time, people, lookup, raw_depth):
        with self._lock:
            if self._file is None:
                return
            t = (frame_time - self._t0).total_seconds()
            for joints in (people or [None]):
                self._writer.writerow(
                    [t] + joint_values(joints, lookup, self.joint_names))
            if SAVE_DEPTH_IMAGES:
                self._save_depth(raw_depth)

    def _save_depth(self, raw_depth):
        if DEPTH_TIFF_16BIT:
            img = np.clip(raw_depth, 0, 65535).astype(np.uint16)
        else:
            img = raw_depth.astype(np.uint8)  # original behaviour
        img = cv2.flip(img, 1)
        path = os.path.join(self.depth_dir,
                            "depth{:06d}.tif".format(self._depth_index))
        cv2.imwrite(path, img)
        self._depth_index += 1


# --------------------------------------------------------------------------
# Kinect
# --------------------------------------------------------------------------
def make_pipeline(name):
    import pylibfreenect2 as lf2
    classes = {"cpu": "CpuPacketPipeline", "opengl": "OpenGLPacketPipeline",
               "opencl": "OpenCLPacketPipeline"}
    try:
        return getattr(lf2, classes[name])()
    except Exception as e:  # not built in, or failed to start
        if name != "cpu":
            print("Could not use the {} pipeline ({}); using CPU.".format(name, e))
        return lf2.CpuPacketPipeline()


class Kinect:
    def __init__(self):
        setGlobalLogger(createConsoleLogger(LoggerLevel.Warning))
        self._fn = Freenect2()
        if self._fn.enumerateDevices() == 0:
            raise RuntimeError(
                "No Kinect v2 found. Check that the adapter is powered and "
                "plugged into a USB 3 port.")
        serial = self._fn.getDeviceSerialNumber(0)
        self._device = self._fn.openDevice(serial,
                                           pipeline=make_pipeline(PIPELINE))
        self._listener = SyncMultiFrameListener(FrameType.Color | FrameType.Depth)
        self._device.setColorFrameListener(self._listener)
        self._device.setIrAndDepthFrameListener(self._listener)
        self._device.start()
        # must come after start()
        self._registration = Registration(self._device.getIrCameraParams(),
                                          self._device.getColorCameraParams())
        self._undistorted = Frame(DEPTH_W, DEPTH_H, 4)
        self._registered = Frame(DEPTH_W, DEPTH_H, 4)
        self._color_depth_map = np.zeros(DEPTH_W * DEPTH_H, np.int32)

    def read(self, timeout_ms=1000):
        """Returns (color_bgrx, raw_depth_mm, undistorted_mm, color_depth_map),
        or None on timeout. All arrays are copies the caller can keep."""
        frames = self._listener.waitForNewFrame(milliseconds=timeout_ms)
        if frames is None:
            return None
        try:
            color, depth = frames["color"], frames["depth"]
            self._registration.apply(color, depth, self._undistorted,
                                     self._registered,
                                     color_depth_map=self._color_depth_map)
            return (color.asarray().copy(),
                    depth.asarray().copy(),
                    self._undistorted.asarray(np.float32).copy(),
                    self._color_depth_map.copy())
        finally:
            self._listener.release(frames)

    def close(self):
        self._device.stop()
        self._device.close()


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw_skeleton(img, joints, color, scale, include_legs):
    bones = UPPER_BONES + (LOWER_BONES if include_legs else [])
    for a, b in bones:
        ua, va, visa = joints[a]
        ub, vb, visb = joints[b]
        # same rule as the original: skip if either joint is missing or
        # both are only guessed
        if not all(np.isfinite([ua, va, ub, vb])):
            continue
        if visa < VISIBILITY_THRESHOLD and visb < VISIBILITY_THRESHOLD:
            continue
        cv2.line(img, (int(ua * scale), int(va * scale)),
                 (int(ub * scale), int(vb * scale)), color, 4, cv2.LINE_AA)
    # label the right hand so left/right can be checked at a glance
    u, v, _ = joints["HandRight"]
    if np.isfinite(u) and np.isfinite(v):
        cv2.putText(img, "R", (int(u * scale) + 8, int(v * scale) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 3,
                    cv2.LINE_AA)
        cv2.putText(img, "R", (int(u * scale) + 8, int(v * scale) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)


# --------------------------------------------------------------------------
# App
# --------------------------------------------------------------------------
class App:
    def __init__(self, root, kinect, tracker):
        self.kinect = kinect
        self.tracker = tracker
        self.recorder = Recorder()
        self._show_legs = True
        self._preview = None
        self._preview_lock = threading.Lock()
        self._stop = threading.Event()
        self._fps = 0.0
        self._timing = {}  # ms per stage, smoothed
        self._error = None

        self.root = root
        self.root.title("Kinect v2 Body Tracking (macOS)")
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        self.video = tk.Label(self.root)
        self.video.pack()

        controls = tk.Frame(self.root)
        controls.pack(pady=6)
        self.filename = tk.Entry(controls, width=30)
        self.filename.insert(tk.END, DEFAULT_CSV)
        self.filename.pack(side=tk.LEFT, padx=4)
        self.start_btn = tk.Button(controls, text="Start Recording",
                                   command=self.start_recording)
        self.start_btn.pack(side=tk.LEFT, padx=4)
        tk.Button(controls, text="Stop Recording",
                  command=self.stop_recording).pack(side=tk.LEFT, padx=4)
        self.body_var = tk.StringVar(value="full")
        self.body_var.trace_add("write", self._body_changed)
        tk.Label(controls, text="Body:").pack(side=tk.LEFT, padx=(12, 0))
        for value, label in (("full", "Full"), ("upper", "Upper"),
                             ("lower", "Lower")):
            tk.Radiobutton(controls, text=label, value=value,
                           variable=self.body_var).pack(side=tk.LEFT)
        tk.Label(self.root, anchor="w", fg="gray30",
                 text="Saving to " + DATA_DIR.replace(
                     os.path.expanduser("~"), "~", 1)).pack(fill=tk.X, padx=6)
        self.status = tk.Label(self.root, text="Starting...", anchor="w")
        self.status.pack(fill=tk.X, padx=6)

        self._worker = threading.Thread(target=self._capture_loop, daemon=True)

    # --- UI callbacks (main thread) ---
    def _body_changed(self, *_):
        # the upper body is always drawn: tracking the legs depends on it
        self._show_legs = self.body_var.get() != "upper"

    def start_recording(self):
        path = csv_path(self.filename.get().strip() or DEFAULT_CSV)
        synced = [p for p in (path, DEPTH_DIR) if icloud_synced(p)]
        if synced:
            messagebox.showerror(
                "Not recording",
                "This folder is synced with iCloud:\n\n{}\n\n"
                "Recording there slows to a crawl when macOS moves files to "
                "the cloud. Choose a folder that isn't synced: change "
                "DATA_DIR at the top of the script, or type a full path "
                "outside Documents and Desktop.".format(
                    os.path.dirname(synced[0])))
            return
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.recorder.start(path, self.body_var.get())
        except OSError as e:
            messagebox.showerror("Not recording",
                                 "Could not open {}:\n{}".format(path, e))
            return
        self.start_btn.config(text="Recording...", fg="red")

    def stop_recording(self):
        self.recorder.stop()
        self.start_btn.config(text="Start Recording", fg="black")

    def quit(self):
        self.recorder.stop()
        self._stop.set()
        self._worker.join(timeout=3)
        self.root.destroy()

    def _refresh(self):
        if self._error:
            self.status.config(text="Error: " + self._error)
        with self._preview_lock:
            frame, self._preview = self._preview, None
        if frame is not None:
            photo = ImageTk.PhotoImage(Image.fromarray(frame))
            self.video.config(image=photo)
            self.video.image = photo  # keep a reference
            rec = "  ●  recording" if self.recorder.active else ""
            stages = "  ".join("{} {:.0f}ms".format(k, v)
                               for k, v in self._timing.items())
            self.status.config(text="{:.0f} fps   ({}){}".format(
                self._fps, stages, rec))
        if not self._stop.is_set():
            self.root.after(15, self._refresh)

    # --- capture (worker thread) ---
    def _capture_loop(self):
        last = time.monotonic()
        try:
            while not self._stop.is_set():
                t0 = time.monotonic()
                data = self.kinect.read()
                if data is None:
                    continue
                now = dt.datetime.now()
                color, raw_depth, undistorted, cmap = data

                t1 = time.monotonic()
                people = self.tracker.detect(color)
                t2 = time.monotonic()
                if self.recorder.active:
                    lookup = DepthLookup(cmap, undistorted)
                    self.recorder.write_frame(now, people, lookup, raw_depth)
                t3 = time.monotonic()

                self._publish_preview(color, people)
                t = time.monotonic()
                for key, ms in (("kinect", t1 - t0), ("pose", t2 - t1),
                                ("save", t3 - t2), ("draw", t - t3)):
                    old = self._timing.get(key, ms * 1000)
                    self._timing[key] = 0.9 * old + 0.1 * ms * 1000
                self._fps = 0.9 * self._fps + 0.1 / max(t - last, 1e-6)
                last = t
        except Exception as e:  # show it instead of dying silently
            self._error = "{}: {}".format(type(e).__name__, e)
            raise

    def _publish_preview(self, color, people):
        scale = PREVIEW_WIDTH / COLOR_W
        size = (PREVIEW_WIDTH, int(COLOR_H * scale))
        img = cv2.resize(color, size, interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        for i, joints in enumerate(people):
            draw_skeleton(img, joints, SKELETON_COLORS[i % len(SKELETON_COLORS)],
                          scale, self._show_legs)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with self._preview_lock:
            self._preview = img

    def run(self):
        self._worker.start()
        self.root.after(15, self._refresh)
        self.root.mainloop()


def main():
    # Tk must be created before libfreenect2 is used. libfreenect2 (through
    # GLFW) otherwise sets up macOS's NSApplication first, and Tk then aborts
    # with "-[NSApplication macOSVersion]: unrecognized selector".
    root = tk.Tk()
    tracker = PoseTracker()
    try:
        kinect = Kinect()
    except RuntimeError as e:
        print(e)
        root.destroy()
        sys.exit(1)
    try:
        App(root, kinect, tracker).run()
    finally:
        kinect.close()  # leaving the device open can lock up the Kinect's USB
        tracker.close()


if __name__ == "__main__":
    main()
