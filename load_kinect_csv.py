"""Load a CSV written by KinectDataCollect_mac.py and take a quick look at it.

Usage:
    python load_kinect_csv.py                      # TestUpperBodyTrack.csv
A bare file name is looked for in ~/kinect-data (where recordings are saved)
when it isn't in the current folder.
    python load_kinect_csv.py my_recording.csv
    python load_kinect_csv.py my_recording.csv --frame 10
    python load_kinect_csv.py my_recording.csv --depth-dir result/my_recording_2

Depth images are in result/<csv name>/depth000001.tif, ... (one per frame).

CSV layout: a header row (Time_s, Head_x, Head_y, Head_z, ...), then
time_s and x, y, Z for each joint. Older files without a header also load.
  x, y = pixel in the 512x424 Kinect depth image
  Z    = depth in millimetres
  nan  = joint not found
"""
import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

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
DEPTH_W = 512
DATA_DIR = os.path.expanduser("~/kinect-data")  # as in KinectDataCollect_mac.py


def load_kinect_csv(path):
    """Returns (t, joints).

    t      -- (N,) seconds since recording started
    joints -- dict: joint name -> (N, 3) array of x, y, Z
    """
    with open(path) as f:
        first = f.readline().strip().split(",")
    has_header = first[0] == "Time_s"
    data = np.genfromtxt(path, delimiter=",",  # "nan" becomes np.nan
                         skip_header=1 if has_header else 0)
    data = np.atleast_2d(data)

    if has_header:
        # "Head_x", "Head_y", "Head_z", ... -> "Head", ...
        names = [col[:-2] for col in first[1::3]]
    else:
        # no header: work out the body part from the number of columns
        by_count = {1 + 3 * len(n): n for n in (
            UPPER_JOINTS + LOWER_JOINTS, UPPER_JOINTS, LOWER_JOINTS)}
        names = by_count.get(data.shape[1])
        if names is None:
            raise ValueError(
                "Unexpected number of columns: {}".format(data.shape[1]))

    t = data[:, 0]
    joints = {name: data[:, 1 + 3 * i: 4 + 3 * i] for i, name in enumerate(names)}
    return t, joints


def default_depth_dir(csv_path):
    """result/<csv name> next to the CSV, or the newest of <csv name>_2,
    _3, ... Recording under the same name again replaces the CSV but puts
    the images in the next numbered folder, so the newest folder matches."""
    stem = os.path.splitext(os.path.basename(csv_path))[0]
    base = os.path.join(os.path.dirname(os.path.abspath(csv_path)), "result", stem)
    path, n = base, 2
    while os.path.isdir("{}_{}".format(base, n)):
        path, n = "{}_{}".format(base, n), n + 1
    return path


def load_depth(index, depth_dir):
    """Depth image (424x512, uint16, millimetres) for a 1-based file number."""
    path = os.path.join(depth_dir, "depth{:06d}.tif".format(index))
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default="TestUpperBodyTrack.csv")
    ap.add_argument("--frame", type=int, default=0,
                    help="row to draw on its depth image (0-based)")
    ap.add_argument("--depth-dir", default=None,
                    help="folder with this recording's depth images "
                         "(default: result/<csv name>)")
    ap.add_argument("--first-depth", type=int, default=1,
                    help="depth file number of the first row (older "
                         "recordings shared one numbering in result/)")
    args = ap.parse_args()
    if not os.path.exists(args.csv):
        args.csv = os.path.join(DATA_DIR, args.csv)

    t, joints = load_kinect_csv(args.csv)
    duration = t[-1] - t[0]
    print("{}: {} frames, {} joints, {:.1f} s ({:.1f} fps)".format(
        args.csv, len(t), len(joints), duration,
        (len(t) - 1) / duration if duration > 0 else 0))

    print("\n{:<15}{:>10}{:>14}".format("joint", "% found", "median Z mm"))
    for name, xyz in joints.items():
        z = xyz[:, 2]
        found = np.isfinite(z)
        median = np.median(z[found]) if found.any() else np.nan
        print("{:<15}{:>9.0f}%{:>14.0f}".format(name, 100 * found.mean(), median))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Left: depth of a few joints over time
    for name in ["Head", "WristRight", "WristLeft", "KneeRight", "KneeLeft"]:
        if name in joints:
            ax1.plot(t, joints[name][:, 2], label=name)
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("Z (mm)")
    ax1.set_title("Joint depth over time")
    ax1.legend()

    # Right: one depth image with that frame's joints on top.
    # The saved TIFFs are flipped left-right relative to the CSV's x, so the
    # image column for a joint is DEPTH_W - 1 - x.
    i = args.frame
    depth_dir = args.depth_dir or default_depth_dir(args.csv)
    depth = load_depth(args.first_depth + i, depth_dir)
    ax2.imshow(depth, cmap="gray", vmin=500, vmax=4500)
    for name, xyz in joints.items():
        x, y, _ = xyz[i]
        if np.isfinite(x):
            ax2.plot(DEPTH_W - 1 - x, y, "r.", markersize=8)
    ax2.set_title("depth{:06d}.tif with frame {} joints".format(
        args.first_depth + i, i))
    ax2.axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
