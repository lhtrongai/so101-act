"""Check that the arm base has not moved or turned since a reference picture was taken.

The front camera picture is first aligned to the reference using the wood grain of the table,
so a small camera shift does not count as a base shift. Two points of the white base plate are
then compared, its far tip and its front corner: a rotation about the clamp moves them by
different amounts, which a check of one point can miss.

The table mask and the two boxes are pixel positions in a 640x480 front image of this setup.
For another setup, edit TABLE and PARTS.

Examples:
  so101-base-check --ref docs/evidence/front_1849_before_20of20.png --front 2
  so101-base-check --ref docs/evidence/front_1849_before_20of20.png \\
      --image docs/evidence/front_2027_after_augmentation.png --out overlay.png
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

TABLE = [(50, 112, 250, 285), (320, 112, 620, 175), (262, 300, 320, 400), (50, 395, 280, 475)]
PARTS = {"tip": (371, 303, 392, 326), "corner": (405, 322, 430, 345)}
SEARCH = 10  # px around each part
MIN_SCORE = 0.8  # below this the part is probably hidden


def gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def align_table(ref: np.ndarray, img: np.ndarray) -> np.ndarray:
    """Warp img so that its table lies on the table of ref."""
    mask = np.zeros(ref.shape[:2], np.uint8)
    for x0, y0, x1, y1 in TABLE:
        mask[y0:y1, x0:x1] = 255
    sift = cv2.SIFT_create(5000, contrastThreshold=0.015)
    kr, dr = sift.detectAndCompute(gray(ref), mask)
    ki, di = sift.detectAndCompute(gray(img), None)
    pairs = cv2.BFMatcher().knnMatch(dr, di, k=2)
    good = [a for a, b in pairs if a.distance < 0.75 * b.distance]
    h, inliers = None, None
    if len(good) >= 4:
        src = np.float32([ki[m.trainIdx].pt for m in good])
        dst = np.float32([kr[m.queryIdx].pt for m in good])
        h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 1.5)
    if h is None or inliers.sum() < 80:
        raise SystemExit("Could not match the table with the reference. Check the front camera.")
    return cv2.warpPerspective(img, h, (ref.shape[1], ref.shape[0]))


def subpixel(before: float, best: float, after: float) -> float:
    curve = before - 2 * best + after
    return 0.0 if curve == 0 else 0.5 * (before - after) / curve


def part_shift(ref: np.ndarray, img: np.ndarray, box: tuple) -> tuple[float, float, float]:
    """(dx, dy, score) of one part of the base plate, in reference pixels."""
    x0, y0, x1, y1 = box
    area = gray(img)[y0 - SEARCH : y1 + SEARCH, x0 - SEARCH : x1 + SEARCH]
    score = cv2.matchTemplate(area, gray(ref)[y0:y1, x0:x1], cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(score)
    dx = subpixel(score[y, x - 1], best, score[y, x + 1]) if 0 < x < score.shape[1] - 1 else 0.0
    dy = subpixel(score[y - 1, x], best, score[y + 1, x]) if 0 < y < score.shape[0] - 1 else 0.0
    return x - SEARCH + dx, y - SEARCH + dy, best


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref", type=Path, required=True, help="front picture of the wanted base position")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--front", type=int, help="live index of the front camera")
    source.add_argument("--image", type=Path, help="saved 640x480 front picture")
    p.add_argument("--tolerance", type=float, default=1.0, help="largest accepted shift in px")
    p.add_argument("--out", type=Path, help="save a reference | overlay close-up of the base here")
    args = p.parse_args()

    ref = cv2.imread(str(args.ref))
    if ref is None:
        raise SystemExit(f"Could not read {args.ref}")
    if args.image:
        img = cv2.imread(str(args.image))
        if img is None:
            raise SystemExit(f"Could not read {args.image}")
    else:
        from so101_act.camera_check import grab

        img = cv2.cvtColor(grab(args.front), cv2.COLOR_RGB2BGR)

    img = align_table(ref, img)
    shifts = {name: part_shift(ref, img, box) for name, box in PARTS.items()}
    for name, (dx, dy, score) in shifts.items():
        print(f"{name}: {dx:+.1f} px right, {dy:+.1f} px down (score {score:.2f})")
    if args.out:
        view = [i[285:355, 355:475] for i in (ref, cv2.addWeighted(ref, 0.5, img, 0.5, 0))]
        cv2.imwrite(str(args.out), cv2.resize(np.hstack(view), None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC))

    if any(score < MIN_SCORE for _, _, score in shifts.values()):
        raise SystemExit("CANNOT MEASURE: the base plate may be hidden")
    if any(np.hypot(dx, dy) > args.tolerance for dx, dy, _ in shifts.values()):
        raise SystemExit("NO MATCH: the base moved or turned")
    print("MATCH")


if __name__ == "__main__":
    main()
