"""
Core GCP extraction logic.

Camera model
------------
The camera attitude (yaw, pitch, roll) is read from each image's XMP metadata,
using the first tag set of XMP_ATTITUDE_TAGS found in the image:

    drone-dji:GimbalYawDegree / GimbalPitchDegree / GimbalRollDegree
        DJI convention: pitch -90 = looking straight down, 0 = horizon
    Camera:Yaw / Camera:Pitch / Camera:Roll
        Pix4D / ODM convention: pitch 0 = looking straight down

Angles are camera angles, not drone angles:
    yaw    direction the camera faces (clockwise from true north). When looking
           straight down, the top of the image points this way.
    pitch  tilt from straight down toward the yaw direction
    roll   rotation about the viewing direction, clockwise seen from behind
           the camera (right side of the image goes down)

Images without camera attitude in their XMP are skipped.
Position comes from the EXIF GPS tags (lat, lon, altitude).

Method
------
1. Read every image's position/attitude and convert positions to the DSM CRS.
2. Coverage map: on a light preview of the DSM, count how many images see each
   spot. Only ground seen by at least MIN_IMAGES_PER_GCP images is searched.
3. Split the covered ground into grid cells sized so a typical image footprint
   holds about 2 x TARGET_GCPS_PER_IMAGE cells. Each cell is read from the DSM
   at FULL resolution (no resampling), one cell at a time, and its flattest
   covered point becomes a candidate.
4. Project each candidate into every image with the camera model (lens
   distortion included), drop it where it falls outside the frame or is hidden
   behind higher ground/buildings (ray traced through a full-resolution DSM
   window around the point).
5. Keep candidates seen in at least MIN_IMAGES_PER_GCP images.
6. Images with fewer than TARGET_GCPS_PER_IMAGE GCPs get extra candidates from a
   finer grid inside their own footprint (cell side halved, up to DENSIFY_LEVELS
   times). Images that still fall short are listed in the warnings.

Output: the ODM gcp_list.txt format

    <projection>                      e.g. EPSG:32618
    geo_x geo_y geo_z im_x im_y image_name gcp_name

Accuracy note: pixel positions are predicted from the image georeference, so
they are only as good as the GPS position, altitude and XMP attitude of each image.
The elevations come from the lidar DSM.

Can also be run outside WebODM:
    python gcp_extractor.py DSM.tif IMAGES_DIR cameras.json gcp_list.txt
"""
import math
import os
import re
from datetime import datetime

import numpy as np

# ---------------------------------------------------------------- settings
TARGET_GCPS_PER_IMAGE = 5   # GCPs wanted in EACH image (values below 5 are raised to 5)
DENSIFY_LEVELS = 3          # how many times the grid may be refined for images that fall short
MIN_IMAGES_PER_GCP = 3      # a GCP must be visible in at least this many images
EDGE_MARGIN = 0.05          # ignore this fraction of the image at each border
MAX_SLOPE_DEG = 8.0         # candidates must be flatter than this
OCCLUSION_TOLERANCE_M = 0.5
ALTITUDE_OFFSET_M = 0.0     # added to EXIF GPS altitude to match the DSM vertical datum
COVERAGE_PIXELS = 250000    # size of the DSM preview used only to map image coverage
OCCLUSION_MAX_DIST_M = 150  # how far from a point the occlusion check looks for obstacles

# XMP camera attitude tags, tried in order:
#   (label, yaw tag, pitch tag, roll tag, pitch of a nadir view)
# pitch/roll tag None = camera assumed straight down (stabilized nadir gimbal), roll 0.
# A tag set whose values are all exactly 0 is treated as missing (some DJI drones,
# e.g. the Mini 2 / FC7303, write 0/0/0 placeholders for the gimbal).
# Add your own tag names here if your camera software uses different ones.
XMP_ATTITUDE_TAGS = [
    ("DJI gimbal", "drone-dji:GimbalYawDegree", "drone-dji:GimbalPitchDegree",
     "drone-dji:GimbalRollDegree", -90.0),
    ("Camera", "Camera:Yaw", "Camera:Pitch", "Camera:Roll", 0.0),
    ("DJI flight yaw, camera straight down", "drone-dji:FlightYawDegree", None, None, -90.0),
]

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".dng"}


class GCPExtractionError(Exception):
    """Raised for problems the user can fix. The message is shown in the plugin page."""


# ================================================================ image metadata
def _num(v):
    try:
        return float(v)
    except TypeError:
        return float(v[0]) / float(v[1])


def _dms(value, ref):
    if value is None:
        return None
    d, m, s = (_num(x) for x in value)
    deg = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    return -deg if str(ref).strip().upper() in ("S", "W") else deg


def _xmp_value(xmp, tag):
    """Value of an XMP tag written as an attribute (tag="1.0") or an element (<tag>1.0</tag>)."""
    t = re.escape(tag)
    m = re.search(r'(?<![\w:-])%s\s*=\s*["\']\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)' % t, xmp) or \
        re.search(r'<%s>\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*</' % t, xmp)
    return float(m.group(1)) if m else None


def read_xmp_attitude(xmp):
    """Return (yaw, pitch, roll, tag set name) with pitch converted to the DJI convention
    (-90 = straight down), or None if no complete tag set is present."""
    for label, yaw_tag, pitch_tag, roll_tag, nadir_pitch in XMP_ATTITUDE_TAGS:
        yaw = _xmp_value(xmp, yaw_tag)
        if yaw is None:
            continue
        if pitch_tag is None:
            return yaw, -90.0, 0.0, label
        pitch = _xmp_value(xmp, pitch_tag)
        if pitch is None:
            continue
        roll = (_xmp_value(xmp, roll_tag) if roll_tag else None) or 0.0
        if yaw == 0.0 and pitch == 0.0 and roll == 0.0:
            continue                      # placeholder values, not a real attitude
        return yaw, pitch - nadir_pitch - 90.0, roll, label
    return None


def _read_xmp(path, im):
    xmp = im.info.get("xmp") or im.info.get("XML:com.adobe.xmp")
    if xmp is None and hasattr(im, "tag_v2"):
        xmp = im.tag_v2.get(700)          # TIFF XMP tag
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", errors="ignore")
    if xmp:
        return xmp
    try:                                  # fallback: scan the start of the file
        with open(path, "rb") as f:
            return f.read(1024 * 1024).decode("latin-1")
    except OSError:
        return ""


def read_image_meta(path):
    """Return dict(name, width, height, lat, lon, alt, attitude, time) or None if no GPS.
    attitude is (yaw, pitch, roll, source) or None when the XMP has no camera attitude."""
    from PIL import Image

    with Image.open(path) as im:
        width, height = im.size
        exif = im.getexif()
        gps = exif.get_ifd(0x8825) if exif else {}
        sub = exif.get_ifd(0x8769) if exif else {}
        xmp = _read_xmp(path, im)

    lat = _dms(gps.get(2), gps.get(1))
    lon = _dms(gps.get(4), gps.get(3))
    if lat is None or lon is None or gps.get(6) is None:
        return None
    alt = _num(gps.get(6))
    ref = gps.get(5)
    if ref in (1, b"\x01", "1"):
        alt = -alt

    t = None
    stamp = sub.get(36867) or exif.get(306)
    if stamp:
        try:
            t = datetime.strptime(str(stamp).strip("\x00 "), "%Y:%m:%d %H:%M:%S").timestamp()
            subsec = sub.get(37521)
            if subsec:
                t += float("0." + str(subsec).strip("\x00 "))
        except ValueError:
            t = None

    return {
        "name": os.path.basename(path), "width": width, "height": height,
        "lat": lat, "lon": lon, "alt": alt + ALTITUDE_OFFSET_M,
        "attitude": read_xmp_attitude(xmp),
        "time": t,
    }


# ================================================================ camera model
def parse_cameras(cameras):
    """Accepts an ODM/OpenSfM cameras.json dict, or a simple dict with
    focal_length_px (+ image_width/image_height) or focal_length_mm + sensor_width_mm.
    Returns a list of entries usable by build_camera()."""
    if not isinstance(cameras, dict) or not cameras:
        raise GCPExtractionError("Camera parameters must be a JSON object.")

    def simple(c):
        if "focal_length_px" in c:
            return {"kind": "px", "f": float(c["focal_length_px"]),
                    "w": c.get("image_width"), "h": c.get("image_height")}
        if "focal_length_mm" in c and "sensor_width_mm" in c:
            return {"kind": "mm", "f": float(c["focal_length_mm"]) / float(c["sensor_width_mm"]),
                    "w": c.get("image_width"), "h": c.get("image_height")}
        return None

    s = simple(cameras)
    if s:
        return [s]

    entries = []
    for cid, c in cameras.items():
        if not isinstance(c, dict):
            continue
        s = simple(c)
        if s:
            entries.append(s)
            continue
        pt = str(c.get("projection_type", "perspective")).lower()
        if pt in ("fisheye", "fisheye_opencv", "fisheye62", "fisheye624", "spherical", "equirectangular", "dual"):
            raise GCPExtractionError("Camera '{}' uses the '{}' model, which is not supported "
                                     "(perspective/brown only).".format(cid, pt))
        fx = c.get("focal_x", c.get("focal"))
        if fx is None:
            raise GCPExtractionError("Camera '{}' has no focal length (focal_x or focal).".format(cid))
        entries.append({
            "kind": "norm", "w": c.get("width"), "h": c.get("height"),
            "fx": float(fx), "fy": float(c.get("focal_y", fx)),
            "cx": float(c.get("c_x", 0.0)), "cy": float(c.get("c_y", 0.0)),
            "k1": float(c.get("k1", 0.0)), "k2": float(c.get("k2", 0.0)), "k3": float(c.get("k3", 0.0)),
            "p1": float(c.get("p1", 0.0)), "p2": float(c.get("p2", 0.0)),
        })
    if not entries:
        raise GCPExtractionError("No usable camera found in the camera parameters JSON.")
    return entries


def pick_camera(entries, w, h):
    for e in entries:
        if e.get("w") and e.get("h") and {int(e["w"]), int(e["h"])} == {w, h}:
            return e, True
    return entries[0], len(entries) == 1 and not (entries[0].get("w") and entries[0].get("h"))


class Camera:
    """Pinhole + Brown distortion, pixel coordinates with origin at the top-left corner."""

    def __init__(self, entry, w, h):
        self.w, self.h = w, h
        S = float(max(w, h))
        z = dict(k1=0.0, k2=0.0, k3=0.0, p1=0.0, p2=0.0)
        if entry["kind"] == "norm":
            self.fx, self.fy = entry["fx"] * S, entry["fy"] * S
            ox, oy = entry["cx"] * S, entry["cy"] * S
            z.update({k: entry[k] for k in z})
        elif entry["kind"] == "px":
            scale = w / float(entry["w"]) if entry.get("w") else 1.0
            self.fx = self.fy = entry["f"] * scale
            ox = oy = 0.0
        else:  # mm / sensor width
            self.fx = self.fy = entry["f"] * w
            ox = oy = 0.0
        self.__dict__.update(z)
        self.u0 = w / 2.0 - 0.5 + ox
        self.v0 = h / 2.0 - 0.5 + oy

    def half_diag_tan(self):
        return math.hypot(self.w / 2.0, self.h / 2.0) / self.fx

    def project(self, pc):
        """pc: (N,3) points in camera frame (x right, y down, z forward). Returns u, v, in_front."""
        z = pc[:, 2]
        front = z > 1e-6
        zs = np.where(front, z, 1.0)
        x, y = pc[:, 0] / zs, pc[:, 1] / zs
        r2 = x * x + y * y
        radial = 1 + self.k1 * r2 + self.k2 * r2 ** 2 + self.k3 * r2 ** 3
        xd = x * radial + 2 * self.p1 * x * y + self.p2 * (r2 + 2 * x * x)
        yd = y * radial + self.p1 * (r2 + 2 * y * y) + 2 * self.p2 * x * y
        return self.u0 + self.fx * xd, self.v0 + self.fy * yd, front


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def world_to_camera_rotation(grid_yaw_deg, pitch_deg, roll_deg):
    """Rotation taking a vector in grid NED (north, east, down) into the camera frame
    (x = image right, y = image down, z = viewing direction).

    Gimbal angles, DJI convention: yaw from grid north, pitch -90 = straight down,
    roll clockwise seen from behind. The gimbal frame (x = viewing direction,
    y = image right, z = image down) is R = Rz(yaw) Ry(pitch) Rx(roll) in NED."""
    r = _rz(math.radians(grid_yaw_deg)) @ _ry(math.radians(pitch_deg)) @ _rx(math.radians(roll_deg))
    return r[:, [1, 2, 0]].T


def project_points(cam, R, cam_xyz, pts):
    """pts: (N,3) x,y,z in the DSM CRS. Returns u, v, ok (in front and inside the margin)."""
    d = pts - cam_xyz
    ned = np.column_stack([d[:, 1], d[:, 0], -d[:, 2]])
    pc = ned @ R.T
    u, v, front = cam.project(pc)
    mx, my = cam.w * EDGE_MARGIN, cam.h * EDGE_MARGIN
    ok = front & (u >= mx) & (u <= cam.w - 1 - mx) & (v >= my) & (v <= cam.h - 1 - my)
    return u, v, ok


# ================================================================ DSM
class Raster:
    """North-up grid. Cell (r, c) centre: x = x0 + (c+0.5)*px, y = y0 - (r+0.5)*py. NaN = nodata."""

    def __init__(self, arr, x0, y0, px, py):
        self.a = np.asarray(arr, dtype="float64")
        self.x0, self.y0, self.px, self.py = x0, y0, px, py

    def xy(self, r, c):
        return self.x0 + (c + 0.5) * self.px, self.y0 - (r + 0.5) * self.py

    def height(self, x, y):
        """Bilinear interpolation; NaN outside or near nodata."""
        x, y = np.atleast_1d(x).astype(float), np.atleast_1d(y).astype(float)
        fc = (x - self.x0) / self.px - 0.5
        fr = (self.y0 - y) / self.py - 0.5
        c0, r0 = np.floor(fc).astype(int), np.floor(fr).astype(int)
        H, W = self.a.shape
        ok = (c0 >= 0) & (r0 >= 0) & (c0 < W - 1) & (r0 < H - 1)
        out = np.full(x.shape, np.nan)
        if ok.any():
            c, r = c0[ok], r0[ok]
            tx, ty = fc[ok] - c, fr[ok] - r
            a = self.a
            out[ok] = (a[r, c] * (1 - tx) * (1 - ty) + a[r, c + 1] * tx * (1 - ty) +
                       a[r + 1, c] * (1 - tx) * ty + a[r + 1, c + 1] * tx * ty)
        return out


def slope_deg(r):
    gy, gx = np.gradient(r.a, r.py, r.px)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _load_dsm(path, bounds, max_pixels):
    """Read the DSM inside bounds (minx, miny, maxx, maxy), resampled to <= max_pixels
    (max_pixels=None: full resolution).
    Returns (Raster, crs, full_res_sampler)."""
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.windows import Window
    except ImportError:
        raise GCPExtractionError("rasterio is not available in this WebODM install.")

    try:
        src = rasterio.open(path)
    except Exception as e:
        raise GCPExtractionError("Could not open the DSM: {}".format(e))

    with src:
        if src.crs is None:
            raise GCPExtractionError("The DSM has no coordinate reference system.")
        if src.crs.is_geographic:
            raise GCPExtractionError("The DSM is in geographic coordinates (degrees). "
                                     "Reproject it to a projected CRS (e.g. UTM / MTM) first.")
        T = src.transform
        if abs(T.b) > 1e-12 or abs(T.d) > 1e-12:
            raise GCPExtractionError("Rotated DSM rasters are not supported.")

        minx, miny, maxx, maxy = bounds
        c0 = max(0, int(math.floor((minx - T.c) / T.a)))
        c1 = min(src.width, int(math.ceil((maxx - T.c) / T.a)))
        r0 = max(0, int(math.floor((maxy - T.f) / T.e)))
        r1 = min(src.height, int(math.ceil((miny - T.f) / T.e)))
        if c1 - c0 < 3 or r1 - r0 < 3:
            raise GCPExtractionError("The DSM does not cover the area of the images "
                                     "(check that both use the same region / CRS).")
        w, h = c1 - c0, r1 - r0
        scale = 1.0 if max_pixels is None else max(1.0, math.sqrt(w * h / float(max_pixels)))
        ow, oh = max(3, int(math.ceil(w / scale))), max(3, int(math.ceil(h / scale)))
        data = src.read(1, window=Window(c0, r0, w, h), out_shape=(oh, ow),
                        resampling=Resampling.average, masked=True)
        arr = np.ma.filled(data.astype("float64"), np.nan)
        raster = Raster(arr, T.c + c0 * T.a, T.f + r0 * T.e, T.a * w / ow, -T.e * h / oh)
        crs = src.crs

    def sample(xs, ys):
        with rasterio.open(path) as s:
            nod = s.nodata
            vals = np.array([v[0] for v in s.sample(zip(xs, ys), indexes=1)], dtype="float64")
        if nod is not None:
            vals[vals == nod] = np.nan
        return vals

    return raster, crs, sample


def _to_crs(crs, lons, lats):
    from rasterio.warp import transform
    xs, ys = transform("EPSG:4326", crs, list(lons), list(lats))
    return np.array(xs), np.array(ys)


def _crs_string(crs):
    epsg = crs.to_epsg()
    return "EPSG:{}".format(epsg) if epsg else crs.to_proj4()


# ================================================================ candidates & visibility
def covered_lookup(cover, xs, ys):
    """Coverage count for a grid of x (columns) and y (rows) coordinates, nearest preview pixel."""
    H, W = cover.a.shape
    ci = np.floor((xs - cover.x0) / cover.px).astype(int)
    ri = np.floor((cover.y0 - ys) / cover.py).astype(int)
    out = np.zeros((len(ys), len(xs)))
    okc, okr = (ci >= 0) & (ci < W), (ri >= 0) & (ri < H)
    out[np.ix_(okr, okc)] = cover.a[np.ix_(ri[okr], ci[okc])]
    return out


def best_in_cell(win, cell, cover):
    """Flattest full-resolution pixel of win inside cell (minx, miny, maxx, maxy) that enough
    images see. Returns (x, y, z) or None."""
    H, W = win.a.shape
    if H < 3 or W < 3:
        return None
    slope = slope_deg(win)
    xs = win.x0 + (np.arange(W) + 0.5) * win.px
    ys = win.y0 - (np.arange(H) + 0.5) * win.py
    minx, miny, maxx, maxy = cell
    valid = np.isfinite(slope) & (slope <= MAX_SLOPE_DEG)
    valid[0, :] = valid[-1, :] = valid[:, 0] = valid[:, -1] = False     # one-sided gradient
    valid &= ((ys >= miny) & (ys < maxy))[:, None] & ((xs >= minx) & (xs < maxx))[None, :]
    if not valid.any():
        return None
    valid &= covered_lookup(cover, xs, ys) >= MIN_IMAGES_PER_GCP
    if not valid.any():
        return None
    r, c = np.unravel_index(np.argmin(np.where(valid, slope, np.inf)), slope.shape)
    return xs[c], ys[r], float(win.a[r, c])


def occluded(dsm, p, cam, top, step):
    d = cam - p
    horiz = math.hypot(d[0], d[1])
    if horiz < step or d[2] <= 0:
        return False
    t_top = min(1.0, (top - p[2]) / d[2])
    n = int(horiz * t_top / step)
    if n < 2:
        return False
    t = np.linspace(step / horiz, t_top, n)
    hz = dsm.height(p[0] + t * d[0], p[1] + t * d[1])
    rz = p[2] + t * d[2]
    with np.errstate(invalid="ignore"):
        return bool(np.any(hz > rz + OCCLUSION_TOLERANCE_M))


# ================================================================ main
def list_images(folder):
    return sorted(os.path.join(folder, n) for n in os.listdir(folder)
                  if os.path.splitext(n)[1].lower() in IMAGE_EXTS)


def extract_gcps(dsm_path, image_paths, cameras, output_path,
                 load_dsm=_load_dsm, to_crs=_to_crs):
    """
    :param dsm_path: lidar DSM (GeoTIFF, projected CRS)
    :param image_paths: absolute paths of the georeferenced images
    :param cameras: parsed camera parameters JSON
    :param output_path: GCP text file to write
    :return: {"gcp_count", "observation_count", "warnings"}
    """
    warnings = []
    entries = parse_cameras(cameras)

    # --- image metadata
    metas, no_gps = [], []
    for p in image_paths:
        try:
            m = read_image_meta(p)
        except Exception:
            m = None
        (metas.append(m) if m else no_gps.append(os.path.basename(p)))
    if no_gps:
        warnings.append("{} image(s) skipped, no GPS position in EXIF: {}".format(
            len(no_gps), ", ".join(no_gps[:5]) + (" ..." if len(no_gps) > 5 else "")))
    if not metas:
        raise GCPExtractionError("None of the images has a GPS position in its EXIF data.")

    no_att = [m["name"] for m in metas if m["attitude"] is None]
    metas = [m for m in metas if m["attitude"] is not None]
    if no_att:
        warnings.append("{} image(s) skipped, no camera attitude in XMP: {}".format(
            len(no_att), ", ".join(no_att[:5]) + (" ..." if len(no_att) > 5 else "")))
    if not metas:
        raise GCPExtractionError(
            "None of the images has camera yaw/pitch/roll in its XMP metadata (looked for: {}). "
            "Add your tag names to XMP_ATTITUDE_TAGS in gcp_extractor.py.".format(
                ", ".join(t[1] for t in XMP_ATTITUDE_TAGS)))
    srcs = {}
    for m in metas:
        srcs[m["attitude"][3]] = srcs.get(m["attitude"][3], 0) + 1
    warnings.append("Camera attitude from XMP: " + ", ".join(
        "{} ({} images)".format(k, v) for k, v in srcs.items()) + ".")

    cams, mismatch = [], False
    for m in metas:
        e, exact = pick_camera(entries, m["width"], m["height"])
        mismatch |= not exact
        cams.append(Camera(e, m["width"], m["height"]))
    if mismatch:
        warnings.append("Some image sizes don't match the camera parameters; "
                        "the first camera was used for them.")

    lons = np.array([m["lon"] for m in metas])
    lats = np.array([m["lat"] for m in metas])

    # --- coarse read of the whole DSM: gives the CRS and a ground-height estimate
    coarse, crs, _ = load_dsm(dsm_path, (-1e12, -1e12, 1e12, 1e12), 250000)
    xs, ys = to_crs(crs, lons, lats)
    nx, ny = to_crs(crs, lons, lats + 1e-4)                 # true north in grid coords
    convergence = np.degrees(np.arctan2(nx - xs, ny - ys))  # grid bearing of true north

    # --- ground under each image -> footprint radius -> search area
    ground = coarse.height(xs, ys)
    if np.all(np.isnan(ground)):
        raise GCPExtractionError("The images are outside the DSM (no DSM height under any image). "
                                 "Check the DSM CRS and the image GPS positions.")
    ground = np.where(np.isnan(ground), np.nanmedian(ground), ground)
    alts = np.array([m["alt"] for m in metas])
    agl = alts - ground
    if np.nanmedian(agl) <= 1.0:
        raise GCPExtractionError(
            "The image altitudes are at or below the DSM surface (median {:.1f} m above it). "
            "The EXIF GPS altitude and the DSM probably use different vertical datums; "
            "set ALTITUDE_OFFSET_M in gcp_extractor.py.".format(float(np.nanmedian(agl))))
    # --- camera rotation per image (true-north yaw -> grid yaw)
    rots = []
    for i, m in enumerate(metas):
        yaw, pitch, roll, _ = m["attitude"]
        rots.append(world_to_camera_rotation((yaw + convergence[i]) % 360.0, pitch, roll))
    usable = list(range(len(metas)))
    cam_xyz = {i: np.array([xs[i], ys[i], alts[i]]) for i in usable}

    # footprint radius: height above ground x tan(tilt of the view + half the diagonal field of view)
    radius = 0.0
    for i in usable:
        tilt = math.acos(max(-1.0, min(1.0, rots[i][2, 2])))      # viewing direction vs straight down
        reach = min(tilt + math.atan(cams[i].half_diag_tan()), math.radians(80))
        radius = max(radius, agl[i] * math.tan(reach) * 1.1)
    area = (xs.min() - radius, ys.min() - radius, xs.max() + radius, ys.max() + radius)

    target = max(5, int(TARGET_GCPS_PER_IMAGE))
    names = [m["name"] for m in metas]

    # --- coverage: which ground each image sees (light DSM preview, used only to decide where to search)
    prev, crs, _ = load_dsm(dsm_path, area, COVERAGE_PIXELS)
    H, W = prev.a.shape
    gx = prev.x0 + (np.arange(W) + 0.5) * prev.px
    gy = prev.y0 - (np.arange(H) + 0.5) * prev.py
    GX, GY = np.meshgrid(gx, gy)
    ppts = np.column_stack([GX.ravel(), GY.ravel(), prev.a.ravel()])
    fin = np.isfinite(ppts[:, 2])
    sees, count = {}, np.zeros(len(ppts))
    for i in usable:
        ok = np.zeros(len(ppts), bool)
        ok[fin] = project_points(cams[i], rots[i], cam_xyz[i], ppts[fin])[2]
        sees[i] = ok
        count += ok
    cover = Raster(count.reshape(H, W), prev.x0, prev.y0, prev.px, prev.py)
    covered = count >= MIN_IMAGES_PER_GCP
    if not covered.any():
        raise GCPExtractionError("No ground is seen by {} or more images. Check the image positions, "
                                 "altitudes and attitudes.".format(MIN_IMAGES_PER_GCP))

    # --- base grid: a typical image footprint holds about 2 x target cells
    foot = np.array([sees[i].sum() for i in usable], float) * prev.px * prev.py
    typical = float(np.median(foot[foot > 0])) if (foot > 0).any() else float(covered.sum()) * prev.px * prev.py
    side0 = math.sqrt(typical / (2.0 * target))

    def cells_for(mask, side):
        cx, cy = ppts[mask, 0], ppts[mask, 1]
        return set(zip(np.floor((cx - area[0]) / side).astype(int).tolist(),
                       np.floor((cy - area[1]) / side).astype(int).tolist()))

    tried = np.empty((0, 2))
    pad = 2.0

    def search(cells, side):
        """Flattest covered full-resolution point of each cell not already searched."""
        found = []
        for gi, gj in sorted(cells):
            cell = (area[0] + gi * side, area[1] + gj * side,
                    area[0] + (gi + 1) * side, area[1] + (gj + 1) * side)
            if len(tried) and np.any((tried[:, 0] >= cell[0]) & (tried[:, 0] < cell[2]) &
                                     (tried[:, 1] >= cell[1]) & (tried[:, 1] < cell[3])):
                continue                                  # this ground was already searched
            try:
                win, _, _ = load_dsm(dsm_path, (cell[0] - pad, cell[1] - pad,
                                                cell[2] + pad, cell[3] + pad), None)
            except GCPExtractionError:
                continue
            best = best_in_cell(win, cell, cover)
            if best is not None:
                found.append(best)
        return np.array(found).reshape(-1, 3)

    def sightings(pts):
        """For each point: [(u, v, image name)] of the images that see it, frame + occlusion checked."""
        obs = [[] for _ in range(len(pts))]
        in_frame = [[] for _ in range(len(pts))]
        for i in usable:
            u, v, ok = project_points(cams[i], rots[i], cam_xyz[i], pts)
            for j in np.nonzero(ok)[0]:
                in_frame[j].append((i, u[j], v[j]))
        for j, seen in enumerate(in_frame):
            if len(seen) < MIN_IMAGES_PER_GCP:
                continue
            p = pts[j]
            R = OCCLUSION_MAX_DIST_M
            try:
                win, _, _ = load_dsm(dsm_path, (p[0] - R, p[1] - R, p[0] + R, p[1] + R), None)
                top, step = float(np.nanmax(win.a)), max(win.px, win.py)
            except GCPExtractionError:
                win = None
            for i, u, v in seen:
                if win is None or not occluded(win, p, cam_xyz[i], top, step):
                    obs[j].append((u, v, names[i]))
        return obs

    # --- search, then refine the grid inside images that have fewer than `target` GCPs
    accepted = []                                         # (point, sightings)
    per_image = dict((n, 0) for n in names)
    cells, side, level = cells_for(covered, side0), side0, 0
    while True:
        new = search(cells, side)
        tried = np.vstack([tried, new[:, :2]])
        for p, o in zip(new, sightings(new)):
            if len(o) >= MIN_IMAGES_PER_GCP:
                accepted.append((p, o))
                for _, _, n in o:
                    per_image[n] += 1
        short = [i for i in usable if per_image[names[i]] < target]
        if not short or level >= DENSIFY_LEVELS:
            break
        level += 1
        side = side0 / 2 ** level
        mask = np.zeros(len(ppts), bool)
        for i in short:
            mask |= sees[i]
        cells = cells_for(mask & covered, side)

    if not accepted:
        raise GCPExtractionError("No GCP found: no flat ground (slope < {} deg) seen by {} or more images."
                                 .format(MAX_SLOPE_DEG, MIN_IMAGES_PER_GCP))
    pts = np.array([p for p, _ in accepted])
    obs = [o for _, o in accepted]
    short = sorted(n for n in names if per_image[n] < target)
    if short:
        warnings.append("{} image(s) have fewer than {} GCPs (often photos near the ground, over water, "
                        "trees or steep terrain): {}".format(
                            len(short), target, ", ".join(
                                "{} ({})".format(n, per_image[n]) for n in short[:8]) +
                            (" ..." if len(short) > 8 else "")))

    lines, n_gcp = [], 0
    order = sorted(range(len(pts)), key=lambda j: (-pts[j][1], pts[j][0]))   # north->south, west->east
    for j in order:
        if len(obs[j]) < MIN_IMAGES_PER_GCP:
            continue
        n_gcp += 1
        x, y, z = pts[j]
        for u, v, name in sorted(obs[j], key=lambda o: o[2]):
            lines.append("{:.3f} {:.3f} {:.3f} {:.1f} {:.1f} {} gcp_{:03d}".format(
                x, y, z, u, v, name, n_gcp))

    with open(output_path, "w", newline="\n") as f:
        f.write(_crs_string(crs) + "\n")
        for l in lines:
            f.write(l + "\n")

    if n_gcp < 3:
        warnings.append("Only {} GCP(s) found; ODM needs at least 3. Try lowering "
                        "MIN_IMAGES_PER_GCP or raising MAX_SLOPE_DEG.".format(n_gcp))
    if ALTITUDE_OFFSET_M == 0.0:
        warnings.append("Image altitudes were used as-is: make sure the EXIF GPS altitude uses the "
                        "same vertical datum as the DSM (median height above DSM: {:.1f} m).".format(
                            float(np.nanmedian(agl))))

    return {"gcp_count": n_gcp, "observation_count": len(lines), "warnings": warnings}


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 5:
        print(__doc__.strip().splitlines()[-1].strip())
        sys.exit(1)
    dsm_p, img_dir, cam_p, out_p = sys.argv[1:]
    with open(cam_p, encoding="utf-8") as fh:
        cams_json = json.load(fh)
    res = extract_gcps(dsm_p, list_images(img_dir), cams_json, out_p)
    print("{} GCPs, {} observations -> {}".format(res["gcp_count"], res["observation_count"], out_p))
    for w_ in res["warnings"]:
        print("  - " + w_)
