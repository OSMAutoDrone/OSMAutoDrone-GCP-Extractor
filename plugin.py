import json
import logging
import os
import string
from functools import wraps

from django.contrib.auth.decorators import login_required
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_GET, require_POST

from app.plugins import PluginBase, Menu, MountPoint

from .gcp_extractor import extract_gcps, GCPExtractionError

logger = logging.getLogger("app.logger")

IMAGE_EXTS = {".jpg", ".jpeg", ".tif", ".tiff", ".png", ".dng"}

# Which files each browser shows. None = folders only.
KIND_EXTS = {
    "dsm": {".tif", ".tiff", ".vrt", ".img"},
    "images": None,
    "camera": {".json"},
    "output": {".txt"},
}

PREVIEW_LINES = 20


def superuser_required(view):
    """The browser exposes the server's filesystem, so admins only."""
    @login_required
    @wraps(view)
    def wrapped(request, *args, **kwargs):
        if not request.user.is_superuser:
            return JsonResponse({"error": "Only administrators can use this tool."}, status=403)
        return view(request, *args, **kwargs)
    return wrapped


def list_images(folder):
    try:
        names = os.listdir(folder)
    except OSError:
        return []
    return sorted(
        os.path.join(folder, n) for n in names
        if os.path.splitext(n)[1].lower() in IMAGE_EXTS and os.path.isfile(os.path.join(folder, n))
    )


def fs_roots():
    if os.name == "nt":
        drives = ["{}:\\".format(d) for d in string.ascii_uppercase if os.path.exists("{}:\\".format(d))]
        return [{"name": d, "path": d, "type": "drive"} for d in drives]
    roots = [{"name": "/", "path": "/", "type": "drive"}]
    home = os.path.expanduser("~")
    if home and home != "/":
        roots.append({"name": "Home ({})".format(home), "path": home, "type": "drive"})
    return roots


def nearest_existing_dir(path):
    p = path
    while p and not os.path.isdir(p):
        parent = os.path.dirname(p)
        if parent == p:
            return ""
        p = parent
    return p


@require_GET
@superuser_required
def browse(request):
    kind = request.GET.get("kind", "")
    if kind not in KIND_EXTS:
        return JsonResponse({"error": "Unknown browser type."}, status=400)
    exts = KIND_EXTS[kind]

    path = request.GET.get("path", "").strip().strip('"')
    selected = None
    if path:
        path = os.path.abspath(os.path.expanduser(path))
        if os.path.isfile(path):
            selected = os.path.basename(path)
            path = os.path.dirname(path)
        else:
            path = nearest_existing_dir(path)

    if not path:
        return JsonResponse({"path": "", "parent": None, "sep": os.sep,
                             "entries": fs_roots(), "image_count": None, "selected": None})

    dirs, files, image_count = [], [], 0
    try:
        with os.scandir(path) as it:
            for e in it:
                if e.name.startswith((".", "$")):
                    continue
                try:
                    is_dir = e.is_dir()
                except OSError:
                    continue
                if is_dir:
                    dirs.append({"name": e.name, "path": e.path, "type": "dir"})
                    continue
                ext = os.path.splitext(e.name)[1].lower()
                if ext in IMAGE_EXTS:
                    image_count += 1
                if exts and ext in exts:
                    files.append({"name": e.name, "path": e.path, "type": "file"})
    except PermissionError:
        return JsonResponse({"error": "Permission denied: {}".format(path)}, status=403)
    except OSError as e:
        return JsonResponse({"error": str(e)}, status=400)

    key = lambda x: x["name"].casefold()
    parent = os.path.dirname(path)
    return JsonResponse({
        "path": path,
        "parent": "" if parent == path else parent,
        "sep": os.sep,
        "entries": sorted(dirs, key=key) + sorted(files, key=key),
        "image_count": image_count,
        "selected": selected,
    })


@require_POST
@superuser_required
def run(request):
    try:
        data = json.loads(request.body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return JsonResponse({"error": "Invalid request."}, status=400)

    def field(name):
        return str(data.get(name) or "").strip().strip('"')

    dsm, images_dir, camera, output = field("dsm"), field("images"), field("camera"), field("output")
    overwrite = bool(data.get("overwrite"))
    errors = {}

    # DSM
    if not dsm:
        errors["dsm"] = "Choose the DSM file."
    elif not os.path.isfile(dsm):
        errors["dsm"] = "File not found."
    elif os.path.splitext(dsm)[1].lower() not in KIND_EXTS["dsm"]:
        errors["dsm"] = "Expected a GeoTIFF (.tif)."

    # Images
    images = []
    if not images_dir:
        errors["images"] = "Choose the folder with the georeferenced images."
    elif not os.path.isdir(images_dir):
        errors["images"] = "Folder not found."
    else:
        images = list_images(images_dir)
        if not images:
            errors["images"] = "No images (.jpg, .tif, .png, .dng) in this folder."

    # Camera parameters
    cameras = None
    if not camera:
        errors["camera"] = "Choose the camera parameters JSON file."
    elif not os.path.isfile(camera):
        errors["camera"] = "File not found."
    else:
        try:
            with open(camera, "r", encoding="utf-8") as f:
                cameras = json.load(f)
            if not isinstance(cameras, dict) or not cameras:
                errors["camera"] = "Expected a JSON object of camera parameters."
        except (ValueError, OSError) as e:
            errors["camera"] = "Could not read JSON: {}".format(e)

    # Output
    if not output:
        errors["output"] = "Choose where to save the GCP file."
    else:
        if not os.path.splitext(output)[1]:
            output += ".txt"
        output = os.path.abspath(output)
        out_dir = os.path.dirname(output)
        if not os.path.isdir(out_dir):
            errors["output"] = "Folder does not exist: {}".format(out_dir)
        elif not os.access(out_dir, os.W_OK):
            errors["output"] = "Folder is not writable."
        elif os.path.isdir(output):
            errors["output"] = "That path is a folder; add a file name."
        elif os.path.exists(output) and not overwrite:
            errors["output"] = "File already exists. Tick “Overwrite” to replace it."

    if errors:
        return JsonResponse({"errors": errors}, status=400)

    try:
        result = extract_gcps(dsm_path=dsm, image_paths=images, cameras=cameras, output_path=output)
    except GCPExtractionError as e:
        return JsonResponse({"error": str(e)}, status=422)
    except Exception as e:
        logger.exception("GCP extraction failed")
        return JsonResponse({"error": "Unexpected error: {}".format(e)}, status=500)

    preview = []
    try:
        with open(output, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= PREVIEW_LINES:
                    break
                preview.append(line.rstrip("\n"))
    except OSError:
        pass

    return JsonResponse({
        "output": output,
        "image_count": len(images),
        "gcp_count": result.get("gcp_count", 0),
        "observation_count": result.get("observation_count", 0),
        "warnings": result.get("warnings", []),
        "preview": preview,
    })


class Plugin(PluginBase):
    def main_menu(self):
        return [Menu("GCP Extractor", self.public_url(""), "fa fa-crosshairs fa-fw")]

    def app_mount_points(self):
        @login_required
        def index(request):
            return render(request, self.template_path("index.html"), {
                "title": "GCP Extractor",
                "base_url": self.public_url(""),
                "is_admin": request.user.is_superuser,
            })

        return [
            MountPoint("$", index),
            MountPoint("browse/$", browse),
            MountPoint("run/$", run),
        ]
