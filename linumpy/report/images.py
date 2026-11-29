"""Prepare the pictures of the report: smaller, as JPEG, several at a time.

The previews the pipeline writes are PNG files of 0.3 to 2 MB. A run of 60
slices has about 200 of them, and bundled as they are the report weighs 75 MB.
Each picture is stored twice here: a thumbnail for the page and a larger copy
that opens on a click. The originals stay in the output folder of the run.
"""

from linumpy.config.threads import thread_budget

import base64
import io
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

    from linumpy.report.collect import RunData

THUMB_WIDTH = 360
FULL_WIDTH = 1600
OVERVIEW_WIDTH = 2000
#: Width of the volume pictures when they are put in the page itself, which they make heavier.
EMBEDDED_WIDTH = 1400


@dataclass
class ImageSet:
    """The pictures of a report.

    ``urls`` maps a picture key to ``(thumbnail, full)`` addresses the page
    can use. ``files`` holds the files to write next to the page, by relative
    path; it is empty when the pictures are embedded in the page.
    """

    urls: dict[str, tuple[str, str]] = field(default_factory=dict)
    files: dict[str, bytes] = field(default_factory=dict)


def encode_jpeg(path: Path, max_width: int, quality: int = 82) -> bytes:
    """Return the picture at ``path`` as a JPEG no wider than ``max_width``."""
    from PIL import Image

    with Image.open(path) as picture:
        picture.load()
        if picture.mode not in ("RGB", "L"):
            flat = Image.new("RGB", picture.size, (0, 0, 0))
            rgba = picture.convert("RGBA")
            flat.paste(rgba, mask=rgba.split()[-1])
            picture = flat
        if picture.width > max_width:
            height = max(1, round(picture.height * max_width / picture.width))
            picture = picture.resize((max_width, height), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        picture.save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def _data_uri(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def build(data: RunData, per_slice: bool = True, embed: bool = False, workers: int | None = None) -> ImageSet:
    """Encode the pictures of a run.

    Parameters
    ----------
    data : RunData
        The run. Its volume pictures and the previews of its slices are used.
    per_slice : bool
        Include the previews of every slice. Without them only the pictures of
        the whole volume are prepared.
    embed : bool
        Put the pictures in the page as data URIs. Otherwise they are returned
        as files under ``img/``.
    workers : int, optional
        Pictures encoded at the same time. Defaults to the thread budget of
        the task, at most 8.

    Returns
    -------
    ImageSet
        Addresses for the page, and the files when they are not embedded.
    """
    overview_width = EMBEDDED_WIDTH if embed else OVERVIEW_WIDTH
    jobs: list[tuple[str, Path, int, bool]] = [
        (f"overview/{key}", path, overview_width, False) for key, path in data.images.items()
    ]
    if per_slice:
        for sid, record in data.slices.items():
            for kind, path in record.images.items():
                jobs.append((f"{kind}/z{sid:02d}", path, FULL_WIDTH, True))

    def encode(job: tuple[str, Path, int, bool]) -> tuple[str, bytes | None, bytes | None]:
        key, path, width, with_thumb = job
        try:
            full = encode_jpeg(path, width)
            thumb = encode_jpeg(path, THUMB_WIDTH, quality=78) if with_thumb else None
        except OSError, ValueError:
            return key, None, None
        return key, full, thumb

    count = thread_budget(8) if workers is None else max(1, int(workers))
    if count > 1 and len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=count) as pool:
            encoded = list(pool.map(encode, jobs))
    else:
        encoded = [encode(job) for job in jobs]

    out = ImageSet()
    for key, full, thumb in encoded:
        if full is None:
            continue
        if embed:
            address = _data_uri(full)
            out.urls[key] = (_data_uri(thumb) if thumb else address, address)
            continue
        out.files[f"img/{key}.jpg"] = full
        thumb_path = f"img/{key}.jpg"
        if thumb:
            thumb_path = f"img/{key}.t.jpg"
            out.files[thumb_path] = thumb
        out.urls[key] = (thumb_path, f"img/{key}.jpg")
    return out
