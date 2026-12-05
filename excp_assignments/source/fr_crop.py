"""Remove an embedded 'Fig. N-N ...' title band from the top of a diagram image (the report prints its own caption)
and shrink very large pictures so that the report stays a reasonable size."""
import io
import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
MAX_W = 1800


def crop_title(blob, max_frac=0.10, gap_frac=0.012):
    try:
        im = Image.open(io.BytesIO(blob))
        im.load()
    except MemoryError:
        return blob, 0
    resized = False
    if im.width > MAX_W:
        h = int(im.height * MAX_W / im.width)
        im = im.resize((MAX_W, h), Image.LANCZOS)
        resized = True
    if im.mode not in ('RGB', 'L'):
        im = im.convert('RGB')
    a = np.asarray(im.convert('L'))
    h, w = a.shape
    dark = (a < 140).sum(axis=1) > 0
    lim = int(h * max_frac)
    cut = 0
    rows = np.where(dark[:lim])[0]
    if len(rows):
        start = rows[0]
        if start <= h * 0.06:
            i = start
            while i < lim and dark[i]:
                i += 1
            j = i
            while j < h and not dark[j]:
                j += 1
            if j < h and (j - i) >= gap_frac * h and i < lim and (i - start) <= 0.08 * h:
                c = min(max(i + 2, 0), j - 2)
                if c <= 60 * (w / 2400.0 if resized else 1.0) + 60:
                    cut = c
    if cut == 0 and not resized:
        return blob, 0
    if cut:
        im = im.crop((0, cut, w, h))
    bio = io.BytesIO()
    im.save(bio, 'PNG', optimize=True)
    return bio.getvalue(), cut
