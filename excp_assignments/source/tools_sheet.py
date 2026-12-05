import sys, glob, os
from PIL import Image
d = sys.argv[1]; out = sys.argv[2]; cols = int(sys.argv[3]) if len(sys.argv) > 3 else 5
files = sorted(glob.glob(os.path.join(d, "p*.png")))
th = []
for f in files:
    im = Image.open(f).convert("RGB")
    im.thumbnail((420, 420))
    th.append(im)
w = max(i.width for i in th); h = max(i.height for i in th)
rows = (len(th) + cols - 1) // cols
sheet = Image.new("RGB", (cols * (w + 8), rows * (h + 8)), "#888")
for k, im in enumerate(th):
    sheet.paste(im, ((k % cols) * (w + 8) + 4, (k // cols) * (h + 8) + 4))
sheet.save(out)
print(sheet.size, len(th))
