"""Static, offline companions to the interactive FiftyOne App."""
from PIL import Image, ImageDraw, ImageFont, ImageOps

from antplan import PALETTE


def panel(sample, classes, layers=(), *, focus=None, width=490, height=380):
    """Draw boxes from the actual imported detections, never the published overlay."""
    with Image.open(sample.filepath) as image:
        view = ImageOps.contain(image.convert('RGB'), (width, height), Image.Resampling.LANCZOS)
    draw = ImageDraw.Draw(view, 'RGBA')
    for layer in layers:
        field = sample[layer]
        if field is None:
            continue
        colors = dict(zip(classes[layer], PALETTE[layer], strict=True))
        for obj in field.detections:
            if focus and obj.label not in focus:
                continue
            x, y, w, h = obj.bounding_box
            box = (x * view.width, y * view.height, (x + w) * view.width, (y + h) * view.height)
            color = focus[obj.label] if focus else colors[obj.label]
            draw.rectangle(box, fill=color + ('40' if layer == 'rooms' else '55'),
                           outline=color, width=3 if focus else 2)
    return view


def sheet(tiles, columns=2, size=(490, 380)):
    """Lay out labeled PIL images with their original aspect ratio."""
    w, h = size
    gap, banner = 16, 39
    rows = (len(tiles) + columns - 1) // columns
    canvas = Image.new('RGB', (columns * (w + gap) + gap, rows * (h + banner + gap) + gap), '#eef2f5')
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=17)
    for cell, (name, image) in enumerate(tiles):
        row, col = divmod(cell, columns)
        x, y = gap + col * (w + gap), gap + row * (h + banner + gap)
        pen.rectangle((x, y, x + w, y + h + banner), fill='white')
        pen.text((x + 12, y + 10), name, fill='#152f44', font=font)
        canvas.paste(image, (x + (w - image.width) // 2, y + banner + (h - image.height) // 2))
    return canvas
