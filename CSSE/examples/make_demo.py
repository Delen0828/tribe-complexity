"""Create original, synthetic demo images and an opaque-ID manifest."""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    media = directory / "media"
    media.mkdir(parents=True, exist_ok=True)

    face = Image.new("RGB", (400, 300), "#ddd2c3")
    draw = ImageDraw.Draw(face)
    draw.ellipse((110, 38, 290, 262), fill="#a96746", outline="#442318", width=5)
    for x in (161, 239):
        draw.ellipse((x - 21, 111, x + 21, 137), fill="#fff4e5")
        draw.ellipse((x - 8, 112, x + 8, 134), fill="#282624")
    draw.line([(201, 125), (184, 179), (207, 179)], fill="#442318", width=5)
    draw.arc((156, 155, 245, 219), 15, 165, fill="#442318", width=5)
    face.save(media / "a.png")

    place = Image.new("RGB", (400, 300), "#b3d6e5")
    draw = ImageDraw.Draw(place)
    draw.polygon([(0, 154), (80, 60), (169, 165), (272, 42), (400, 159), (400, 300), (0, 300)],
                 fill="#546776")
    draw.polygon([(0, 182), (400, 171), (400, 300), (0, 300)], fill="#7b944d")
    draw.polygon([(231, 184), (258, 184), (334, 300), (166, 300)], fill="#e0cda5")
    draw.rectangle((82, 149, 160, 216), fill="#ecddb2")
    draw.polygon([(71, 158), (122, 111), (172, 158)], fill="#973f39")
    draw.rectangle((110, 177, 136, 216), fill="#5b4a3c")
    place.save(media / "b.png")

    (directory / "stimuli.csv").write_text(
        "stimulus_id,modality,media_path\ns001,image,media/a.png\ns002,image,media/b.png\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
