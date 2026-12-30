"""Build the depth-tested orbit and join it to the reversed wide shot."""

from pathlib import Path
import os
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SIZE = (1152, 648)


def project(out):
    """Read only frames 0, 15, ..., 180, even when other test images are present."""
    from PIL import Image

    if sys.byteorder != "little":
        raise RuntimeError("The projection files require a little-endian machine.")
    if (out / "mat.dat").stat().st_size != 181 * 3 * 4 * 4:
        raise ValueError("Expected 181 camera matrices from Blender.")
    with (out / "views.dat").open("wb") as out_file:
        for index in range(0, 181, 15):
            with Image.open(out / "keys" / f"a{index:03d}.png") as image:
                if image.size != SIZE:
                    raise ValueError(f"Lighting key {index} must be {SIZE}.")
                out_file.write(image.convert("RGB").tobytes())

    cxx = os.environ.get("CXX") or shutil.which("g++") or shutil.which("clang++")
    if not cxx:
        raise RuntimeError(
            "Install a C++17 compiler or set CXX to its executable path."
        )
    binary = out / ("project.exe" if os.name == "nt" else "project")
    flags = ["-std=c++17", "-O3"]
    if Path(cxx).name in ("g++", "g++.exe"):
        flags += ["-fopenmp"]
    subprocess.run(
        [cxx, *flags, str(HERE / "reproject.cpp"), "-o", str(binary)], check=True
    )
    (out / "orbit-output").mkdir(exist_ok=True)
    subprocess.run([str(binary)], check=True, cwd=out)


def title_font(preferred):
    if preferred:
        return preferred.resolve(strict=True)
    for filename in (
        "/usr/share/fonts/truetype/liberation2/LiberationSerif-Italic.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf",
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/timesi.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Italic.ttf",
    ):
        if Path(filename).is_file():
            return Path(filename)
    try:
        from matplotlib.font_manager import FontProperties, findfont

        return Path(findfont(FontProperties(family="DejaVu Serif", style="italic")))
    except ImportError as exc:
        raise RuntimeError("Supply an italic .ttf file with --font.") from exc


def finish(movie, out, font, warmup, encode):
    for frame in range(181):
        path = out / "orbit-output" / f"f{frame:03d}.rgb"
        if path.stat().st_size != SIZE[0] * SIZE[1] * 3:
            raise ValueError(f"Invalid frame size: {path}")
    # Use a local, filter-safe font name so spaces and Windows drive letters
    # never enter the FFmpeg expression. No font is distributed with the code.
    src = title_font(font)
    local_font = out / "title.ttf"
    if src.resolve() != local_font.resolve():
        shutil.copyfile(src, local_font)
    title = (HERE / "title.ffscript").read_text(encoding="utf8").strip()
    # For the front of the wide shot, follow entry and then the settling body.
    # These are crop offsets in the 2880-square master. Reframing affects only
    # the camera. At n=0 the crop matches the orbit's projection exactly.
    y = "84+48*(1-cos(PI*clip(n/28.8,0,1)))+217*(1-cos(PI*clip((n-69)/65,0,1)))"
    # Sample both endpoints of 468 frames onto 156 frames. Downsize before
    # buffering the reversal and hold the first image only for PPT preloading.
    hold = 36 if warmup else 0
    reverse = (
        f"[0:v]crop=2880:2160:0:'2*round(({y})/2)',"
        "select='eq(n,round(round(n*155/467)*467/155))',"
        "scale=960:720:flags=lanczos,pad=1280:720:160:0,"
        "fillborders=left=160:right=160:mode=smear,format=yuv420p,setsar=1,"
        "reverse,settb=1/24,setpts=N,fps=24,"
        f"tpad=start_mode=clone:start={hold},trim=end_frame={156 + hold},setpts=PTS-STARTPTS[rewind]"
    )
    join = "[rewind][arc]concat=n=2:v=1:a=0,settb=1/12000,setpts=N*500[out]"
    inputs = [
        "-threads",
        "4",
        "-i",
        movie,
        "-f",
        "image2",
        "-framerate",
        "24",
        "-video_size",
        "1152x648",
        "-pixel_format",
        "rgb24",
        "-c:v",
        "rawvideo",
        "-start_number",
        "0",
        "-i",
        out / "orbit-output/f%03d.rgb",
    ]
    encode(
        out,
        inputs,
        ";".join((reverse, title, join)),
        "ending_warm" if warmup else "ending",
        396 + hold,
        24,
        [156 + hold],
    )
