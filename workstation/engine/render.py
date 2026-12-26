"""Cuts and joins clips, pictures and music into one video with ffmpeg."""
import re
import subprocess
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from PIL import Image

from .diffusion import Cancelled

# The format is always named, never guessed. A playlist dressed up as a video could otherwise
# make ffmpeg open other files on this machine.
FORMATS = {".mp4": "mov", ".webm": "matroska", ".mp3": "mp3", ".wav": "wav", ".m4a": "mov", ".png": "png_pipe"}
MAX_SECONDS = 3600
DURATION = re.compile(r"Duration: (\d+):(\d+):([\d.]+)")
SIZE = re.compile(r"Video:.*?\b(\d{2,5})x(\d{2,5})\b")
FPS = re.compile(r"([\d.]+) fps")
DONE = re.compile(r"out_time_us=(\d+)")


@dataclass
class Clip:
    path: Path
    start: float = 0.0
    end: Optional[float] = None
    seconds: float = 3.0  # how long a picture stays

    @property
    def is_image(self) -> bool:
        return self.path.suffix == ".png"


def _ffmpeg() -> str:
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def _input(path: Path) -> List[str]:
    return ["-protocol_whitelist", "file", "-f", FORMATS[path.suffix], "-i", str(path)]


def probe(path: Path) -> dict:
    """seconds, width, height and fps, as far as the file has them."""
    if path.suffix == ".png":
        with Image.open(path) as image:
            return {"width": image.width, "height": image.height}
    command = [_ffmpeg(), "-hide_banner", *_input(path)]
    text = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=60).stderr.decode("utf-8", "replace")
    length, size, fps = DURATION.search(text), SIZE.search(text), FPS.search(text)
    if not length:
        raise ValueError(f"{path.name} is not a readable {path.suffix[1:]} file.")
    found = {"seconds": int(length[1]) * 3600 + int(length[2]) * 60 + float(length[3])}
    if size:
        found.update(width=int(size[1]), height=int(size[2]))
    if size and fps:
        found["fps"] = float(fps[1])
    return found


def last_frame(path: Path) -> Image.Image:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        target = Path(folder) / "last.png"
        seconds = probe(path)["seconds"]
        command = [_ffmpeg(), "-y", "-ss", str(max(seconds - 1, 0)), *_input(path), "-update", "1", str(target)]
        subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=60)
        if not target.exists():
            raise ValueError("The last picture of this video could not be read.")
        with Image.open(target) as image:
            return image.convert("RGB")


def _plan(clips: List[Clip], width, height, fps, crossfade: float) -> tuple:
    """Returns (filter lines, total seconds, the name of the joined stream)."""
    lengths, facts = [], [probe(c.path) for c in clips]
    for clip, info in zip(clips, facts):
        if clip.is_image:
            lengths.append(max(clip.seconds, 0.1))
            continue
        if "width" not in info:
            raise ValueError(f"{clip.path.name} has no picture.")
        end = min(clip.end or info["seconds"], info["seconds"])
        if end - clip.start < 0.04:
            raise ValueError(f"The chosen part of {clip.path.name} is empty. It lasts {info['seconds']:.1f} seconds.")
        lengths.append(end - clip.start)
    width, height = (int(v) // 2 * 2 for v in (width or facts[0]["width"], height or facts[0]["height"]))
    fps = fps or next((i["fps"] for i in facts if "fps" in i), 24)

    lines = []
    for index, (clip, length) in enumerate(zip(clips, lengths)):
        if clip.is_image:
            cut = f"loop=-1:1,setpts=N/{fps}/TB,trim=duration={length:.3f},"
        elif clip.start or clip.end:
            cut = f"trim=start={clip.start:.3f}:duration={length:.3f},"
        else:
            cut = ""
        lines.append(
            f"[{index}:v]{cut}setpts=PTS-STARTPTS,fps={fps},"  # fps last: setpts forgets the rate, and fading needs it
            f"scale={width}:{height}:force_original_aspect_ratio=decrease,pad={width}:{height}:(ow-iw)/2:(oh-ih)/2,"
            f"setsar=1,format=yuv420p,settb=AVTB[v{index}]"
        )
    fade = min(crossfade, min(lengths) / 2) if len(clips) > 1 else 0
    if fade < 0.05:
        lines.append("".join(f"[v{i}]" for i in range(len(clips))) + f"concat=n={len(clips)}:v=1:a=0[out]")
        return lines, sum(lengths), "out"
    joined, total = "v0", lengths[0]
    for index in range(1, len(clips)):
        lines.append(f"[{joined}][v{index}]xfade=transition=fade:duration={fade:.3f}:offset={total - fade:.3f}[x{index}]")
        joined, total = f"x{index}", total + lengths[index] - fade
    return lines, total, joined


def render(
    clips: List[Clip],
    target: Path,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    fps: Optional[float] = None,
    crossfade: float = 0.0,
    music: Optional[Path] = None,
    on_progress: Callable[[int, int], None] = lambda step, total: None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> None:
    if not clips:
        raise ValueError("Give at least one clip.")
    lines, total, picture = _plan(clips, width, height, fps, crossfade)
    if total > MAX_SECONDS:
        raise ValueError(f"Videos can be up to {MAX_SECONDS // 60} minutes long.")
    command = [_ffmpeg(), "-y", "-hide_banner", "-loglevel", "error", "-nostats", "-progress", "pipe:1"]
    for clip in clips:
        command += _input(clip.path)
    sound = []
    if music:
        command += _input(music)
        lines.append(f"[{len(clips)}:a]apad,atrim=duration={total:.3f},afade=t=out:st={max(total - 1, 0):.3f}:d=1[music]")
        sound = ["-map", "[music]", "-c:a", "aac", "-b:a", "192k"]
    command += [
        "-filter_complex", ";".join(lines), "-map", f"[{picture}]", *sound,
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-movflags", "+faststart", str(target),
    ]

    with tempfile.TemporaryFile() as errors:
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=errors)
        finished = threading.Event()

        def watch():
            while not finished.wait(0.2):
                if is_cancelled():
                    process.kill()

        threading.Thread(target=watch, daemon=True).start()
        try:
            for line in process.stdout:
                done = DONE.search(line.decode("ascii", "ignore"))
                if done:
                    on_progress(min(int(int(done[1]) / 1e4 / total), 99), 100)
        finally:
            finished.set()
            if process.poll() is None and is_cancelled():
                process.kill()
            process.wait()
            process.stdout.close()
        if process.returncode:
            target.unlink(missing_ok=True)
            if is_cancelled():
                raise Cancelled()
            errors.seek(0)
            raise RuntimeError(f"The video could not be made: {errors.read().decode('utf-8', 'replace')[-500:].strip()}")
