"""Generate a gridded preview PNG with mask rectangle overlay (local equivalent of Colab Cell 2)."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from clip_pipeline.presets import MaskRect, RenderConfig


def parse_rect(spec: str) -> MaskRect:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 4:
        raise ValueError(f"--rect は 'x,y,w,h' の4整数で指定してください: {spec}")
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))


def _load_preview_fonts() -> tuple[object, object]:
    from PIL import ImageFont

    candidates = (
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\meiryob.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    )
    for fp in candidates:
        if Path(fp).is_file():
            return ImageFont.truetype(fp, 18), ImageFont.truetype(fp, 24)
    default = ImageFont.load_default()
    return default, default


def create_mask_preview(
    *,
    video_path: Path,
    output_path: Path,
    timestamp: str = "00:00:10",
    preset_key: str = "IIDX",
    override_rect: MaskRect | None = None,
    config: RenderConfig,
) -> Path:
    from PIL import Image, ImageDraw

    if not video_path.is_file():
        raise FileNotFoundError(f"動画が見つかりません: {video_path}")

    with tempfile.TemporaryDirectory(prefix="clip_preview_") as tmp_dir:
        tmp_frame = Path(tmp_dir) / "frame.png"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            timestamp,
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            str(tmp_frame),
        ]
        res = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if res.returncode != 0 or not tmp_frame.is_file():
            stderr_tail = (res.stderr or "").strip()[-500:]
            raise RuntimeError(f"ffmpeg フレーム抽出失敗: {stderr_tail}")

        base = Image.open(tmp_frame).convert("RGBA")

    w_img, h_img = base.size
    overlay = Image.new("RGBA", (w_img, h_img), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font, font_large = _load_preview_fonts()

    for gx in range(0, w_img, 100):
        draw.line([(gx, 0), (gx, h_img)], fill=(255, 255, 0, 140), width=1)
        if gx > 0:
            draw.rectangle([gx + 2, 2, gx + 58, 24], fill=(0, 0, 0, 180))
            draw.text((gx + 5, 4), str(gx), fill=(255, 255, 0, 255), font=font)

    for gy in range(0, h_img, 100):
        draw.line([(0, gy), (w_img, gy)], fill=(255, 255, 0, 140), width=1)
        if gy > 0:
            draw.rectangle([2, gy + 2, 58, gy + 24], fill=(0, 0, 0, 180))
            draw.text((5, gy + 4), str(gy), fill=(255, 255, 0, 255), font=font)

    rect = override_rect if override_rect is not None else config.mask_presets.get(preset_key)
    if rect is not None:
        rx, ry, rw, rh = rect
        draw.rectangle(
            [rx, ry, rx + rw - 1, ry + rh - 1],
            fill=(255, 0, 0, 90),
            outline=(255, 40, 40, 255),
            width=4,
        )
        label = f"{preset_key}: ({rx}, {ry}, {rw}, {rh})"
        bbox = draw.textbbox((0, 0), label, font=font_large)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        bx = max(10, rx - tw - 24) if rx > tw + 34 else min(w_img - tw - 16, rx + 8)
        by = ry + 10
        draw.rectangle(
            [bx - 8, by - 6, bx + tw + 8, by + th + 6],
            fill=(200, 0, 0, 220),
            outline=(255, 255, 255, 255),
            width=2,
        )
        draw.text((bx, by), label, fill=(255, 255, 255, 255), font=font_large)

    preview = Image.alpha_composite(base, overlay).convert("RGB")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    preview.save(output_path)
    return output_path
