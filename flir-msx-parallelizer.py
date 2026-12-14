#!/usr/bin/env python
# coding: utf-8

import os
import sys
import io
import json
import base64
import argparse
import webbrowser
from datetime import datetime
import cv2
import struct
from pathlib import Path


import numpy as np
from PIL import Image, ImageTk, ImageChops, ImageFilter, ImageDraw, ExifTags
from scipy.ndimage import label, center_of_mass

try:
    import tkinter as tk
    from tkinter import ttk, colorchooser
except ImportError:
    print("\n[ERROR] 'tkinter' is not installed on your system.")
    print("On Ubuntu/Debian Linux, install it with:")
    print("    sudo apt update && sudo apt install python3-tk\n")
    sys.exit(1)


# Add script directory to sys.path so local 'flyr' package works without pip install
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
LOCAL_FLYR_DIR = os.path.join(SCRIPT_DIR, "flyr")

if os.path.isdir(LOCAL_FLYR_DIR) and SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

try:
    import flyr
except ImportError:
    print("\n[ERROR] The 'flyr' library is not installed and no local 'flyr/' folder was found.")
    print("Please install it via pip:")
    print("    pip install flyr\n")
    sys.exit(1)



# --- CONFIGURATION ---
DEFAULT_IMAGE_PATH = "FLIR_20250806_014908_376.jpg"
DEFAULT_OUTPUT_DIR = None  # None = save outputs in the same directory as the input image
SAVE_STANDALONE_IMAGES = False  # False = generate only the self-contained .html report

def parse_cli_arguments():
    """Parses command-line arguments and prints usage help if no image path is provided."""
    is_jupyter = any("ipykernel" in a.lower() for a in sys.argv)
    clean_args = [
        a for a in sys.argv[1:]
        if not a.endswith(".json") and "ipykernel" not in a.lower()
    ]

    parser = argparse.ArgumentParser(
        prog="flir_msx_paralizator.py",
        description="FLIR MSX Paralizator - Dual-Lens Optical/Thermal Parallax Calibrator & Self-Contained HTML Report Generator",
        epilog="Example: python flir_msx_paralizator.py path/to/FLIR_001.jpg -o ./reports --save-images"
    )
    parser.add_argument(
        "image",
        nargs="?" if is_jupyter else None,
        default=DEFAULT_IMAGE_PATH if is_jupyter else None,
        help="Path to the input radiometric FLIR JPEG file"
    )
    parser.add_argument(
        "-o", "--output",
        default=DEFAULT_OUTPUT_DIR,
        help="Output directory (defaults to the same folder as the input image)"
    )
    parser.add_argument(
        "--save-images",
        action="store_true",
        default=SAVE_STANDALONE_IMAGES,
        help="Also save standalone JPG/PNG layers alongside the interactive HTML report"
    )

    # If launched from CLI without any arguments, display full help message and exit
    if not is_jupyter and len(clean_args) == 0:
        parser.print_help()
        sys.exit(0)

    args = parser.parse_args(clean_args)
    input_path = args.image

    if not input_path or not os.path.exists(input_path):
        print(f"\n[ERROR] Input file not found: {input_path}\n")
        parser.print_help()
        sys.exit(1)

    base_name = os.path.splitext(os.path.basename(input_path))[0]
    output_dir = args.output if args.output is not None else os.path.dirname(os.path.abspath(input_path))
    return input_path, output_dir, base_name, args.save_images
    
#*******************************************************************************************************************************

def read_flir_fff(jpg_path):
    """Return FFF payload assembled from FLIR APP1 JPEG segments."""
    raw = Path(jpg_path).read_bytes()
    chunks = []
    pos = 0

    while True:
        pos = raw.find(b"\xff\xe1", pos)
        if pos < 0 or pos + 4 > len(raw):
            break

        segment_length = int.from_bytes(raw[pos + 2:pos + 4], "big")
        payload = raw[pos + 4:pos + 2 + segment_length]

        # FLIR APP1 header: "FLIR\0" + version + chunk number + chunk count
        if payload.startswith(b"FLIR\x00"):
            chunks.append(payload[8:])

        pos += 2 + segment_length

    if not chunks:
        raise ValueError("FLIR APP1 segment not found")

    fff_data = b"".join(chunks)
    if not fff_data.startswith(b"FFF\x00"):
        raise ValueError("Invalid FFF header")

    return fff_data


def read_flir_pip_record(jpg_path):
    """Read PiP record 0x002a: Real2IR, OffsetX and OffsetY."""
    fff_data = read_flir_fff(jpg_path)

    # 0x18: record directory offset, 0x1c: record count, both big-endian
    directory_offset = int.from_bytes(fff_data[0x18:0x1c], "big")
    entry_count = int.from_bytes(fff_data[0x1c:0x20], "big")

    for index in range(entry_count):
        entry_start = directory_offset + 32 * index
        entry = fff_data[entry_start:entry_start + 32]

        if len(entry) < 32:
            break

        record_type = int.from_bytes(entry[0:2], "big")
        if record_type != 0x002A:
            continue

        record_offset = int.from_bytes(entry[12:16], "big")
        record_length = int.from_bytes(entry[16:20], "big")
        record = fff_data[record_offset:record_offset + record_length]

        if len(record) < 8:
            raise ValueError("PiP record is too short")

        real2ir = struct.unpack_from("<f", record, 0)[0]
        offset_x = struct.unpack_from("<h", record, 4)[0]
        offset_y = struct.unpack_from("<h", record, 6)[0]

        return real2ir, offset_x, offset_y

    raise ValueError("PiP record 0x002a not found")


class FlirEngine:
    """Handles FLIR radiometric unpacking, palette rendering, and binary cutoff masks."""
    
    def __init__(self, thermogram):
        self.thermogram = thermogram
        opt_raw = thermogram.optical
        self.opt_base = (
            Image.fromarray(opt_raw.astype(np.uint8)).convert("RGB")
            if isinstance(opt_raw, np.ndarray)
            else opt_raw.convert("RGB")
        )
        self.opt_full = self.opt_base.copy()
        self.opt_w, self.opt_h = self.opt_full.size
        self.temp_c = thermogram.celsius.copy()
        self.ir_h, self.ir_w = self.temp_c.shape
        self.min_t = float(np.min(self.temp_c))
        self.max_t = float(np.max(self.temp_c))
        self.rotation_deg = 0
        self.cache_ir = {}

    def apply_optical_adjustments(self, brightness=1.0, contrast=1.0, use_clahe=False):
        """Updates self.opt_full with current rotation, CLAHE boost, brightness, and contrast."""
        from PIL import ImageEnhance
        img = self.opt_base
        if self.rotation_deg == 90:
            img = img.transpose(Image.Transpose.ROTATE_270)
        elif self.rotation_deg == 180:
            img = img.transpose(Image.Transpose.ROTATE_180)
        elif self.rotation_deg == 270:
            img = img.transpose(Image.Transpose.ROTATE_90)

        if use_clahe:
            # Wyrównanie kontrastu na kanale jasności (LAB), aby zachować naturalne kolory RGB
            lab = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
            l = clahe.apply(l)
            img = Image.fromarray(cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2RGB))

        if abs(brightness - 1.0) > 0.01:
            img = ImageEnhance.Brightness(img).enhance(brightness)
        if abs(contrast - 1.0) > 0.01:
            img = ImageEnhance.Contrast(img).enhance(contrast)

        self.opt_full = img
        self.opt_w, self.opt_h = self.opt_full.size


    def rotate_all_90(self, clockwise=True, brightness=1.0, contrast=1.0):
        """Rotates both optical image and thermal matrix by +/- 90 degrees."""
        self.rotation_deg = (self.rotation_deg + (90 if clockwise else 270)) % 360
        k = -1 if clockwise else 1  # np.rot90 k=1 is CCW, k=-1 is CW
        self.temp_c = np.rot90(self.temp_c, k=k)
        self.ir_h, self.ir_w = self.temp_c.shape
        self.cache_ir.clear()  # Clear cached renders so they re-render rotated
        self.apply_optical_adjustments(brightness, contrast)

    def get_ir_image(self, palette_name, cutoff_enabled=False, cutoff_temp=50.0, hide_below=False, color_low=(255, 255, 255), color_high=(255, 0, 0)):
        # 1. Binary Cutoff Mode (Two-State Threshold: sharp split without intermediate colors)
        if cutoff_enabled:
            is_hot = self.temp_c >= cutoff_temp
            rgb = np.zeros((self.ir_h, self.ir_w, 3), dtype=np.uint8)
            for c in range(3):
                rgb[:, :, c] = np.where(is_hot, color_high[c], color_low[c]).astype(np.uint8)

            if hide_below:
                alpha_mask = np.where(is_hot, 255, 0).astype(np.uint8)
                return Image.fromarray(rgb, mode="RGB"), Image.fromarray(alpha_mask, mode="L")
            return Image.fromarray(rgb, mode="RGB"), None

        # 2. Custom 2-Color Continuous Gradient across full range
        if palette_name == "2-color-gradient":
            denom = max(0.1, self.max_t - self.min_t)
            norm = np.clip((self.temp_c - self.min_t) / denom, 0.0, 1.0)
            rgb = np.zeros((self.ir_h, self.ir_w, 3), dtype=np.uint8)
            for c in range(3):
                rgb[:, :, c] = (color_low[c] * (1.0 - norm) + color_high[c] * norm).astype(np.uint8)
            return Image.fromarray(rgb, mode="RGB"), None

        # 3. Standard flyr palettes ('ORIGINAL' maps to 'embedded' palette stored inside the FLIR file)
        flyr_pal = "embedded" if palette_name == "ORIGINAL" else palette_name
        if palette_name not in self.cache_ir:
            try:
                ir_raw = self.thermogram.render_pil(palette=flyr_pal, edge_emphasis=0.0)
            except Exception:
                ir_raw = self.thermogram.render_pil(palette="inferno", edge_emphasis=0.0)

            pil_ir = (
                Image.fromarray(ir_raw.astype(np.uint8)).convert("RGB")
                if isinstance(ir_raw, np.ndarray)
                else ir_raw.convert("RGB")
            )
            if self.rotation_deg == 90:
                pil_ir = pil_ir.transpose(Image.Transpose.ROTATE_270)
            elif self.rotation_deg == 180:
                pil_ir = pil_ir.transpose(Image.Transpose.ROTATE_180)
            elif self.rotation_deg == 270:
                pil_ir = pil_ir.transpose(Image.Transpose.ROTATE_90)

            self.cache_ir[palette_name] = pil_ir
            
            
        # W FlirEngine.get_ir_image (przed sekcją 3):
        if palette_name == "clahe-mono":
            ir_norm = cv2.normalize(self.temp_c, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
            clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(6, 6))
            eq = clahe.apply(ir_norm)
            return Image.fromarray(eq, mode="L").convert("RGB"), None

        return self.cache_ir[palette_name], None


def get_temperature_at_cursor(engine, state, cursor_pos, preview_scale):
    """Returns temperature [°C] and IR sensor pixel coordinates under the magnifier crosshair."""
    cx = int(cursor_pos["x"] / preview_scale)
    cy = int(cursor_pos["y"] / preview_scale)
    ir_x0, ir_y0 = state["x"].get(), state["y"].get()
    ir_w_px = max(1, int(engine.opt_w * state["sx"].get()))
    ir_h_px = max(1, int(engine.opt_h * state["sy"].get()))

    if ir_x0 <= cx < ir_x0 + ir_w_px and ir_y0 <= cy < ir_y0 + ir_h_px:
        ix = min(engine.ir_w - 1, max(0, int(((cx - ir_x0) / ir_w_px) * engine.ir_w)))
        iy = min(engine.ir_h - 1, max(0, int(((cy - ir_y0) / ir_h_px) * engine.ir_h)))
        return float(engine.temp_c[iy, ix]), (ix, iy)
    return None, None


def create_colorbar_image(engine, state, height_px, bar_width=32, total_width=105):
    """Generates a vertical temperature legend matching the active palette and range."""
    temps = np.linspace(engine.max_t, engine.min_t, height_px).reshape(height_px, 1)
    c_low, c_high = state["c_low"], state["c_high"]

    if state["iso_on"].get():
        is_hot = temps >= state["iso_temp"].get()
        rgb = np.zeros((height_px, 1, 3), dtype=np.uint8)
        for c in range(3):
            low_col = 45 if state["hide_below"].get() else c_low[c]
            rgb[:, :, c] = np.where(is_hot, c_high[c], low_col).astype(np.uint8)
        grad_strip = Image.fromarray(np.repeat(rgb, bar_width, axis=1), mode="RGB")
    elif state["palette"].get() == "2-color-gradient":
        denom = max(0.1, engine.max_t - engine.min_t)
        norm = np.clip((temps - engine.min_t) / denom, 0.0, 1.0)
        rgb = np.zeros((height_px, 1, 3), dtype=np.uint8)
        for c in range(3):
            rgb[:, :, c] = (c_low[c] * (1.0 - norm) + c_high[c] * norm).astype(np.uint8)
        grad_strip = Image.fromarray(np.repeat(rgb, bar_width, axis=1), mode="RGB")
    else:
        ir_sample, _ = engine.get_ir_image(state["palette"].get())
        flat_t = engine.temp_c.flatten()
        flat_rgb = np.array(ir_sample).reshape(-1, 3)
        sort_idx = np.argsort(flat_t)
        indices = np.clip(np.searchsorted(flat_t[sort_idx], temps.flatten()), 0, len(flat_rgb) - 1)
        col_rgb = flat_rgb[sort_idx][indices].reshape(height_px, 1, 3)
        grad_strip = Image.fromarray(np.repeat(col_rgb, bar_width, axis=1), mode="RGB")

    legend = Image.new("RGB", (total_width, height_px), (25, 25, 25))
    legend.paste(grad_strip, (10, 0))
    draw = ImageDraw.Draw(legend)
    draw.rectangle([10, 0, 10 + bar_width - 1, height_px - 1], outline=(180, 180, 180), width=1)

    for i in range(6):
        frac = i / 5.0
        y = int(frac * (height_px - 16)) + 2
        val = engine.max_t - frac * (engine.max_t - engine.min_t)
        draw.line([(10 + bar_width, y + 6), (10 + bar_width + 5, y + 6)], fill=(220, 220, 220), width=1)
        draw.text((10 + bar_width + 8, y), f"{val:.1f}°C", fill=(240, 240, 240))

    if state["iso_on"].get() and engine.min_t <= state["iso_temp"].get() <= engine.max_t:
        frac_cut = (engine.max_t - state["iso_temp"].get()) / max(0.1, engine.max_t - engine.min_t)
        y_cut = int(frac_cut * (height_px - 1))
        draw.line([(6, y_cut), (10 + bar_width + 6, y_cut)], fill=(0, 255, 0), width=2)

    return legend


def attach_legend_to_image(engine, img, state):
    """Appends the right-side colorbar legend to an image so both outputs share identical dimensions."""
    bw, bh = img.size
    legend_w = max(105, int(bw * 0.11))
    bar_w = max(30, int(legend_w * 0.30))
    legend_img = create_colorbar_image(engine, state, bh, bar_width=bar_w, total_width=legend_w)
    combined = Image.new("RGB", (bw + legend_w, bh), (25, 25, 25))
    combined.paste(img, (0, 0))
    combined.paste(legend_img, (bw, 0))
    return combined


def compose_layer(engine, base_img, res_mult, state):
    """Composites the calibrated IR layer (with optional MSX edges) over the optical image."""
    bw, bh = base_img.size
    ir_src, iso_mask = engine.get_ir_image(
        state["palette"].get(), state["iso_on"].get(), state["iso_temp"].get(),
        state["hide_below"].get(), state["c_low"], state["c_high"]
    )
    tw = max(10, int(bw * state["sx"].get()))
    th = max(10, int(bh * state["sy"].get()))
    px = int(state["x"].get() * res_mult)
    py = int(state["y"].get() * res_mult)

    interp = Image.Resampling.NEAREST if state["iso_on"].get() else Image.Resampling.BICUBIC
    ir_resized = ir_src.resize((tw, th), interp)

    if state["edges"].get() > 0.05:
        crop_opt = Image.new("RGB", (tw, th), (128, 128, 128))
        crop_opt.paste(base_img, (-px, -py))
        gray = crop_opt.convert("L")
        blur = gray.filter(ImageFilter.GaussianBlur(radius=1.2))
        diff = 128.0 + (np.array(gray, dtype=np.float32) - np.array(blur, dtype=np.float32)) * state["edges"].get()
        edge_img = Image.fromarray(np.clip(diff, 0, 255).astype(np.uint8), mode="L").convert("RGB")
        ir_resized = ImageChops.overlay(ir_resized, edge_img)

    overlay_rgba = Image.new("RGBA", (bw, bh), (0, 0, 0, 0))
    ir_rgba = ir_resized.convert("RGBA")

    if iso_mask is not None:
        m_res = iso_mask.resize((tw, th), Image.Resampling.NEAREST)
        m_np = (np.array(m_res, dtype=np.float32) * state["alpha"].get()).astype(np.uint8)
        ir_rgba.putalpha(Image.fromarray(m_np, mode="L"))
    else:
        ir_rgba.putalpha(int(255 * state["alpha"].get()))

    overlay_rgba.paste(ir_rgba, (px, py))
    return Image.alpha_composite(base_img.convert("RGBA"), overlay_rgba).convert("RGB")


def render_magnifier(engine, state, cursor_pos, preview_scale, mag_size=210):
    """Renders a 1:1 full-resolution zoomed crop centered at the mouse cursor."""
    zoom = state["mag_zoom"].get()
    half_src = (mag_size // 2) // zoom
    src_box = half_src * 2

    cx = int(cursor_pos["x"] / preview_scale)
    cy = int(cursor_pos["y"] / preview_scale)
    left, top = cx - half_src, cy - half_src

    crop_opt = Image.new("RGB", (src_box, src_box), (30, 30, 30))
    crop_opt.paste(engine.opt_full, (-left, -top))

    ir_src, iso_mask = engine.get_ir_image(
        state["palette"].get(), state["iso_on"].get(), state["iso_temp"].get(),
        state["hide_below"].get(), state["c_low"], state["c_high"]
    )
    tw = max(10, int(engine.opt_w * state["sx"].get()))
    th = max(10, int(engine.opt_h * state["sy"].get()))
    interp = Image.Resampling.NEAREST if state["iso_on"].get() else Image.Resampling.BICUBIC
    ir_full_res = ir_src.resize((tw, th), interp)

    layer = Image.new("RGBA", (src_box, src_box), (0, 0, 0, 0))
    ir_rgba = ir_full_res.convert("RGBA")
    if iso_mask is not None:
        m_res = iso_mask.resize((tw, th), Image.Resampling.NEAREST)
        ir_rgba.putalpha(Image.fromarray((np.array(m_res, dtype=np.float32) * state["alpha"].get()).astype(np.uint8), mode="L"))
    else:
        ir_rgba.putalpha(int(255 * state["alpha"].get()))

    layer.paste(ir_rgba, (state["x"].get() - left, state["y"].get() - top))
    mag_comp = Image.alpha_composite(crop_opt.convert("RGBA"), layer).convert("RGB")
    mag_comp = mag_comp.resize((mag_size, mag_size), Image.Resampling.NEAREST)

    draw = ImageDraw.Draw(mag_comp)
    mid = mag_size // 2
    draw.line([(mid - 12, mid), (mid + 12, mid)], fill=(0, 255, 0), width=1)
    draw.line([(mid, mid - 12), (mid, mid + 12)], fill=(0, 255, 0), width=1)
    return mag_comp

def estimate_initial_alignment(thermogram, optical_width, optical_height, jpg_path=None):
    """Estimate optical-to-thermal alignment from FLIR PiP metadata."""
    thermal_height, thermal_width = thermogram.celsius.shape

    def fallback():
        scale_x = 0.75
        scale_y = scale_x * (thermal_height / thermal_width) / (optical_height / optical_width)
        position_x = int((optical_width - optical_width * scale_x) / 2)
        position_y = int((optical_height - optical_height * scale_y) / 2)
        print("[AUTO-ALIGN] PiP metadata missing, using 0.75 centered fallback")
        return position_x, position_y, scale_x, scale_y

    if not jpg_path:
        return fallback()

    try:
        real2ir, offset_x, offset_y = read_flir_pip_record(jpg_path)
    except Exception as error:
        print(f"[AUTO-ALIGN] Failed to read PiP metadata: {error}")
        return fallback()

    if real2ir <= 0:
        return fallback()

    scale_x = 1.0 / real2ir if real2ir >= 1.0 else real2ir
    scale_y = scale_x * (thermal_height / thermal_width) / (optical_height / optical_width)

    # PiP offsets are in thermal pixels, so convert them to optical pixels
    pixel_scale = optical_width / thermal_width
    center_x = optical_width / 2.0 + offset_x * pixel_scale
    center_y = optical_height / 2.0 + offset_y * pixel_scale

    position_x = int(round(center_x - optical_width * scale_x / 2.0))
    position_y = int(round(center_y - optical_height * scale_y / 2.0))

    print(
        f"[AUTO-ALIGN] Real2IR={real2ir:.6f}, "
        f"Offset=({offset_x},{offset_y}) -> "
        f"x={position_x}, y={position_y}, "
        f"sx={scale_x:.4f}, sy={scale_y:.4f}"
    )

    return position_x, position_y, scale_x, scale_y
    
    
def draw_spot_markers(img, engine, state, res_mult=1.0):
    """Draws user-placed thermal spot markers onto a PIL image."""
    markers = state.get("markers", [])
    if not markers:
        return img

    out = img.copy()
    draw = ImageDraw.Draw(out)
    ir_x0 = state["x"].get() * res_mult
    ir_y0 = state["y"].get() * res_mult
    ir_w_px = engine.opt_w * state["sx"].get() * res_mult
    ir_h_px = engine.opt_h * state["sy"].get() * res_mult

    # Scale marker visual size nicely between preview and full-res output
    r = max(5, int(6 * res_mult))
    pad = max(2, int(3 * res_mult))

    for idx, (u, v) in enumerate(markers, start=1):
        ix = min(engine.ir_w - 1, max(0, int(u * engine.ir_w)))
        iy = min(engine.ir_h - 1, max(0, int(v * engine.ir_h)))
        temp_val = float(engine.temp_c[iy, ix])

        px = int(ir_x0 + u * ir_w_px)
        py = int(ir_y0 + v * ir_h_px)
        label_txt = f"Sp{idx}: {temp_val:.1f}°C"

        # Crosshair + circle
        draw.ellipse([px - r, py - r, px + r, py + r], outline=(0, 255, 0), width=max(1, int(2 * res_mult)))
        draw.line([(px - r - 4, py), (px + r + 4, py)], fill=(0, 255, 0), width=max(1, int(res_mult)))
        draw.line([(px, py - r - 4), (px, py + r + 4)], fill=(0, 255, 0), width=max(1, int(res_mult)))

        # Dark badge with crisp white text next to crosshair
        tx, ty = px + r + 6, py - r - 4
        bbox = draw.textbbox((tx, ty), label_txt)
        draw.rectangle([bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad], fill=(15, 15, 15), outline=(0, 230, 118))
        draw.text((tx, ty), label_txt, fill=(255, 255, 255))

    return out

# In[3]:


def run_ir_calibrator(thermogram, out_optical_path, out_composed_path, source_path):
    """Launches the interactive Tkinter GUI for optical-to-thermal alignment."""
    # === [1] ENGINE & VIEWPORT INITIALIZATION ===
    engine = FlirEngine(thermogram)
    opt_w, opt_h = engine.opt_w, engine.opt_h
    calibration_result = {}

    init_scale = min(1.0, 740 / opt_h)
    view = {
        "scale": init_scale,
        "w": int(opt_w * init_scale),
        "h": int(opt_h * init_scale),
        "opt_prev": engine.opt_full.resize((int(opt_w * init_scale), int(opt_h * init_scale)), Image.Resampling.LANCZOS)
    }

    palettes = [
        "ORIGINAL", "turbo", "clahe-mono", "inferno", "plasma", "magma", "jet", "hot",
        "viridis", "rainbow", "cividis", "copper", "grayscale",
        "grayscale-inverted", "2-color-gradient"
    ]

    # === [2] MAIN WINDOW & STATE VARIABLES ===
    root = tk.Tk()
    root.title("FLIR Calibrator: Drag & Drop + Magnifier + Optical Tools")
    root.lift()
    root.attributes("-topmost", True)
    root.focus_force()
    root.after(800, lambda: root.attributes("-topmost", False))

    init_x, init_y, init_sx, init_sy = estimate_initial_alignment(thermogram, opt_w, opt_h, source_path)
    state = {
        "x": tk.IntVar(value=init_x), "y": tk.IntVar(value=init_y),
        "sx": tk.DoubleVar(value=init_sx), "sy": tk.DoubleVar(value=init_sy),
        "alpha": tk.DoubleVar(value=0.65), "edges": tk.DoubleVar(value=0.0),
        "palette": tk.StringVar(value="ORIGINAL"), "mag_zoom": tk.IntVar(value=2),
        "iso_on": tk.BooleanVar(value=False), "hide_below": tk.BooleanVar(value=False),
        "iso_temp": tk.DoubleVar(value=round((engine.min_t + engine.max_t) / 2, 1)),
        "c_low": (255, 255, 255), "c_high": (255, 0, 0),
        "opt_bright": tk.DoubleVar(value=1.0), "opt_contr": tk.DoubleVar(value=1.0),
        "opt_clahe": tk.BooleanVar(value=False),
        "markers": [],
    }
    cursor_pos = {"x": view["w"] // 2, "y": view["h"] // 2}

    # === [3] 4-COLUMN LAYOUT FRAMES ===
    f_img = tk.Frame(root, bg="black"); f_img.pack(side=tk.LEFT, padx=(8, 0), pady=8)
    lbl_img = tk.Label(f_img, cursor="fleur"); lbl_img.pack()

    f_leg = tk.Frame(root, bg="#191919"); f_leg.pack(side=tk.LEFT, padx=(0, 8), pady=8)
    lbl_legend = tk.Label(f_leg, bg="#191919"); lbl_legend.pack()

    f_mid = tk.Frame(root, width=220); f_mid.pack(side=tk.LEFT, fill=tk.Y, padx=6, pady=8)
    f_ctrl = tk.Frame(root, width=290); f_ctrl.pack(side=tk.RIGHT, fill=tk.Y, padx=8, pady=8)

    # === [4] MAGNIFIER & SPOT THERMOMETER (COLUMN 3) ===
    tk.Label(f_mid, text="MAGNIFIER (1:1 Detail)", font=("Arial", 10, "bold")).pack(pady=(0, 4))
    lbl_mag = tk.Label(f_mid, bg="black", width=210, height=210, relief=tk.SUNKEN, bd=2); lbl_mag.pack()
    lbl_spot_temp = tk.Label(f_mid, text="Spot: --.- °C", font=("Arial", 11, "bold"), fg="#d32f2f", bg="#eeeeee", relief=tk.RIDGE, pady=4)
    lbl_spot_temp.pack(fill=tk.X, pady=4)

    def update_mag():
        img_tk = ImageTk.PhotoImage(render_magnifier(engine, state, cursor_pos, view["scale"]))
        lbl_mag.img_tk = img_tk; lbl_mag.configure(image=img_tk)
        t_val, ir_xy = get_temperature_at_cursor(engine, state, cursor_pos, view["scale"])
        lbl_spot_temp.configure(
            text=f"Spot: {t_val:.2f} °C ({ir_xy[0]},{ir_xy[1]})" if t_val is not None else "Spot: Outside IR zone",
            fg="#b71c1c" if t_val is not None else "gray"
        )

    f_zoom = tk.Frame(f_mid); f_zoom.pack(pady=2)
    for z in (1, 2, 4):
        tk.Radiobutton(f_zoom, text=f"{z}x", variable=state["mag_zoom"], value=z, command=update_mag).pack(side=tk.LEFT, padx=4)

    lbl_info = tk.Label(f_mid, text="", font=("Consolas", 8), fg="#1565c0", justify=tk.LEFT); lbl_info.pack(anchor="w", pady=8)
    tk.Label(f_mid, text="Shortcuts:\n• Arrows = 1px | Shift = 10px\n• PgUp/PgDn = Palette", font=("Arial", 8), fg="gray", justify=tk.LEFT).pack(anchor="w")

    # === [5] REFRESH & MOUSE HANDLERS ===
    def refresh_all(*args):
        comp_prev = compose_layer(engine, view["opt_prev"], view["scale"], state)
        comp_prev = draw_spot_markers(comp_prev, engine, state, res_mult=view["scale"])
        img_tk = ImageTk.PhotoImage(comp_prev)
        lbl_img.img_tk = img_tk; lbl_img.configure(image=img_tk)
        leg_tk = ImageTk.PhotoImage(create_colorbar_image(engine, state, view["h"], bar_width=28, total_width=95))
        lbl_legend.img_tk = leg_tk; lbl_legend.configure(image=leg_tk)
        lbl_info.configure(
            text=f"Pos X:   {state['x'].get()} px\nPos Y:   {state['y'].get()} px\n"
                 f"Scale X: {state['sx'].get():.4f}\nScale Y: {state['sy'].get():.4f}\n"
                 f"Opacity: {int(state['alpha'].get()*100)}%\nRange:   {engine.min_t:.1f}..{engine.max_t:.1f} °C"
        )
        update_mag()

    drag = {"x": 0, "y": 0, "vx": 0, "vy": 0, "moved": False}
    lbl_img.bind("<Motion>", lambda e: (cursor_pos.update({"x": e.x, "y": e.y}), update_mag()))
    lbl_img.bind("<ButtonPress-1>", lambda e: drag.update({"x": e.x, "y": e.y, "vx": state["x"].get(), "vy": state["y"].get(), "moved": False}))

    def on_drag(e):
        cursor_pos.update({"x": e.x, "y": e.y})
        if abs(e.x - drag["x"]) >= 4 or abs(e.y - drag["y"]) >= 4:
            drag["moved"] = True
        if drag["moved"]:
            state["x"].set(drag["vx"] + int((e.x - drag["x"]) / view["scale"]))
            state["y"].set(drag["vy"] + int((e.y - drag["y"]) / view["scale"]))
            refresh_all()

    def on_release(e):
        if drag["moved"]:
            return  # It was a drag, do not place/remove a marker
        # Convert click position to normalized IR coordinates (u, v in 0..1)
        cx, cy = e.x / view["scale"], e.y / view["scale"]
        ir_x0, ir_y0 = state["x"].get(), state["y"].get()
        ir_w_px = max(1.0, engine.opt_w * state["sx"].get())
        ir_h_px = max(1.0, engine.opt_h * state["sy"].get())
        if ir_x0 <= cx <= ir_x0 + ir_w_px and ir_y0 <= cy <= ir_y0 + ir_h_px:
            u_click = (cx - ir_x0) / ir_w_px
            v_click = (cy - ir_y0) / ir_h_px
            # Check if user clicked near an existing marker -> remove it
            for i, (mu, mv) in enumerate(state["markers"]):
                dist_px = ((mu - u_click) * ir_w_px * view["scale"])**2 + ((mv - v_click) * ir_h_px * view["scale"])**2
                if dist_px <= 16**2:
                    state["markers"].pop(i)
                    refresh_all()
                    return
            # Otherwise add a new marker
            state["markers"].append((round(u_click, 5), round(v_click, 5)))
            refresh_all()
    lbl_img.bind("<B1-Motion>", on_drag)
    lbl_img.bind("<ButtonRelease-1>", on_release)

    def on_wheel(e):
        step = 0.01 if (getattr(e, "num", None) == 4 or getattr(e, "delta", 0) > 0) else -0.01
        state["sx"].set(max(0.2, min(1.5, round(state["sx"].get() + step, 3))))
        state["sy"].set(max(0.2, min(1.5, round(state["sy"].get() + step, 3))))
        refresh_all()

    for ev in ("<MouseWheel>", "<Button-4>", "<Button-5>"):
        lbl_img.bind(ev, on_wheel)

    # === [7] TABBED CONTROL PANEL (COLUMN 4) ===
    notebook = ttk.Notebook(f_ctrl)
    notebook.pack(fill=tk.BOTH, expand=True)
    tab_ir, tab_opt = tk.Frame(notebook), tk.Frame(notebook)
    notebook.add(tab_ir, text="1. IR & Align")
    notebook.add(tab_opt, text="2. Optical & Rotate")

    def add_slider(parent, label_txt, var, f, t, res, cmd=None):
        tk.Label(parent, text=label_txt, font=("Arial", 8, "bold")).pack(anchor="w", pady=(2, 0))
        tk.Scale(parent, variable=var, from_=f, to=t, resolution=res, orient=tk.HORIZONTAL, length=250, command=cmd or refresh_all).pack(anchor="w")

    # --- TAB 1: IR & ALIGNMENT CONTROLS ---
    add_slider(tab_ir, "Position X [px]:", state["x"], -int(opt_w * 0.6), int(opt_w * 0.9), 1)
    add_slider(tab_ir, "Position Y [px]:", state["y"], -int(opt_h * 0.6), int(opt_h * 0.9), 1)
    add_slider(tab_ir, "Scale X (Width):", state["sx"], 0.20, 1.50, 0.005)
    add_slider(tab_ir, "Scale Y (Height):", state["sy"], 0.20, 1.50, 0.005)
    add_slider(tab_ir, "IR Opacity (Alpha):", state["alpha"], 0.0, 1.0, 0.02)
    add_slider(tab_ir, "MSX Edges (0 = off):", state["edges"], 0.0, 6.0, 0.1)

    tk.Label(tab_ir, text="Palette:", font=("Arial", 8, "bold")).pack(anchor="w", pady=(4, 1))
    f_pal = tk.Frame(tab_ir); f_pal.pack(anchor="w")

    def step_pal(d):
        idx = palettes.index(state["palette"].get()) if state["palette"].get() in palettes else 0
        state["palette"].set(palettes[(idx + d) % len(palettes)]); refresh_all()

    tk.Button(f_pal, text="-", width=3, command=lambda: step_pal(-1)).pack(side=tk.LEFT)
    cb = ttk.Combobox(f_pal, textvariable=state["palette"], values=palettes, state="readonly", width=18)
    cb.pack(side=tk.LEFT, padx=3); cb.bind("<<ComboboxSelected>>", refresh_all)
    tk.Button(f_pal, text="+", width=3, command=lambda: step_pal(1)).pack(side=tk.LEFT)

    tk.Checkbutton(tab_ir, text="Binary Cutoff Mode (Sharp 2-Color Split)", variable=state["iso_on"], font=("Arial", 8, "bold"), fg="#b71c1c", command=refresh_all).pack(anchor="w", pady=(6, 0))
    tk.Checkbutton(tab_ir, text="Make 'Below Cutoff' Transparent", variable=state["hide_below"], font=("Arial", 8), command=refresh_all).pack(anchor="w")
    add_slider(tab_ir, "Cutoff Threshold [°C]:", state["iso_temp"], round(engine.min_t, 1), round(engine.max_t, 1), 0.2)

    f_cols = tk.Frame(tab_ir); f_cols.pack(anchor="w", pady=3)
    tk.Button(tab_ir, text="Clear All Spot Markers", width=26, command=lambda: (state["markers"].clear(), refresh_all())).pack(anchor="w", pady=(4, 0))
    def pick_color(key, btn):
        c = colorchooser.askcolor(initialcolor=state[key])[0]
        if c:
            state[key] = tuple(int(v) for v in c)
            btn.configure(bg="#%02x%02x%02x" % state[key]); refresh_all()

    b1 = tk.Button(f_cols, text="Below Color (Low)", bg="#ffffff", width=14, font=("Arial", 8), command=lambda: pick_color("c_low", b1))
    b1.pack(side=tk.LEFT, padx=(0, 4))
    b2 = tk.Button(f_cols, text="Above Color (High)", bg="#ff0000", fg="white", width=14, font=("Arial", 8), command=lambda: pick_color("c_high", b2))
    b2.pack(side=tk.LEFT)
    
    def toggle_vision_boost():
        is_on = state["opt_clahe"].get()
        # Włącza/wyłącza CLAHE na obrazie optycznym oraz przełącza paletę na clahe-mono / ORIGINAL
        engine.apply_optical_adjustments(state["opt_bright"].get(), state["opt_contr"].get(), use_clahe=is_on)
        view["opt_prev"] = engine.opt_full.resize((view["w"], view["h"]), Image.Resampling.LANCZOS)
        state["palette"].set("clahe-mono" if is_on else "ORIGINAL")
        refresh_all()

    tk.Checkbutton(
        tab_ir,
        text="Align Helper: Boost Optical & IR Contrast (CLAHE)",
        variable=state["opt_clahe"],
        font=("Arial", 8, "bold"),
        fg="#1565c0",
        command=toggle_vision_boost
    ).pack(anchor="w", pady=(6, 2))


    # --- TAB 2: OPTICAL ENHANCEMENT & 90-DEG ROTATION ---
    def update_optical_only(*args):
        engine.apply_optical_adjustments(state["opt_bright"].get(), state["opt_contr"].get())
        view["opt_prev"] = engine.opt_full.resize((view["w"], view["h"]), Image.Resampling.LANCZOS)
        refresh_all()

    def do_rotate(clockwise):
        old_w, old_h = engine.opt_w, engine.opt_h
        old_x, old_y = state["x"].get(), state["y"].get()
        old_sx, old_sy = state["sx"].get(), state["sy"].get()
        ir_w_px = old_w * old_sx
        ir_h_px = old_h * old_sy

        engine.rotate_all_90(clockwise, state["opt_bright"].get(), state["opt_contr"].get())

        if clockwise:
            new_x = int(round(old_h - (old_y + ir_h_px)))
            new_y = int(round(old_x))
            state["markers"] = [(round(1.0 - v, 5), round(u, 5)) for (u, v) in state["markers"]]
        else:
            new_x = int(round(old_y))
            new_y = int(round(old_w - (old_x + ir_w_px)))
            state["markers"] = [(round(v, 5), round(1.0 - u, 5)) for (u, v) in state["markers"]]

        state["sx"].set(old_sy)
        state["sy"].set(old_sx)
        state["x"].set(new_x)
        state["y"].set(new_y)

        view["scale"] = min(1.0, 740 / engine.opt_h)
        view["w"], view["h"] = int(engine.opt_w * view["scale"]), int(engine.opt_h * view["scale"])
        view["opt_prev"] = engine.opt_full.resize((view["w"], view["h"]), Image.Resampling.LANCZOS)
        refresh_all()

    tk.Label(tab_opt, text="Orientation (Optical + IR):", font=("Arial", 9, "bold")).pack(anchor="w", pady=(10, 4))
    f_rot = tk.Frame(tab_opt); f_rot.pack(anchor="w", pady=4)
    tk.Button(f_rot, text="Rotate -90° (CCW)", width=15, command=lambda: do_rotate(False)).pack(side=tk.LEFT, padx=(0, 6))
    tk.Button(f_rot, text="Rotate +90° (CW)", width=15, command=lambda: do_rotate(True)).pack(side=tk.LEFT)

    tk.Label(tab_opt, text="Optical Image Enhancement:", font=("Arial", 9, "bold")).pack(anchor="w", pady=(14, 4))
    add_slider(tab_opt, "Optical Brightness:", state["opt_bright"], 0.2, 2.5, 0.05, cmd=update_optical_only)
    add_slider(tab_opt, "Optical Contrast:", state["opt_contr"], 0.2, 2.5, 0.05, cmd=update_optical_only)

    def reset_optical():
        state["opt_bright"].set(1.0); state["opt_contr"].set(1.0); update_optical_only()

    tk.Button(tab_opt, text="Reset Brightness & Contrast", width=26, command=reset_optical).pack(anchor="w", pady=10)

    # === [8] KEYBOARD SHORTCUTS ===
    def on_key(e):
        step = 10 if (e.state & 0x0001) else 1
        if e.keysym == "Left": state["x"].set(state["x"].get() - step); refresh_all()
        elif e.keysym == "Right": state["x"].set(state["x"].get() + step); refresh_all()
        elif e.keysym == "Up": state["y"].set(state["y"].get() - step); refresh_all()
        elif e.keysym == "Down": state["y"].set(state["y"].get() + step); refresh_all()
        elif e.keysym == "Prior": step_pal(-1)
        elif e.keysym == "Next": step_pal(1)

    for k in ("<Left>", "<Right>", "<Up>", "<Down>", "<Prior>", "<Next>"):
        root.bind(k, on_key)

    # === [9] SAVE OUTPUTS & RETURN CALIBRATION DATA ===
    def save_and_close():
        if out_optical_path:
            attach_legend_to_image(engine, engine.opt_full, state).save(out_optical_path, quality=95)
            print(f"Saved optical + legend:  {out_optical_path}")
        if out_composed_path:
            comp = compose_layer(engine, engine.opt_full, 1.0, state)
            comp = draw_spot_markers(comp, engine, state, res_mult=1.0)
            attach_legend_to_image(engine, comp, state).save(out_composed_path, quality=95)
            print(f"Saved composed + legend: {out_composed_path}")

        calibration_result.update({
            "x": state["x"].get(), "y": state["y"].get(),
            "sx": state["sx"].get(), "sy": state["sy"].get(),
            "ow": engine.opt_w, "oh": engine.opt_h,
            "opt_img": engine.opt_full,
            "temp_c": engine.temp_c,
            "rot": engine.rotation_deg,
            "edges": state["edges"].get(),
            "alpha": state["alpha"].get(), "pal": state["palette"].get(),
            "iso": state["iso_on"].get(), "hide": state["hide_below"].get(),
            "cut": state["iso_temp"].get(),
            "c1": "#%02x%02x%02x" % state["c_low"],
            "c2": "#%02x%02x%02x" % state["c_high"],
            "markers": list(state["markers"]),
        })
        print(f"Saved optical + legend:  {out_optical_path}\nSaved composed + legend: {out_composed_path}")
        root.destroy()

    tk.Button(f_ctrl, text="GENERATE HTML REPORT & CLOSE", bg="#2e7d32", fg="white", font=("Arial", 9, "bold"), pady=6, command=save_and_close).pack(fill=tk.X, pady=(6, 0))

    refresh_all()
    root.mainloop()
    return calibration_result


# In[4]:


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{background:#121212;color:#f0f0f0;font-family:system-ui,sans-serif;display:flex;flex-direction:column;align-items:center;min-height:100vh;padding:8px;user-select:none;overflow-x:hidden}
.top{position:relative;display:flex;flex-wrap:wrap;align-items:center;justify-content:center;gap:10px;width:100%;margin-bottom:8px;background:#1a1a1a;border:1px solid #2c2c2c;padding:6px 12px;border-radius:6px;z-index:20}
h2{font-size:1rem;font-weight:600}.ts{background:#111;border:1px solid #333;color:#00e676;font:0.8rem monospace;padding:2px 7px;border-radius:4px}
.grp{display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-size:0.84rem}
label.sw{display:flex;align-items:center;gap:4px;cursor:pointer;font-weight:500}
label.sw input{accent-color:#00e676;width:14px;height:14px;cursor:pointer}
.btn{background:#263238;color:#fff;border:1px solid #455a64;padding:4px 9px;border-radius:4px;font:600 0.8rem system-ui;cursor:pointer}
.btn:hover{background:#37474f}.btn.act{background:#00e676;color:#111;border-color:#00e676}
.bdl{background:#1565c0;border-color:#1e88e5}.bdl:hover{background:#1976d2}
.panel{display:none;flex-wrap:wrap;align-items:center;justify-content:center;gap:12px;width:100%;margin-bottom:8px;background:#1e1e1e;border:1px solid #383838;padding:8px 12px;border-radius:6px;font-size:0.82rem}
.panel.open{display:flex}
.panel select,.panel input[type=number]{background:#111;color:#fff;border:1px solid #444;padding:3px 6px;border-radius:4px}
.panel input[type=range]{width:90px;accent-color:#00e676;vertical-align:middle}
.panel input[type=color]{width:28px;height:22px;border:none;background:none;cursor:pointer;vertical-align:middle}
.menu{display:none;position:absolute;top:42px;right:12px;background:#1e1e1e;border:1px solid #444;border-radius:6px;padding:8px;box-shadow:0 8px 25px #000;z-index:50;min-width:250px;flex-direction:column;gap:5px}
.menu.open{display:flex}
.menu a,.menu button{display:block;text-align:left;text-decoration:none;background:#2a2a2a;color:#eee;padding:6px 9px;border-radius:4px;font-size:0.82rem;border:1px solid #383838;cursor:pointer}
.menu a:hover,.menu button:hover{background:#383838;color:#00e676}
.menu button.self{background:#00695c;color:#fff;font-weight:700;border-color:#00897b}
.menu button.all{background:#2e7d32;color:#fff;font-weight:700;text-align:center;border:none;margin-top:2px}
.stg{display:flex;flex-direction:column;align-items:stretch}
.box{position:relative;overflow:hidden;border-left:2px solid #333;border-right:2px solid #333;cursor:crosshair}
.ib{display:block;max-width:94vw;max-height:66vh;width:auto;height:auto;pointer-events:none}
.io{position:absolute;inset:0;width:100%;height:100%;object-fit:contain;clip-path:inset(0 0% 0 0);pointer-events:none}
.ln{position:absolute;top:0;bottom:0;left:100%;width:2px;background:#ff5252;box-shadow:0 0 6px #000;transform:translateX(-50%);pointer-events:none;z-index:5}
.ln-t{background:#40c4ff;z-index:6}
.dock{position:relative;height:36px;background:#1c1c1c;border:2px solid #333;cursor:ew-resize;display:flex;align-items:center}
.dk-top{border-bottom:1px solid #2b2b2b;border-radius:6px 6px 0 0}
.dk-bot{border-top:1px solid #2b2b2b;border-radius:0 0 6px 6px}
.trk{position:absolute;left:0;right:0;bottom:6px;height:4px;background:#2e2e2e;z-index:1}
.fl{position:absolute;inset:0 auto 0 0;width:100%;background:rgba(64,196,255,0.45)}
.fl-t{background:rgba(255,82,82,0.45)}
.hd{position:absolute;top:50%;left:100%;transform:translate(-50%,-50%);width:42px;height:22px;background:#ff5252;color:#111;border-radius:11px;display:flex;align-items:center;justify-content:center;font-weight:700;font-size:13px;box-shadow:0 2px 8px #000;pointer-events:none;z-index:3}
.hd-t{background:#40c4ff;color:#fff}
.dk-lbl{position:absolute;top:2px;left:10px;font:700 9px system-ui;color:#aaa;pointer-events:none;letter-spacing:0.6px;z-index:2;text-shadow:0 1px 2px #000}
.bdg{position:absolute;top:8px;padding:3px 7px;background:rgba(0,0,0,0.65);font:600 11px system-ui;border-radius:4px;pointer-events:none}
.bl{left:8px;border-left:3px solid #40c4ff}.br{right:112px;border-right:3px solid #ff5252}
.pin{position:absolute;transform:translate(-50%,-50%);pointer-events:none;z-index:4;display:none}
.pdot{width:11px;height:11px;border-radius:50%;border:2px solid #fff;box-shadow:0 0 5px #000;margin:0 auto}
.plbl{margin-top:2px;padding:1px 4px;border-radius:3px;font:700 11px monospace;white-space:nowrap;box-shadow:0 1px 4px #000}
.pmax .pdot{background:#ff1744}.pmax .plbl{background:rgba(183,28,28,0.9);color:#fff}
.pmin .pdot{background:#00b0ff}.pmin .plbl{background:rgba(1,87,155,0.9);color:#fff}
#tip{position:fixed;display:none;background:rgba(15,15,15,0.92);color:#fff;border:1px solid #00e676;padding:4px 8px;border-radius:4px;font:700 13px monospace;pointer-events:none;z-index:99;box-shadow:0 3px 10px #000}
</style></head><body>
<div class="top" id="top">
  <h2>__TITLE__</h2><span class="ts">__CAPTURE_TIME__</span>
  <div class="grp">
    <label class="sw" style="color:#ff8a80"><input type="checkbox" id="sMax">Max (__T_MAX__°C ±1°)</label>
    <label class="sw" style="color:#80d8ff"><input type="checkbox" id="sMin">Min (__T_MIN__°C ±1°)</label>
    <button class="btn" id="bCust">&#x1F3A8; Customize</button>
    <button class="btn" id="bExp">&#x26F6; Max Fit</button>
    <button class="btn bdl" id="bDl">&#x2B07; Save Files</button>
  </div>
  <div class="menu" id="mn">
    <button class="self" id="bSaveHtml">&#x1F4BE; Save Updated HTML Report (.html)</button>
    <button id="bSaveCur">&#x1F5BC; Download Current View (.jpg)</button>
    <a href="__DATA_ORIG__" download="__BASE___0_original_flir.jpg">1. Original FLIR (.jpg)</a>
    <a href="__DATA_OPT_RAW__" download="__BASE___3_optical_raw.jpg">2. Pure Optical (.jpg)</a>
    <a href="__DATA_IR_RAW__" download="__BASE___4_thermal_raw.png">3. Pure Thermal IR (.png)</a>
    <a href="__DATA_CSV__" download="__BASE___5_temperatures.csv">4. Temperatures (.csv)</a>
    <button class="all" id="bAll">Download All Raw Files</button>
  </div>
</div>
<div class="panel" id="pnl">
  <span>Palette: <select id="cPal"><option value="ORIGINAL">ORIGINAL</option><option value="turbo">Turbo</option><option value="inferno">Inferno</option><option value="plasma">Plasma</option><option value="magma">Magma</option><option value="jet">Jet</option><option value="hot">Hot</option><option value="viridis">Viridis</option><option value="rainbow">Rainbow</option><option value="cividis">Cividis</option><option value="copper">Copper</option><option value="grayscale">White Hot</option><option value="grayscale-inverted">Black Hot</option><option value="2-color-gradient">2-Color Gradient</option></select>
  <span>Opacity: <input type="range" id="cAlp" min="0" max="1" step="0.02"></span>
  <span>Edges: <input type="range" id="cEdg" min="0" max="6" step="0.1"></span>
  <label class="sw" style="color:#ff8a80"><input type="checkbox" id="cIso"> Binary Cutoff</label>
  <label class="sw"><input type="checkbox" id="cHide"> Transparent Below</label>
  <span>Cutoff °C: <input type="number" id="cCut" step="0.5" style="width:62px"></span>
  <span>Low: <input type="color" id="cC1"> High: <input type="color" id="cC2"></span>
</div>
<div class="stg">
  <div class="dock dk-top" id="dkT" title="Drag left to strip Optical layer (reveal Pure IR)"><span class="dk-lbl">STRIP OPTICAL &rarr; PURE IR</span><div class="trk"><div class="fl fl-t" id="flT"></div></div><div class="hd hd-t" id="hdT">&#8596;</div></div>
  <div class="box" id="box"><canvas class="ib" id="cvBase"></canvas><canvas class="io" id="cvPure"></canvas><canvas class="io" id="cvIr"></canvas><span class="bdg bl">THERMAL IR</span><span class="bdg br">OPTICAL</span><div class="ln ln-t" id="lnT"></div><div class="ln" id="lnB"></div></div>
  <div class="dock dk-bot" id="dkB" title="Drag left to strip IR layer (reveal Pure Optical)"><span class="dk-lbl">STRIP IR &rarr; PURE OPTICAL</span><div class="trk"><div class="fl" id="flB"></div></div><div class="hd" id="hdB">&#8596;</div></div>
</div><div id="tip"></div><img id="srcOpt" src="__DATA_OPT_RAW__" style="display:none">
<script id="cfgScript">const IR=__JSON_PAYLOAD__;</script>"""


HTML_TEMPLATE = HTML_TEMPLATE + r"""
<script>
const g=id=>document.getElementById(id),box=g('box'),dkT=g('dkT'),dkB=g('dkB'),cvB=g('cvBase'),cvP=g('cvPure'),cvI=g('cvIr'),lnT=g('lnT'),lnB=g('lnB'),hdT=g('hdT'),hdB=g('hdB'),flT=g('flT'),flB=g('flB'),tip=g('tip'),mn=g('mn'),pnl=g('pnl'),optImg=g('srcOpt');
let dragMode=0,maxF=0,pTop=100,pBot=100;
g('cPal').value=IR.cfg.pal; g('cAlp').value=IR.cfg.alpha; g('cEdg').value=IR.cfg.edges||0; g('cIso').checked=IR.cfg.iso;
g('cHide').checked=IR.cfg.hide; g('cCut').value=IR.cfg.cut; g('cC1').value=IR.cfg.c1; g('cC2').value=IR.cfg.c2;
const hex2rgb=h=>[parseInt(h.slice(1,3),16),parseInt(h.slice(3,5),16),parseInt(h.slice(5,7),16)];
const STOPS={ORIGINAL:IR.origStops,inferno:[[0,0,4],[87,16,110],[188,55,84],[249,142,9],[252,255,164]],plasma:[[13,8,135],[126,3,168],[204,71,120],[248,149,64],[240,249,33]],magma:[[0,0,4],[81,18,124],[183,55,121],[252,137,97],[252,253,191]],turbo:[[48,18,59],[40,188,235],[164,252,60],[251,126,33],[122,4,3]],jet:[[0,0,143],[0,255,255],[255,255,0],[255,0,0],[128,0,0]],hot:[[10,0,0],[180,0,0],[255,180,0],[255,255,255]],viridis:[[68,1,84],[59,82,139],[33,145,140],[94,201,98],[253,231,37]],rainbow:[[150,0,90],[0,0,200],[0,255,0],[255,255,0],[255,0,0]],cividis:[[0,34,78],[66,77,107],[124,123,120],[187,175,113],[254,232,56]],copper:[[0,0,0],[98,62,39],[199,125,79],[255,199,127]],grayscale:[[0,0,0],[255,255,255]],'grayscale-inverted':[[255,255,255],[0,0,0]]};
function sampleColor(norm){const c1=hex2rgb(IR.cfg.c1),c2=hex2rgb(IR.cfg.c2);if(IR.cfg.pal==='2-color-gradient')return[c1[0]+(c2[0]-c1[0])*norm,c1[1]+(c2[1]-c1[1])*norm,c1[2]+(c2[2]-c1[2])*norm];const st=STOPS[IR.cfg.pal]||STOPS.inferno,pos=norm*(st.length-1),idx=Math.min(st.length-2,Math.floor(pos)),f=pos-idx;return[st[idx][0]+(st[idx+1][0]-st[idx][0])*f,st[idx][1]+(st[idx+1][1]-st[idx][1])*f,st[idx][2]+(st[idx+1][2]-st[idx][2])*f]}
function drawLegend(ctx,x0,y0,w,h){ctx.fillStyle='#191919';ctx.fillRect(x0,y0,w,h);const bx=x0+10,bw=Math.max(24,Math.floor(w*0.28)),c1=hex2rgb(IR.cfg.c1),c2=hex2rgb(IR.cfg.c2);for(let y=0;y<h;y++){const t=IR.maxT-(y/(h-1))*(IR.maxT-IR.minT),col=IR.cfg.iso?((t>=IR.cfg.cut)?c2:(IR.cfg.hide?[45,45,45]:c1)):sampleColor(Math.max(0,Math.min(1,(t-IR.minT)/Math.max(0.1,IR.maxT-IR.minT))));ctx.fillStyle=`rgb(${col[0]|0},${col[1]|0},${col[2]|0})`;ctx.fillRect(bx,y0+y,bw,1)}ctx.strokeStyle='#aaa';ctx.strokeRect(bx,y0,bw,h);ctx.fillStyle='#eee';ctx.font='bold 12px monospace';for(let i=0;i<6;i++){const fr=i/5,yy=y0+Math.floor(fr*(h-16))+12,val=IR.maxT-fr*(IR.maxT-IR.minT);ctx.fillText(`${val.toFixed(1)}°C`,bx+bw+6,yy)}if(IR.cfg.iso&&IR.cfg.cut>=IR.minT&&IR.cfg.cut<=IR.maxT){const yc=y0+Math.floor(((IR.maxT-IR.cfg.cut)/Math.max(0.1,IR.maxT-IR.minT))*h);ctx.fillStyle='#00e676';ctx.fillRect(bx-4,yc,bw+8,2)}}
function drawMarkers(ctx,ow,oh){(IR.spotMarkers||[]).forEach((m,idx)=>{const ix=Math.min(IR.w-1,Math.max(0,Math.floor(m.u*IR.w))),iy=Math.min(IR.h-1,Math.max(0,Math.floor(m.v*IR.h))),tv=IR.t[iy*IR.w+ix],px=IR.px+m.u*ow*IR.sx,py=IR.py+m.v*oh*IR.sy,lbl=`Sp${idx+1}: ${tv.toFixed(1)}°C`;ctx.strokeStyle='#00e676';ctx.lineWidth=2;ctx.beginPath();ctx.arc(px,py,7,0,6.28);ctx.moveTo(px-12,py);ctx.lineTo(px+12,py);ctx.moveTo(px,py-12);ctx.lineTo(px,py+12);ctx.stroke();ctx.font='bold 14px monospace';const tw=ctx.measureText(lbl).width;ctx.fillStyle='rgba(15,15,15,0.88)';ctx.fillRect(px+10,py-18,tw+10,20);ctx.strokeRect(px+10,py-18,tw+10,20);ctx.fillStyle='#fff';ctx.fillText(lbl,px+15,py-3)})}
function buildIrLayer(ow,oh,opaque){const tw=Math.max(10,Math.round(ow*IR.sx)),th=Math.max(10,Math.round(oh*IR.sy)),off=document.createElement('canvas');off.width=IR.w;off.height=IR.h;const octx=off.getContext('2d'),imgD=octx.createImageData(IR.w,IR.h),d=imgD.data,c1=hex2rgb(IR.cfg.c1),c2=hex2rgb(IR.cfg.c2),den=Math.max(0.1,IR.maxT-IR.minT),aVal=opaque?255:Math.round(IR.cfg.alpha*255);for(let i=0;i<IR.t.length;i++){const t=IR.t[i],p=i*4;if(IR.cfg.iso){const hot=t>=IR.cfg.cut,col=hot?c2:c1;d[p]=col[0];d[p+1]=col[1];d[p+2]=col[2];d[p+3]=(!hot&&IR.cfg.hide)?0:aVal}else{const col=sampleColor(Math.max(0,Math.min(1,(t-IR.minT)/den)));d[p]=col[0];d[p+1]=col[1];d[p+2]=col[2];d[p+3]=aVal}}octx.putImageData(imgD,0,0);const res=document.createElement('canvas');res.width=tw;res.height=th;const rctx=res.getContext('2d');rctx.imageSmoothingEnabled=!IR.cfg.iso;rctx.drawImage(off,0,0,tw,th);const edg=IR.cfg.edges||0;if(edg>0.05){const c1v=document.createElement('canvas'),c2v=document.createElement('canvas');c1v.width=c2v.width=tw;c1v.height=c2v.height=th;const x1=c1v.getContext('2d'),x2=c2v.getContext('2d');x1.fillStyle='#808080';x1.fillRect(0,0,tw,th);x1.drawImage(optImg,-IR.px,-IR.py);x2.filter='blur(1.2px)';x2.drawImage(c1v,0,0);const p1=x1.getImageData(0,0,tw,th),p2=x2.getImageData(0,0,tw,th),u1=p1.data,u2=p2.data,irD=rctx.getImageData(0,0,tw,th),id=irD.data;for(let i=0;i<id.length;i+=4){const g1=0.3*u1[i]+0.59*u1[i+1]+0.11*u1[i+2],g2=0.3*u2[i]+0.59*u2[i+1]+0.11*u2[i+2],ev=Math.max(0,Math.min(255,128+(g1-g2)*edg))/255;for(let c=0;c<3;c++){const b=id[i+c]/255;id[i+c]=Math.round(255*(b<0.5?2*b*ev:1-2*(1-b)*(1-ev)))}}rctx.putImageData(irD,0,0)}return res}
function renderAll(){if(!optImg.complete||!optImg.naturalWidth)return;const ow=optImg.naturalWidth,oh=optImg.naturalHeight,lw=Math.max(105,Math.floor(ow*0.11));cvB.width=cvP.width=cvI.width=ow+lw;cvB.height=cvP.height=cvI.height=oh;const ctxB=cvB.getContext('2d'),ctxP=cvP.getContext('2d'),ctxI=cvI.getContext('2d');ctxB.drawImage(optImg,0,0);drawLegend(ctxB,ow,0,lw,oh);ctxP.fillStyle='#121212';ctxP.fillRect(0,0,ow,oh);ctxP.drawImage(buildIrLayer(ow,oh,true),IR.px,IR.py);drawMarkers(ctxP,ow,oh);drawLegend(ctxP,ow,0,lw,oh);ctxI.drawImage(optImg,0,0);ctxI.drawImage(buildIrLayer(ow,oh,false),IR.px,IR.py);drawMarkers(ctxI,ow,oh);drawLegend(ctxI,ow,0,lw,oh);if(maxF)fit()}
optImg.onload=renderAll;if(optImg.decode)optImg.decode().then(renderAll).catch(()=>{});window.addEventListener('load',renderAll);renderAll();
['cPal','cAlp','cEdg','cIso','cHide','cCut','cC1','cC2'].forEach(id=>g(id).oninput=()=>{IR.cfg={pal:g('cPal').value,alpha:+g('cAlp').value,edges:+g('cEdg').value,iso:g('cIso').checked,hide:g('cHide').checked,cut:+g('cCut').value,c1:g('cC1').value,c2:g('cC2').value};renderAll()});
g('bCust').onclick=()=>{pnl.classList.toggle('open');g('bCust').classList.toggle('act')};
g('bDl').onclick=e=>{e.stopPropagation();mn.classList.toggle('open')};
document.onclick=e=>{if(!mn.contains(e.target))mn.classList.remove('open')};
g('bAll').onclick=()=>mn.querySelectorAll('a').forEach((a,i)=>setTimeout(()=>a.click(),i*250));
g('bSaveCur').onclick=()=>{const a=document.createElement('a');a.href=cvI.toDataURL('image/jpeg',0.93);a.download='__BASE___edited_view.jpg';a.click()};
g('bSaveHtml').onclick=()=>{g('cfgScript').textContent=`const IR=${JSON.stringify(IR)};`;const clone=document.documentElement.cloneNode(true);clone.querySelector('#mn').classList.remove('open');const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['<!DOCTYPE html>\n'+clone.outerHTML],{type:'text/html;charset=utf-8'}));a.download='__BASE___updated_report.html';a.click()};
function fit(){if(!maxF){cvB.style.cssText='max-width:94vw;max-height:66vh';return}const topH=g('top').offsetHeight+(pnl.classList.contains('open')?pnl.offsetHeight+8:0),s=Math.min((innerWidth-24)/cvB.width,(innerHeight-topH-86)/cvB.height);cvB.style.cssText=`max-width:none;max-height:none;width:${Math.floor(cvB.width*s)}px;height:${Math.floor(cvB.height*s)}px`}
g('bExp').onclick=()=>{maxF=!maxF;g('bExp').classList.toggle('act',maxF);g('bExp').textContent=maxF?'Default Size':'\u26F6 Max Fit';fit()};
onresize=()=>{if(maxF)fit()};
const pins=(pts,c)=>pts.forEach(p=>{const d=document.createElement('div');d.className=`pin ${c}`;d.style.left=`${(IR.x0+p.u*(IR.x1-IR.x0))*100}%`;d.style.top=`${(IR.y0+p.v*(IR.y1-IR.y0))*100}%`;d.innerHTML=`<div class="pdot"></div><div class="plbl">${p.t.toFixed(1)}°C</div>`;box.appendChild(d)});
pins(IR.maxPts,'pmax');pins(IR.minPts,'pmin');
g('sMax').onchange=e=>document.querySelectorAll('.pmax').forEach(p=>p.style.display=e.target.checked?'block':'none');
g('sMin').onchange=e=>document.querySelectorAll('.pmin').forEach(p=>p.style.display=e.target.checked?'block':'none');
function updateCurtains(){const cComp=Math.min(pTop,pBot);cvI.style.clipPath=`inset(0 ${100-cComp}% 0 0)`;cvP.style.clipPath=`inset(0 ${100-pBot}% 0 0)`;lnT.style.left=hdT.style.left=flT.style.width=`${pTop}%`;lnB.style.left=hdB.style.left=flB.style.width=`${pBot}%`}
const mv=(x,mode)=>{const r=box.getBoundingClientRect(),p=Math.max(0,Math.min(100,((x-r.left)/r.width)*100));if(mode===1)pTop=p;else pBot=p;updateCurtains()};
box.onmousemove=e=>{const r=box.getBoundingClientRect(),u=(e.clientX-r.left)/r.width,v=(e.clientY-r.top)/r.height;if(u>=IR.x0&&u<=IR.x1&&v>=IR.y0&&v<=IR.y1){const ix=Math.min(IR.w-1,Math.max(0,Math.floor(((u-IR.x0)/(IR.x1-IR.x0))*IR.w))),iy=Math.min(IR.h-1,Math.max(0,Math.floor(((v-IR.y0)/(IR.y1-IR.y0))*IR.h)));tip.textContent=`${IR.t[iy*IR.w+ix].toFixed(1)} °C`;tip.style.display='block';tip.style.left=`${e.clientX+14}px`;tip.style.top=`${e.clientY+14}px`}else tip.style.display='none'};
box.onmouseleave=()=>tip.style.display='none';
dkT.onmousedown=e=>{dragMode=1;mv(e.clientX,1)}; dkT.ontouchstart=e=>{dragMode=1;mv(e.touches[0].clientX,1)};
[box,dkB].forEach(el=>{el.onmousedown=e=>{dragMode=2;mv(e.clientX,2)};el.ontouchstart=e=>{dragMode=2;mv(e.touches[0].clientX,2)}});
onmouseup=ontouchend=()=>dragMode=0;
onmousemove=e=>{if(dragMode)mv(e.clientX,dragMode)};ontouchmove=e=>{if(dragMode)mv(e.touches[0].clientX,dragMode)};
</script></body></html>"""

def encode_to_base64_uri(source, is_file=True, fmt="JPEG"):
    """Encodes a file path or PIL Image into a Base64 data URI."""
    if is_file:
        with open(source, "rb") as f:
            raw, mime = f.read(), "image/jpeg"
    else:
        buf = io.BytesIO()
        (source.convert("RGB") if fmt == "JPEG" else source).save(buf, format=fmt, quality=92)
        raw, mime = buf.getvalue(), f"image/{fmt.lower()}"
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def get_capture_timestamp(jpg_path):
    """Extracts original capture timestamp from EXIF or falls back to file mtime."""
    try:
        with Image.open(jpg_path) as im:
            for tag_id, val in (im.getexif() or {}).items():
                if ExifTags.TAGS.get(tag_id, tag_id) in ("DateTimeOriginal", "DateTime"):
                    parts = str(val).split(" ")
                    return f"{parts[0].replace(':', '-')} {parts[1]}" if len(parts) == 2 else str(val)
    except Exception:
        pass
    return datetime.fromtimestamp(os.path.getmtime(jpg_path)).strftime("%Y-%m-%d %H:%M:%S")


def find_extrema_zones(temp_c, tolerance=1.0):
    """Finds centroids of connected thermal zones within +/- tolerance [°C] of global Max and Min."""
    t_max, t_min, (h, w) = float(np.max(temp_c)), float(np.min(temp_c)), temp_c.shape

    def extract(mask):
        labeled, num = label(mask)
        return [
            {"u": round(cx / w, 4), "v": round(cy / h, 4), "t": round(float(temp_c[int(round(cy)), int(round(cx))]), 1)}
            for i in range(1, num + 1)
            for cy, cx in [center_of_mass(mask, labeled, i)]
        ]

    return extract(temp_c >= t_max - tolerance), extract(temp_c <= t_min + tolerance), round(t_max, 1), round(t_min, 1)


def build_self_contained_html(html_path, orig_jpg, thermogram, cal_dict):
    """Builds a standalone HTML report with embedded rotated/enhanced files, live palette editor, and matching timestamp."""
    px, py, sx, sy = cal_dict["x"], cal_dict["y"], cal_dict["sx"], cal_dict["sy"]
    opt_w, opt_h = cal_dict["ow"], cal_dict["oh"]
    tot_w, tot_h = opt_w + max(105, int(opt_w * 0.11)), opt_h

    # Use rotated temperature matrix and adjusted optical image from calibrator if available
    temp_c = cal_dict.get("temp_c", thermogram.celsius)
    rot_deg = cal_dict.get("rot", 0)
    max_pts, min_pts, t_max, t_min = find_extrema_zones(temp_c, 1.0)

    pal = cal_dict.get("pal", "ORIGINAL")
    valid_pals = (
        "ORIGINAL", "inferno", "plasma", "magma", "turbo", "jet", "hot", "viridis",
        "rainbow", "cividis", "copper", "grayscale", "grayscale-inverted", "2-color-gradient"
    )
    if pal not in valid_pals:
        pal = "ORIGINAL"

    # Extract 32 evenly spaced RGB stops from the embedded ('ORIGINAL') palette
    try:
        emb_raw = thermogram.render_pil(palette="embedded", edge_emphasis=0.0)
    except Exception:
        emb_raw = thermogram.render_pil(palette="inferno", edge_emphasis=0.0)
    emb_np = np.array(emb_raw, dtype=np.uint8).reshape(-1, 3)
    flat_t = thermogram.celsius.flatten()
    sort_idx = np.argsort(flat_t)
    sorted_t, sorted_rgb = flat_t[sort_idx], emb_np[sort_idx]
    sample_temps = np.linspace(t_min, t_max, 32)
    sample_idx = np.clip(np.searchsorted(sorted_t, sample_temps), 0, len(sorted_rgb) - 1)
    orig_stops = sorted_rgb[sample_idx].tolist()

    payload = {
        "px": px, "py": py, "sx": sx, "sy": sy,
        "x0": px / tot_w, "y0": py / tot_h,
        "x1": (px + opt_w * sx) / tot_w, "y1": (py + opt_h * sy) / tot_h,
        "w": int(temp_c.shape[1]), "h": int(temp_c.shape[0]),
        "minT": t_min, "maxT": t_max,
        "origStops": orig_stops,
        "spotMarkers": [{"u": u, "v": v} for (u, v) in cal_dict.get("markers", [])],
        "t": np.round(temp_c, 1).flatten().tolist(),
        "maxPts": max_pts, "minPts": min_pts,
        "cfg": {
            "pal": pal,
            "alpha": cal_dict.get("alpha", 0.65),
            "iso": cal_dict.get("iso", False),
            "hide": cal_dict.get("hide", False),
            "edges": cal_dict.get("edges", 0.0),
            "cut": cal_dict.get("cut", round((t_min + t_max) / 2, 1)),
            "c1": cal_dict.get("c1", "#ffffff"),
            "c2": cal_dict.get("c2", "#ff0000")
        }
    }

    opt_raw = cal_dict.get("opt_img")
    if opt_raw is None:
        opt_raw = Image.fromarray(thermogram.optical.astype(np.uint8)) if isinstance(thermogram.optical, np.ndarray) else thermogram.optical

    ir_pil = Image.fromarray(emb_raw.astype(np.uint8)).convert("RGB") if isinstance(emb_raw, np.ndarray) else emb_raw.convert("RGB")
    if rot_deg == 90:
        ir_pil = ir_pil.transpose(Image.Transpose.ROTATE_270)
    elif rot_deg == 180:
        ir_pil = ir_pil.transpose(Image.Transpose.ROTATE_180)
    elif rot_deg == 270:
        ir_pil = ir_pil.transpose(Image.Transpose.ROTATE_90)

    csv_buf = io.BytesIO()
    np.savetxt(csv_buf, temp_c, delimiter=";", fmt="%.2f")
    uri_csv = "data:text/csv;base64," + base64.b64encode(csv_buf.getvalue()).decode("ascii")
    stem = os.path.splitext(os.path.basename(orig_jpg))[0]

    html = (
        HTML_TEMPLATE.replace("__TITLE__", f"FLIR Analysis: {stem}")
        .replace("__BASE__", stem)
        .replace("__CAPTURE_TIME__", get_capture_timestamp(orig_jpg))
        .replace("__T_MAX__", f"{t_max:.1f}")
        .replace("__T_MIN__", f"{t_min:.1f}")
        .replace("__DATA_ORIG__", encode_to_base64_uri(orig_jpg, True))
        .replace("__DATA_OPT_RAW__", encode_to_base64_uri(opt_raw, False, "JPEG"))
        .replace("__DATA_IR_RAW__", encode_to_base64_uri(ir_pil, False, "PNG"))
        .replace("__DATA_CSV__", uri_csv)
        .replace("__JSON_PAYLOAD__", json.dumps(payload, separators=(",", ":")))
    )

    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    st = os.stat(orig_jpg)
    os.utime(html_path, (st.st_atime, st.st_mtime))
    print(f"Generated self-contained HTML report ({os.path.getsize(html_path) / (1024 * 1024):.2f} MB): {html_path}")


if __name__ == "__main__":
    image_path, output_dir, base_name, save_images = parse_cli_arguments()
    os.makedirs(output_dir, exist_ok=True)

    thermogram = flyr.unpack(image_path)
    temp_c = thermogram.celsius
    print(f"Loaded: {image_path}")
    print(f"IR Resolution: {temp_c.shape[1]}x{temp_c.shape[0]} px | Temp Range: {np.min(temp_c):.2f} °C .. {np.max(temp_c):.2f} °C (Mean: {np.mean(temp_c):.2f} °C)")

    path_opt = None
    path_comp = None

    if save_images:
        opt_raw = Image.fromarray(thermogram.optical.astype(np.uint8)) if isinstance(thermogram.optical, np.ndarray) else thermogram.optical
        opt_raw.save(os.path.join(output_dir, f"{base_name}_0_optical_raw.jpg"), quality=95)

        try:
            ir_raw = thermogram.render_pil(palette="embedded", edge_emphasis=0.0)
        except Exception:
            ir_raw = thermogram.render_pil(palette="inferno", edge_emphasis=0.0)
        ir_pil = Image.fromarray(ir_raw.astype(np.uint8)) if isinstance(ir_raw, np.ndarray) else ir_raw
        ir_pil.save(os.path.join(output_dir, f"{base_name}_0_thermal_raw.png"))

        path_opt = os.path.join(output_dir, f"{base_name}_1_optical_legend.jpg")
        path_comp = os.path.join(output_dir, f"{base_name}_2_ir_composed_legend.jpg")

    path_html = os.path.join(output_dir, f"{base_name}.html")
    cal_data = run_ir_calibrator(thermogram, path_opt, path_comp, image_path)
    if cal_data:
        build_self_contained_html(path_html, image_path, thermogram, cal_data)
        webbrowser.open("file://" + os.path.abspath(path_html))




