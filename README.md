# FLIR MSX Paralizator
> **Thermal-to-Optical Parallelizer & Parallax Calibrator** — *A precision alignment tool that "paralyzes" dual-lens parallax error and locks your FLIR One visible and infrared layers in parallel.*

**FLIR MSX Paralizator** unpacks radiometric FLIR JPEG images, extracts the full uncropped visible-light photograph alongside raw thermal data, and provides an interactive GUI to align both lenses pixel-for-pixel. Once calibrated, it generates a **100% self-contained interactive HTML report** that works offline in any browser (and optionally exports standalone high-resolution image layers).

---

## Background & Story

From the very beginning, my goal was simple: to perform clean, interactive **A/B/C comparisons** between the visible-light photograph, the pure thermal view, and the fused composite captured by a FLIR One camera.

Initially, I relied on separate software to extract raw component images from radiometric files and manually plugged them into an external HTML comparison template. While that workflow gave me basic curtain-style interactivity, it was always a tedious multi-step process—and the results were never truly satisfying due to cropped optical views, baked-in MSX artifacts, and stubborn lens parallax offsets existing even in original FLIR files.

**FLIR MSX Paralizator** is my next-generation approach to solving this problem once and for all: a unified, zero-compromise Python tool that unpacks the full uncropped optical frame, lets you align and enhance both layers pixel-for-pixel in real time, and compiles everything—including raw radiometric temperature data—into a single, self-contained interactive HTML report.

---

# Presentation

Original file:
<br>

<img src="pictures/FLIR_20250513_094349_699s.jpg" alt="Original FLIR One Picture" height="400">

## Starting editor

```bash
d:\>python.exe flir-msx-parallelizer.py FLIR_20250513_094349_699.jpg
```

Script opens file, extracts optical and thermal layers and puts second on first.
With slider you can change opacity of thermal layer.
<br>

<img src="pictures/opacity.gif" alt="Opacity of thermal layer">
<br>

You can move and scale thermal layer.
<br>

<img src="pictures/move_resize.gif" alt="Size and position of thermal layer">
<br>

With above operations you can synchronize layers.



Than you can change brightness and contrast of optical layer.
<br>

<img src="pictures/optical_change.gif" alt="brightness and contrast of optical layer">

Specify how much edges of optical layer are articulated on thermal layer.
<br>

<img src="pictures/edges.gif" alt="thermal edges">

Can change thermal palette.
<br>

<img src="pictures/palette_change.gif" alt="thermal palette">


Can rotare layers by 90o.
<br>

<img src="pictures/rotare.gif" alt="Rotare layers">

Can add custom labels with temperature readout.
<br>

<img src="pictures/custom_labels.gif" alt="custom labels">

After setting all parameters you can confirm layout by clicking "Generate HTML Report and close".

Most of these operations you can repeat on report view.

You will get html file with the name of original file, file will open in your browser.

```code
2025-05-12  20:43         5 802 407 FLIR_20250513_094349_699.html
2025-05-12  20:43         1 050 623 FLIR_20250513_094349_699.jpg
               2 File(s) 

```

## Report View.

<img src="pictures/raport.png" alt="Raport">

Here, with cursor can read temperature of every point and see highest and lowest temperatures.
<br>

<img src="pictures/min_max.png" alt="min max">

Make A/B comparisons with thermal layer
<br>

<img src="pictures/layer_thermal.gif" alt="thermal layer">

And A/B comparisons with optical layer
<br>

<img src="pictures/layer_optical.gif" alt="optical layer">

And also you can change thermal layer opacity.
<br>

<img src="pictures/customize_opacity.gif" alt="customize opacity">

Can change optical edges amplification.
<br>

<img src="pictures/customize_edges.gif" alt="customize edges">

Can change thermal palette.
<br>

<img src="pictures/customize_palette.gif" alt="customize palette">

And finaly you can download all layers and thermal data and also save new layout to new html file.
<br>

<img src="pictures/download.png" alt="download">



## Hardware Compatibility

This tool has been developed and thoroughly tested using images captured with a **FLIR One** camera. Because it relies on the [`flyr`](https://pypi.org) radiometric unpacking library under the hood, it should also work out of the box with radiometric JPEGs from other dual-lens FLIR cameras (such as FLIR One Pro, FLIR C-series, or E-series), though those models have not been directly tested.

---

## Key Features

### 1. Interactive Tabbed Tkinter Alignment GUI
* **Full-Frame Optical Recovery:** Reveals the entire wide-angle visible image hidden inside FLIR files instead of cropping it to the narrow IR field of view.
* **Automatic Metadata Initial Guess:** Reads factory PiP / Real2IR offset parameters from FLIR metadata as a starting point before fine-tuning.
* **Tab 1 — `1. IR & Align`:**
  * **Drag & Drop** the thermal layer directly over the optical background with the mouse.
  * **Mouse Wheel** zooming and **independent X/Y scaling** to compensate for lens focal length and aspect ratio differences.
  * **Pixel-Accurate Nudging:** Use Arrow keys (`1 px`) or `Shift + Arrows` (`10 px`).
  * **Interactive Thermal Spot Markers (`Sp1`, `Sp2`, ...):** Left-click anywhere inside the IR zone to pin custom temperature markers (click an existing marker to remove it). Markers are permanently baked into the output IR layer and HTML report.
  * **14 Color Palettes + Binary Cutoff Mode:** Starts with **`ORIGINAL`** (extracted directly from the FLIR file's embedded palette), plus *Turbo, Inferno, Plasma, Magma, Jet, Hot, Viridis, Rainbow, Cividis, Copper, White Hot, Black Hot,* and a custom *2-Color Gradient*, as well as **Binary Cutoff** (sharp two-state isotherm with optional transparency below threshold).
  * **Custom MSX Edge Enhancement:** Adjustable high-pass optical edge overlay without double-vision artifacts.
* **Tab 2 — `2. Optical & Rotate`:**
  * **±90° Full-Scene Rotation:** Rotate both optical and thermal layers together while automatically recalculating IR coordinates, aspect scaling, and placed spot markers.
  * **Optical Image Enhancement:** Real-time brightness and contrast sliders to improve dark or low-contrast visible-light backgrounds.
* **Real-Time 1:1 Magnifier & Spot Thermometer:** Zoom (`1x`, `2x`, `4x`) into fine details under the cursor with live temperature readout (`°C`) and IR sensor coordinates.

![Calibrator GUI Screenshot](docs/calibrator_gui.png)
*(Placeholder: Add a screenshot of the 4-column Tkinter calibration window here)*

---

### 2. Self-Contained Interactive HTML Report
By default, the script bundles all images and the full radiometric temperature matrix into a single portable `.html` file (requiring zero external files or internet connection):
* **Dual-Slider 3-Layer Curtain (A/B/C Comparison):**
  * **Top Red Slider (`STRIP OPTICAL -> PURE IR`):** Strips away the visible-light background to reveal a 100% opaque thermal view.
  * **Bottom Blue Slider (`STRIP IR -> PURE OPTICAL`):** Strips away the thermal layer to reveal the pure visible-light photograph underneath.
* **Live Hover Thermometer:** Move the cursor anywhere over the IR zone to read exact temperatures (`°C`) in a floating tooltip.
* **Max / Min Thermal Zones + Custom Spot Markers:** Displays your pinned `Sp1..` markers on the IR layer alongside toggleable centroids of the hottest and coldest connected regions (`±1.0 °C` tolerance).
* **Live Browser Customization & Self-Saving:** Open the **Customize** panel in the browser to switch palettes, opacity, MSX edges, or binary cutoff thresholds on the fly—and click **Save Updated HTML Report** to export a modified standalone `.html` file with your new defaults baked in.
* **Built-in Asset Extractor:** Download the current view (`.jpg`), original FLIR file (`.jpg`), pure optical (`.jpg`), pure thermal (`.png`), or raw temperature matrix (`.csv`) directly from the HTML **Save Files** menu.
* **Metadata Preservation:** Displays the original EXIF capture timestamp and sets the output HTML file's modification date to match the source photo.

---

## Installation

1. **Clone this repository:**
   ```bash
   git clone https://github.com/Maaciej/flir-msx-parallelizer.git
   cd flir-msx-parallelizer
   ```

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: If you place a local `flyr/` source folder next to the script, it will automatically use it as a fallback without requiring a global pip installation.)*

3. **Linux Users (Tkinter GUI support):**
   Most Linux distributions ship Python without the Tkinter GUI module. Install it via your package manager:
   ```bash
   sudo apt update && sudo apt install python3-tk
   ```

---

## Usage

Run the script without arguments (or with `-h` / `--help`) to display usage instructions:
```bash
python flir_msx_paralizator.py
```

### Standard Mode (Single Self-Contained HTML Report)
By default, only the standalone `<filename>.html` report is generated (all raw images and CSV data remain accessible inside its built-in **Save Files** menu):
```bash
python flir_msx_paralizator.py path/to/FLIR_image.jpg
```

### Optional CLI Flags
* `-o, --output <dir>` — Specify a custom output directory (defaults to the input image's folder).
* `--save-images` — Also export standalone raw and calibrated JPG/PNG files alongside the HTML report.

Example with all options:
```bash
python flir_msx_paralizator.py path/to/FLIR_image.jpg -o path/to/output_folder --save-images
```

### Mouse & Keyboard Shortcuts (Calibration Window)

| Input / Key | Action |
| :--- | :--- |
| **Left Click (Quick)** | Place or remove a thermal spot marker (`Sp1`, `Sp2`, ...) inside the IR zone |
| **Left Click + Drag** | Move IR overlay position (`X`, `Y`) |
| **Mouse Wheel** | Proportional scale (`Scale X` & `Scale Y`) |
| **Arrow Keys** | Nudge IR layer by `1 px` |
| **Shift + Arrow Keys** | Nudge IR layer by `10 px` |
| **PageUp / PageDown** | Cycle through thermal palettes |

---

## Generated Output Files

For an input file named `FLIR_001.jpg`:
* **Default output:**
  * `FLIR_001.html` — Portable self-contained HTML viewer, live editor & embedded data archive.
* **Additional files when `--save-images` is enabled:**
  * `FLIR_001_0_optical_raw.jpg` — Uncropped full-resolution visible image.
  * `FLIR_001_0_thermal_raw.png` — Clean radiometric thermal render (`ORIGINAL` embedded palette, no MSX edges).
  * `FLIR_001_1_optical_legend.jpg` — Visible image with calibrated temperature colorbar.
  * `FLIR_001_2_ir_composed_legend.jpg` — Aligned thermal+optical composite with spot markers and colorbar.

---

## Tech Stack
* **Radiometric Decoding:** [`flyr`](https://pypi.org)
* **Image Processing & Vision:** `Pillow`, `NumPy`, `SciPy`
* **Desktop GUI:** `Tkinter` / `ttk`
* **Interactive Report:** Vanilla HTML5 `<canvas>`, CSS3 `clip-path`, ES6 JavaScript

---

## Support

If this tool saved you some time or helped with your thermal inspections or just had fun with looking at your thermal pictures in diferent way, feel free to support the project:

[![Ko-fi](https://img.shields.io/badge/Ko--fi-FF5E5B?style=for-the-badge&logo=ko-fi&logoColor=white)](https://ko-fi.com/ojezu)

---

## License

Distributed under the MIT License. See [`LICENSE`](LICENSE) for more information.
