"""Tkinter front-end for the traffic-sign recogniser.

Run interactively:      python gui.py
Capture a screenshot:   python gui.py --image assets/testset/T01.jpg --shot assets/shots/gui_T01.png
"""
from __future__ import annotations

import argparse
import ctypes
import os
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tsr

# DPI awareness so Tk and screen-grab coordinates agree on Windows
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

NAVY = "#102a43"
NAVY2 = "#1f3b57"
INK = "#243b53"
MUTED = "#627d98"
LINE = "#d9e2ec"
BG = "#eef2f6"
CARD = "#ffffff"
TEAL = "#0f766e"
AMBER = "#b45309"
RED = "#b91c1c"
GREEN = "#15803d"


class SignApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Road Traffic Sign Recognition — HSV + Shape Features")
        self.configure(bg=BG)
        self.geometry("1280x840+40+30")
        self.minsize(1100, 760)
        self.image_path: str | None = None
        self.bgr: np.ndarray | None = None
        self.annotated: np.ndarray | None = None
        self.detections: list = []
        self.runtime_ms = 0.0
        self.photo_in = None
        self.photo_out = None
        self._build()

    # ------------------------------------------------------------------ UI
    def _build(self):
        header = tk.Canvas(self, bg=NAVY, height=86, highlightthickness=0, bd=0)
        header.pack(fill="x")
        header.create_text(22, 14, text="ROAD TRAFFIC SIGN RECOGNITION", anchor="nw",
                           fill="white", font=("Segoe UI Semibold", 19))
        header.create_text(24, 54, text="HSV thresholding  ·  geometric shape features  ·  rule-based recognition",
                           anchor="nw", fill="#9fb3c8", font=("Segoe UI", 10))
        header.create_rectangle(1058, 22, 1244, 50, fill="#1d4b6e", outline="")
        header.create_text(1151, 36, text="CLASSICAL CV  •  OPENCV", anchor="center",
                           fill="#d9eaf7", font=("Segoe UI Semibold", 9))

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True)

        self.panel_in, self.canvas_in, self.cap_in = self._image_panel(
            body, 20, 14, 612, 356, "INPUT FRAME")
        self.panel_out, self.canvas_out, self.cap_out = self._image_panel(
            body, 648, 14, 612, 356, "DETECTION OUTPUT")

        self.table = tk.Canvas(body, bg=CARD, highlightthickness=1,
                               highlightbackground=LINE, bd=0)
        self.table.place(x=20, y=384, width=750, height=332)
        tk.Label(body, text="DETECTION LOG", bg=CARD, fg=MUTED,
                 font=("Segoe UI Semibold", 9)).place(x=38, y=398)
        self.table_body = tk.Canvas(body, bg=CARD, highlightthickness=0, bd=0)
        self.table_body.place(x=21, y=426, width=748, height=288)

        side = tk.Frame(body, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        side.place(x=790, y=384, width=470, height=332)
        tk.Label(side, text="PIPELINE PARAMETERS", bg=CARD, fg=MUTED,
                 font=("Segoe UI Semibold", 9)).place(x=18, y=12)

        params = [
            ("Red hue", "0–10  /  158–179"),
            ("Blue hue", "94–132"),
            ("Yellow hue", "20–35"),
            ("Saturation / Value", "≥ 80  /  ≥ 45"),
            ("Min. region area", "0.30 % of frame"),
            ("Min. confidence", "0.55"),
        ]
        for i, (k, v) in enumerate(params):
            tk.Label(side, text=k, bg=CARD, fg=INK, font=("Segoe UI", 9)).place(x=18, y=38 + i * 22)
            tk.Label(side, text=v, bg=CARD, fg=MUTED, font=("Segoe UI", 9)).place(x=196, y=38 + i * 22)
        tk.Frame(side, bg=LINE, height=1).place(x=18, y=180, width=434)
        tk.Label(side, text="RUN STATISTICS", bg=CARD, fg=MUTED,
                 font=("Segoe UI Semibold", 9)).place(x=18, y=190)
        self.stat_res = tk.Label(side, text="—", bg=CARD, fg=INK, font=("Segoe UI", 9))
        self.stat_res.place(x=18, y=214)
        self.stat_det = tk.Label(side, text="0 signs", bg=CARD, fg=INK, font=("Segoe UI Semibold", 9))
        self.stat_det.place(x=18, y=238)
        self.stat_time = tk.Label(side, text="—", bg=CARD, fg=INK, font=("Segoe UI", 9))
        self.stat_time.place(x=18, y=262)

        self.btn_open = self._button(side, "Open image", self.open_image, 14, 292, 136)
        self.btn_run = self._button(side, "Run detection", self.run, 158, 292, 150, primary=True)
        self.btn_save = self._button(side, "Save result", self.save_result, 316, 292, 136)

        footer = tk.Frame(self, bg=NAVY2, height=28)
        footer.pack(side="bottom", fill="x")
        footer.pack_propagate(False)
        self.status = tk.Label(footer, text="Ready.  Open an image or press Run detection.",
                               bg=NAVY2, fg="#c9d8e6", font=("Segoe UI", 9))
        self.status.pack(side="left", padx=16)
        tk.Label(footer, text="1000 px working width  ·  CPU", bg=NAVY2, fg="#8fa9bf",
                 font=("Segoe UI", 8)).pack(side="right", padx=16)

        self._draw_table()

    def _button(self, parent, text, cmd, x, y, w, primary=False):
        bg = TEAL if primary else "#e6eef5"
        fg = "white" if primary else INK
        active = "#0b5f59" if primary else "#d5e2ee"
        b = tk.Button(parent, text=text, command=cmd, bg=bg, fg=fg, bd=0,
                      activebackground=active, activeforeground=fg,
                      font=("Segoe UI Semibold", 9), cursor="hand2", relief="flat")
        b.place(x=x, y=y, width=w, height=30)
        return b

    def _image_panel(self, parent, x, y, w, h, title):
        card = tk.Frame(parent, bg=CARD, highlightthickness=1, highlightbackground=LINE)
        card.place(x=x, y=y, width=w, height=h)
        bar = tk.Frame(card, bg="#f7fafc", height=34)
        bar.pack(fill="x")
        bar.pack_propagate(False)
        tk.Label(bar, text=title, bg="#f7fafc", fg=MUTED,
                 font=("Segoe UI Semibold", 9)).place(x=12, y=8)
        cap = tk.Label(bar, text="", bg="#f7fafc", fg=MUTED, font=("Segoe UI", 8))
        cap.place(relx=1.0, x=-12, y=9, anchor="ne")
        canvas = tk.Canvas(card, bg="#0c1a26", highlightthickness=0, bd=0)
        canvas.pack(fill="both", expand=True)
        return card, canvas, cap

    # -------------------------------------------------------------- actions
    def open_image(self):
        path = filedialog.askopenfilename(
            title="Select a road-scene image",
            filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")])
        if path:
            self.load(path)

    def load(self, path: str):
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror("Read error", f"Could not read {path}")
            return
        self.image_path = path
        self.bgr = img
        self.annotated = None
        self.detections = []
        self.runtime_ms = 0.0
        self._show(self.canvas_in, self.bgr, "in")
        self.canvas_out.delete("all")
        self.cap_in.configure(text=f"{img.shape[1]}×{img.shape[0]} px")
        self.cap_out.configure(text="")
        self.stat_res.configure(text=f"{img.shape[1]} × {img.shape[0]} px")
        self.stat_det.configure(text="0 signs")
        self.stat_time.configure(text="—")
        self.status.configure(text=f"Loaded {os.path.basename(path)}")
        self._draw_table()

    def run(self):
        if self.bgr is None:
            self.status.configure(text="No image loaded. Use 'Open image' first.")
            return
        t0 = time.perf_counter()
        self.detections, _ = tsr.detect(self.bgr)
        self.runtime_ms = (time.perf_counter() - t0) * 1000
        self.annotated = tsr.annotate(self.bgr, self.detections)
        self._show(self.canvas_out, self.annotated, "out")
        self.cap_out.configure(text=f"{len(self.detections)} detection" + ("s" if len(self.detections) != 1 else ""))
        self.stat_det.configure(text=f"{len(self.detections)} sign" + ("s" if len(self.detections) != 1 else ""))
        self.stat_time.configure(text=f"{self.runtime_ms:.1f} ms  ·  {os.path.basename(self.image_path or '')}")
        self.status.configure(
            text=f"Detection complete: {len(self.detections)} sign" + ("s" if len(self.detections) != 1 else "") +
                 f" recognised in {self.runtime_ms:.1f} ms.")
        self._draw_table()

    def save_result(self):
        if self.annotated is None:
            self.status.configure(text="Nothing to save. Run detection first.")
            return
        out = filedialog.asksaveasfilename(defaultextension=".jpg",
                                           filetypes=[("JPEG", "*.jpg"), ("PNG", "*.png")])
        if out:
            cv2.imwrite(out, self.annotated)
            self.status.configure(text=f"Saved annotated result to {os.path.basename(out)}")

    # --------------------------------------------------------------- render
    def _show(self, canvas, bgr, which):
        canvas.update_idletasks()
        cw, ch = max(canvas.winfo_width(), 100), max(canvas.winfo_height(), 100)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        im = Image.fromarray(rgb)
        scale = min((cw - 16) / im.width, (ch - 16) / im.height)
        im = im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)
        photo = ImageTk.PhotoImage(im)
        canvas.delete("all")
        canvas.create_image(cw // 2, ch // 2, image=photo)
        if which == "in":
            self.photo_in = photo
        else:
            self.photo_out = photo

    def _draw_table(self):
        c = self.table_body
        c.delete("all")
        cw = 748
        cols = [(12, "#"), (52, "SIGN"), (330, "COLOUR"), (440, "SHAPE"), (556, "CONF.")]
        c.create_rectangle(0, 0, cw, 30, fill="#eef4f8", outline="")
        for x, t in cols:
            c.create_text(x, 15, text=t, anchor="w", fill=MUTED, font=("Segoe UI Semibold", 8))
        if not self.detections:
            c.create_text(cw // 2, 130, text="No detections yet  —  load an image and press Run detection",
                          fill="#9fb3c8", font=("Segoe UI", 10))
            return
        for i, d in enumerate(self.detections[:5]):
            y = 30 + i * 46
            if i % 2 == 0:
                c.create_rectangle(0, y, cw, y + 46, fill="#fbfdff", outline="")
            c.create_line(0, y + 46, cw, y + 46, fill="#e6eef4")
            c.create_text(14, y + 23, text=f"{i+1:02d}", anchor="w", fill=MUTED, font=("Segoe UI", 9))
            c.create_text(52, y + 15, text=d.label, anchor="w", fill=INK, font=("Segoe UI Semibold", 9))
            c.create_text(52, y + 31, text=f"{d.bbox[2]}×{d.bbox[3]} px  ·  area {d.area:,.0f}", anchor="w",
                          fill=MUTED, font=("Segoe UI", 7))
            dot = {"red": RED, "blue": "#1d4ed8", "yellow": AMBER}.get(d.color, MUTED)
            c.create_oval(334, y + 18, 344, y + 28, fill=dot, outline="")
            c.create_text(352, y + 23, text=d.color.upper(), anchor="w", fill=INK, font=("Segoe UI", 8))
            c.create_text(440, y + 23, text=d.shape.capitalize(), anchor="w", fill=INK, font=("Segoe UI", 8))
            conf = d.confidence
            col = GREEN if conf >= 0.90 else (AMBER if conf >= 0.75 else RED)
            c.create_text(556, y + 23, text=f"{conf:.0%}", anchor="w", fill=col,
                          font=("Segoe UI Semibold", 9))
            c.create_rectangle(604, y + 18, 724, y + 26, fill="#e6eef4", outline="")
            c.create_rectangle(604, y + 18, 604 + int(120 * conf), y + 26, fill=col, outline="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="assets/testset/T01.jpg")
    ap.add_argument("--shot", default=None)
    ap.add_argument("--delay", type=int, default=900)
    args = ap.parse_args()

    app = SignApp()
    if os.path.exists(args.image):
        app.load(args.image)
        app.run()
    if args.shot:
        os.makedirs(os.path.dirname(args.shot), exist_ok=True)
        app.attributes("-topmost", True)
        app.update_idletasks()
        app.update()
        app.after(args.delay)
        app.update()
        x, y = app.winfo_rootx(), app.winfo_rooty()
        w, h = app.winfo_width(), app.winfo_height()
        from PIL import ImageGrab
        img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        img.save(args.shot)
        app.destroy()
        print("saved", args.shot, img.size)
    else:
        app.mainloop()


if __name__ == "__main__":
    main()
