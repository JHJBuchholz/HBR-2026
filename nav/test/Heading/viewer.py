import sys
import math
import tkinter as tk
from PIL import Image, ImageTk

from compute_heading import compute_heading


CONTOUR_DEGS = [-90, -75, -60, -45, -30, -15, 15, 30, 45, 60, 75, 90]


class HeadingViewer:
    def __init__(self, root, image_path):
        self.root = root

        self.original_image = Image.open(image_path)

        self.W = self.original_image.width
        self.H = self.original_image.height

        screen_w = root.winfo_screenwidth()
        screen_h = root.winfo_screenheight()

        self.scale = min(0.7 * screen_w / self.W,
                         0.7 * screen_h / self.H,
                         1.0)

        self.image = self.original_image.resize(
            (int(self.W*self.scale), int(self.H*self.scale)),
            Image.LANCZOS
        )

        self.tk_image = ImageTk.PhotoImage(self.image)

        # === CANVAS ===
        self.canvas = tk.Canvas(root,
                                width=self.image.width,
                                height=self.image.height)
        self.canvas.pack()

        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

        # === PARAMETERS ===
        self.X_MIN = 176
        self.X_MAX = 1744
        self.CY = 540

        self.CX = (self.X_MIN + self.X_MAX)/2
        self.R_MAX = (self.X_MAX - self.X_MIN)/2

        self.TILT = math.radians(30)

        # === STATE ===
        self.marker = None
        self.marker_uv = (self.W//2, self.H//2)  # initialize at center

        self.contours = []

        # === READOUT FIELD ===
        self.readout = tk.Label(root, text="", font=("Arial", 12))
        self.readout.pack()

        # === SLIDER ===
        self.y_offset = tk.DoubleVar(value=0)

        slider = tk.Scale(root, from_=-1500, to=500,
                          orient=tk.HORIZONTAL,
                          label="Y Offset",
                          variable=self.y_offset,
                          command=self.update)
        slider.pack(fill="x")

        self.label = tk.Label(root, text="Y Offset: 0")
        self.label.pack()

        # === INIT DRAW ===
        self.canvas.bind("<Button-1>", self.on_click)

        self.draw_contours()
        self.update_marker_display()  # draw initial +

    def update(self, val):
        self.label.config(text=f"Y Offset: {float(val):.1f}")
        self.redraw()
        self.update_readout()

    def redraw(self):
        for item in self.contours:
            self.canvas.delete(item)
        self.contours.clear()
        self.draw_contours()

    def to_img(self, u, v):
        return u*self.scale, v*self.scale

    def to_orig(self, x, y):
        return x/self.scale, y/self.scale

    # === MARKER HANDLING ===
    def draw_marker(self, u, v):
        x_img, y_img = self.to_img(u, v)

        if self.marker:
            for m in self.marker:
                self.canvas.delete(m)

        size = 10
        l1 = self.canvas.create_line(x_img-size, y_img,
                                     x_img+size, y_img,
                                     fill="red", width=2)
        l2 = self.canvas.create_line(x_img, y_img-size,
                                     x_img, y_img+size,
                                     fill="red", width=2)

        self.marker = (l1, l2)

    def update_marker_display(self):
        u, v = self.marker_uv
        self.draw_marker(u, v)
        self.update_readout()

    def update_readout(self):
        u, v = self.marker_uv
        #h = compute_heading(u, v, self.y_offset.get())
        h = self.estimate_heading_from_pixel(u, v)

        self.readout.config(
            text=f"Pixel (u,v): ({int(u)}, {int(v)})    Heading: {math.degrees(h):.2f} deg"
        )

    def estimate_heading_from_pixel(self, u, v):
        """
        Find heading by matching forward projection to pixel
        """

        best_psi = 0
        best_err = 1e9

        # coarse-to-fine search
        for psi_deg in range(-90, 91, 2):
            psi = math.radians(psi_deg)

            for phi_deg in range(-80, 80, 5):
                phi = math.radians(phi_deg)

                dx = math.sin(psi) * math.cos(phi)
                dy = math.sin(phi)
                dz = math.cos(psi) * math.cos(phi)

                # apply tilt
                dy2 = dy*math.cos(self.TILT) - dz*math.sin(self.TILT)
                dz2 = dy*math.sin(self.TILT) + dz*math.cos(self.TILT)

                proj = self.project(dx, dy2, dz2)
                if proj:
                    u2, v2 = proj

                    err = (u2 - u)**2 + (v2 - v)**2

                    if err < best_err:
                        best_err = err
                        best_psi = psi

        return best_psi


    def on_click(self, event):
        u, v = self.to_orig(event.x, event.y)

        self.marker_uv = (u, v)
        self.update_marker_display()

    # === PROJECTION ===
    def project(self, dx, dy, dz):
        theta = math.acos(dz)
        r = self.R_MAX * (theta / (math.pi/2))

        norm = math.sqrt(dx*dx + dy*dy)
        if norm < 1e-6:
            return None

        x = r * dx / norm
        y = r * dy / norm

        u = self.CX + x
        v = self.CY + y + self.y_offset.get()

        return u, v

    # === DRAW CONTOURS ===
    def draw_contours(self):
        for deg in CONTOUR_DEGS:
            psi = math.radians(deg)
            pts = []

            for phi in [i*math.pi/180 for i in range(-80, 80, 2)]:

                dx = math.sin(psi) * math.cos(phi)
                dy = math.sin(phi)
                dz = math.cos(psi) * math.cos(phi)

                dy2 = dy*math.cos(self.TILT) - dz*math.sin(self.TILT)
                dz2 = dy*math.sin(self.TILT) + dz*math.cos(self.TILT)

                proj = self.project(dx, dy2, dz2)
                if proj:
                    u, v = proj

                    if 0 <= u < self.W and 0 <= v < self.H:
                        pts.append(self.to_img(u, v))

            for i in range(len(pts)-1):
                item = self.canvas.create_line(
                    pts[i][0], pts[i][1],
                    pts[i+1][0], pts[i+1][1],
                    fill="red", width=2
                )
                self.contours.append(item)

            if pts:
                mid = pts[len(pts)//2]
                item = self.canvas.create_text(
                    mid[0], mid[1],
                    text=f"{deg}°",
                    fill="red",
                    font=("Arial", 15, "bold")
                )
                self.contours.append(item)


def main():
    if len(sys.argv) < 2:
        print("Usage: python viewer.py <image>")
        return

    root = tk.Tk()
    HeadingViewer(root, sys.argv[1])
    root.mainloop()


if __name__ == "__main__":
    main()