"""Runs each '#%% n' cell of ip_assignments.py and builds a compact question/code/output PDF."""
import builtins
import contextlib
import io
import os
import re
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, LEFT, TOP, BOTTOM = 8.27, 11.69, 0.5, 0.45, 0.45   # inches

QUESTIONS = {
    1: "Convert a grayscale image to a binary image. Case 1: mean intensity as threshold. Case 2: threshold from the user.",
    2: "Convert an RGB image to grayscale. Case 1: mean of the three planes. Case 2: R, G, B weights from the user (sum = 1).",
    3: "Draw a border around the image (width and colour from the user) and find the image complement, for binary and grayscale images.",
    4: "Enhance the image using log transform (c = 1), power-law transform (gamma from user) and contrast stretching (ranges from user).",
    5: "Enhance contrast using histogram equalization, and perform histogram matching with a reference image.",
    6: "Smooth the image using averaging, weighted h(x,y) = max(|x|,|y|) and Gaussian filters (size, sigma, padding from user).",
    7: "Sharpen the image using Laplacian filter, Sobel and Canny operators, and unsharp masking (Gaussian 5x5, sigma = 3).",
    8: "Generate uniform, Gaussian, Erlang, exponential and Rayleigh noise from their PDFs, compare with inbuilt functions, plot histograms.",
    9: "Implement local binary pattern, and denoise Gaussian and speckle noise using Wiener, median, Gaussian and bilateral filters.",
    10: "Denoise using adaptive median filter (window sizes from user), compare with median filter using PSNR, and apply Otsu thresholding.",
    11: "Task 1: CNN basics on a random 3x3 matrix.",
    12: "Tasks 2 and 3: custom CNN on 600 Tiny ImageNet images (3 classes, 70/15/15) with loss curves; compare with VGG16, MobileNet and ResNet.",
}
INPUTS = {1: ["100"], 2: ["0.7", "0.2", "0.1"], 3: ["20", "255"], 4: ["0.5", "80", "120", "50", "150"],
          6: ["5", "1.2", "replicate"], 9: ["3"], 10: ["3", "7"]}


TITLES = {1: "Grayscale to Binary Image", 2: "RGB to Grayscale Image", 3: "Image Border and Complement",
          4: "Intensity Transformations", 5: "Histogram Equalization and Matching", 6: "Smoothing Filters",
          7: "Image Sharpening", 8: "Noise Generation", 9: "Local Binary Pattern and Denoising",
          10: "Adaptive Median Filter and Otsu Thresholding", 11: "CNN Basics",
          12: "Custom CNN and Transfer Learning"}

def cover(pdf):
    fig = plt.figure(figsize=(W, H))
    fig.text(0.5, 0.90, "Image Processing", fontsize=28, weight="bold", ha="center", color="#14284b")
    fig.text(0.5, 0.86, "Assignment Report", fontsize=19, ha="center", color="#14284b")
    fig.text(0.5, 0.80, "Name: Vasudha Tageja", fontsize=16, ha="center", weight="bold")
    fig.text(0.5, 0.765, "Roll No: 1024030474      Group: 3C12", fontsize=12, ha="center")
    fig.text(0.5, 0.71, "Thapar Institute of Engineering and Technology", fontsize=12, ha="center")
    pdf.savefig(fig)
    plt.close(fig)


def run(number, code):
    """Execute one cell, returning its console text and figures as images."""
    values, figures, out = iter(INPUTS.get(number, [])), [], io.StringIO()

    def fake_input(prompt=""):
        value = next(values)
        print(prompt + value)
        return value

    def capture():
        buffer = io.BytesIO()
        plt.gcf().savefig(buffer, format="png", dpi=150, bbox_inches="tight")
        buffer.seek(0)
        figures.append(plt.imread(buffer))
        plt.close("all")

    real_input, real_show = builtins.input, plt.show
    builtins.input, plt.show = fake_input, capture
    try:
        with contextlib.redirect_stdout(out):
            exec(code, {"__name__": "__cell__"})
    finally:
        builtins.input, plt.show = real_input, real_show
    return out.getvalue().rstrip(), figures


class Flow:
    """Places text and images one after another, starting a new page only when full."""

    def __init__(self, pdf):
        self.pdf, self.fig, self.y = pdf, None, 0

    def page(self):
        self.close()
        self.fig, self.y = plt.figure(figsize=(W, H)), H - TOP

    def close(self):
        if self.fig:
            self.pdf.savefig(self.fig, dpi=150)
            plt.close(self.fig)
            self.fig = None

    def need(self, inches):
        if self.fig is None or self.y - inches < BOTTOM:
            self.page()

    def text(self, line, size, step, **style):
        self.need(step)
        self.fig.text(LEFT / W, self.y / H, line, fontsize=size, va="top", parse_math=False, **style)
        self.y -= step

    def image(self, img):
        width = W - 2 * LEFT
        height = width * img.shape[0] / img.shape[1]
        self.need(height)
        ax = self.fig.add_axes([LEFT / W, (self.y - height) / H, width / W, height / H])
        ax.imshow(img, interpolation="antialiased")
        ax.axis("off")
        self.y -= height + 0.08


def main():
    os.chdir(HERE)
    source = open(os.path.join(HERE, "ip_assignments.py"), encoding="utf-8").read()
    parts = re.split(r"^#%% (\d+)\n", source, flags=re.M)
    cells = {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts), 2)}
    target = os.path.join(HERE, "IP_Assignment_Report.pdf")
    with PdfPages(target) as pdf:
        cover(pdf)
        flow = Flow(pdf)
        for n, question in QUESTIONS.items():
            output, figures = run(n, cells[n])
            flow.need(2.0)                      # keep the heading with the start of its code
            flow.y -= 0.12
            number = 11 if n == 12 else n
            flow.text(f"Assignment {number}: {TITLES[n]}", 15, 0.34, weight="bold", color="#14284b")
            for line in textwrap.wrap("Question: " + question, 80):
                flow.text(line, 11, 0.2, style="italic")
            flow.y -= 0.06
            flow.text("Code", 12, 0.24, weight="bold")
            for raw in cells[n].splitlines():
                if not raw.strip():
                    continue
                for line in textwrap.wrap(raw, 96, subsequent_indent="      ", drop_whitespace=False):
                    flow.text(line, 8.8, 0.151, family="DejaVu Sans Mono")
            flow.y -= 0.08
            flow.text("Output", 12, 0.24, weight="bold")
            for raw in output.splitlines():
                for line in textwrap.wrap(raw, 96, subsequent_indent="      ") or [""]:
                    flow.text(line, 8.8, 0.151, family="DejaVu Sans Mono", color="#1a3d6d")
            flow.y -= 0.05
            for img in figures:
                flow.image(img)
            print(f"Assignment {n}: ok")
            if n == 12:
                print(output)
        flow.close()
        print("Pages:", pdf.get_pagecount())


if __name__ == "__main__":
    main()
