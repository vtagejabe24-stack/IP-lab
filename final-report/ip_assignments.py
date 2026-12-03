#%% 1
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
mean = gray.mean()
print(f"Case 1: mean threshold = {mean:.2f}")
t = int(input("Case 2: enter threshold: "))
b1 = np.where(gray > mean, 255, 0)
b2 = np.where(gray > t, 255, 0)

plt.figure(figsize=(10, 2.6))
for i, (img, title) in enumerate([(gray, "Grayscale"), (b1, "Mean threshold"), (b2, f"Threshold {t}")]):
    plt.subplot(1, 3, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 2
import numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

rgb = load_sample_image("china.jpg").astype(float)
g1 = rgb.sum(axis=2) / 3                                   # Case 1: mean of planes
w = np.array([float(input(f"Weight of {c}: ")) for c in "RGB"])
assert np.all((w >= 0) & (w <= 1)) and np.isclose(w.sum(), 1), "weights must add up to 1"
g2 = rgb @ w                                               # Case 2: weighted sum

plt.figure(figsize=(10, 2.6))
plt.subplot(131); plt.imshow(rgb.astype(np.uint8)); plt.title("RGB"); plt.axis("off")
plt.subplot(132); plt.imshow(g1, cmap="gray", vmin=0, vmax=255); plt.title("Mean"); plt.axis("off")
plt.subplot(133); plt.imshow(g2, cmap="gray", vmin=0, vmax=255); plt.title("Weighted"); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 3
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
binary = np.where(gray > gray.mean(), 255, 0).astype(np.uint8)
width = int(input("Border width (pixels): "))
color = int(input("Border gray level (0-255): "))

def add_border(img, value):
    h, w = img.shape
    out = np.full((h + 2 * width, w + 2 * width), value, np.uint8)
    out[width:width + h, width:width + w] = img
    return out

images = [add_border(gray, color), add_border(binary, 255 if color > 127 else 0),
          255 - gray, 255 - binary]
titles = ["Gray + border", "Binary + border", "Gray complement", "Binary complement"]
plt.figure(figsize=(11, 2.3))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(1, 4, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 4
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("flower.jpg"), cv2.COLOR_RGB2GRAY)
r = gray / 255.0
log_img = 255 * np.log(1 + r)                              # s = c log(1+r), c = 1
gamma = float(input("Gamma: "))
power_img = 255 * r ** gamma                               # s = c r^gamma, c = 1
r1, r2 = int(input("Input low r1: ")), int(input("Input high r2: "))
s1, s2 = int(input("Output low s1: ")), int(input("Output high s2: "))
stretched = np.interp(gray, [0, r1, r2, 255], [0, s1, s2, 255])

images = [gray, log_img, power_img, stretched]
titles = ["Original", "Log", f"Gamma {gamma}", "Contrast stretch"]
plt.figure(figsize=(11, 2.3))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(1, 4, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 5
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

src = cv2.cvtColor(load_sample_image("flower.jpg"), cv2.COLOR_RGB2GRAY)
ref = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)

def equalized_levels(img):
    return np.round(255 * np.cumsum(np.bincount(img.ravel(), minlength=256)) / img.size)

s, g = equalized_levels(src), equalized_levels(ref)
equalized = s[src].astype(np.uint8)
lut = np.array([np.argmin(np.abs(g - v)) for v in s], np.uint8)
matched = lut[src]
print(f"Contrast (std): original {src.std():.2f}, equalized {equalized.std():.2f}")

images = [src, equalized, ref, matched]
titles = ["Original", "Equalized", "Reference", "Matched"]
plt.figure(figsize=(11, 4))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 4, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
    plt.subplot(2, 4, i + 5); plt.hist(img.ravel(), 256, (0, 256))
plt.tight_layout(); plt.show()

#%% 6
import cv2, numpy as np, matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
n = int(input("Filter size (odd): "))
sigma = float(input("Sigma: "))
mode = {"zero": "constant", "replicate": "edge", "reflect": "reflect"}[input("Padding (zero/replicate/reflect): ")]

def convolve(img, k):
    padded = np.pad(img.astype(float), n // 2, mode=mode)
    return np.einsum("ijkl,kl->ij", sliding_window_view(padded, k.shape), k)

a = np.arange(n) - n // 2
x, y = np.meshgrid(a, a)
average = np.ones((n, n))
weighted = np.maximum(abs(x), abs(y)).astype(float)        # h = max(|x|,|y|)
gaussian = np.exp(-(x**2 + y**2) / (2 * sigma**2))
images = [gray] + [convolve(gray, k / k.sum()) for k in (average, weighted, gaussian)]
titles = ["Original", "Averaging", "Weighted", "Gaussian"]
plt.figure(figsize=(11, 2.3))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(1, 4, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 7
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
f = gray.astype(float)
lap = cv2.Laplacian(f, cv2.CV_64F, ksize=1)
lap_sharp = np.clip(f - lap, 0, 255)
gx, gy = cv2.Sobel(f, cv2.CV_64F, 1, 0), cv2.Sobel(f, cv2.CV_64F, 0, 1)
sobel = np.hypot(gx, gy); sobel = 255 * sobel / sobel.max()
canny = cv2.Canny(gray, 100, 200)
blurred = cv2.GaussianBlur(f, (5, 5), 3)                   # 5x5, sigma = 3
unsharp = np.clip(f + (f - blurred), 0, 255)

images = [gray, lap_sharp, sobel, np.clip(f + 0.3 * sobel, 0, 255),
          canny, np.clip(f + 0.3 * canny, 0, 255), blurred, unsharp]
titles = ["Original", "Laplacian sharpened", "Sobel gradient", "Sobel sharpened",
          "Canny edges", "Canny sharpened", "Gaussian blur", "Unsharp masked"]
plt.figure(figsize=(11, 4.4))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(2, 4, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 8
import numpy as np, matplotlib.pyplot as plt

rng = np.random.default_rng(42)
N = 100000
u = lambda: rng.random(N)
noises = {   # name: (from equation, inbuilt generator)
    "Uniform": (20 + 60 * u(), rng.uniform(20, 80, N)),
    "Gaussian": (25 * np.sqrt(-2 * np.log(1 - u())) * np.cos(2 * np.pi * u()), rng.normal(0, 25, N)),
    "Erlang": (sum(-np.log(1 - u()) / 0.1 for _ in range(3)), rng.gamma(3, 10, N)),
    "Exponential": (-np.log(1 - u()) / 0.05, rng.exponential(20, N)),
    "Rayleigh": (np.sqrt(-1800 * np.log(1 - u())), rng.rayleigh(30, N)),
}
plt.figure(figsize=(11, 4.4))
for i, (name, (own, lib)) in enumerate(noises.items()):
    print(f"{name:12s} equation mean={own.mean():6.2f} var={own.var():7.2f} | inbuilt mean={lib.mean():6.2f} var={lib.var():7.2f}")
    plt.subplot(2, 5, i + 1); plt.hist(own, 80); plt.title(name + " (equation)")
    plt.subplot(2, 5, i + 6); plt.hist(lib, 80, color="orange"); plt.title(name + " (inbuilt)")
plt.tight_layout(); plt.show()

#%% 9
import cv2, numpy as np, matplotlib.pyplot as plt
from scipy.signal import wiener
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
p = np.pad(gray.astype(int), 1, mode="edge")
lbp = np.zeros(gray.shape, int)
for bit, (dy, dx) in enumerate([(0,0), (0,1), (0,2), (1,2), (2,2), (2,1), (2,0), (1,0)]):
    lbp += (p[dy:dy + gray.shape[0], dx:dx + gray.shape[1]] >= gray) << (7 - bit)

rng = np.random.default_rng(42)
clip = lambda a: np.clip(a, 0, 255).astype(np.uint8)

def wiener_filter(img, k):
    with np.errstate(divide="ignore", invalid="ignore"):
        out = wiener(img.astype(float), (k, k))
    return clip(np.where(np.isfinite(out), out, img))      # flat patches keep their value
noisy = {"Gaussian": clip(gray + rng.normal(0, 20, gray.shape)),
         "Speckle": clip(gray + gray * rng.normal(0, 0.2, gray.shape))}
k = int(input("Window size (3 or 5): "))
plt.figure(figsize=(11, 4))
plt.subplot(2, 6, 1); plt.imshow(lbp, cmap="gray"); plt.title("LBP"); plt.axis("off")
for row, (name, img) in enumerate(noisy.items()):
    out = {"Noisy": img, "Wiener": wiener_filter(img, k),
           "Median": cv2.medianBlur(img, k), "Gaussian": cv2.GaussianBlur(img, (k, k), 1),
           "Bilateral": cv2.bilateralFilter(img, k, 50, 50)}
    print(f"{name} noise PSNR (dB):", ", ".join(f"{n}={cv2.PSNR(gray, o):.2f}" for n, o in out.items()))
    for col, (n, o) in enumerate(out.items()):
        plt.subplot(2, 6, row * 6 + col + 2); plt.imshow(o, cmap="gray"); plt.title(f"{name}: {n}", fontsize=9); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 10
import cv2, numpy as np, matplotlib.pyplot as plt
from sklearn.datasets import load_sample_image

gray = cv2.cvtColor(load_sample_image("china.jpg"), cv2.COLOR_RGB2GRAY)
start = int(input("Initial window size: "))
smax = int(input("Maximum window size Smax: "))
rng = np.random.default_rng(42)
noisy = gray.copy(); r = rng.random(gray.shape)
noisy[r < 0.15] = 0; noisy[r > 0.85] = 255                 # salt and pepper

def adaptive_median(img):
    pad = smax // 2
    p = np.pad(img, pad, mode="edge")
    out = img.copy()
    for i, j in np.ndindex(img.shape):
        for s in range(start, smax + 1, 2):
            h = s // 2
            w = p[i+pad-h:i+pad+h+1, j+pad-h:j+pad+h+1]
            lo, med, hi = int(w.min()), int(np.median(w)), int(w.max())
            if lo < med < hi:
                out[i, j] = img[i, j] if lo < img[i, j] < hi else med
                break
        else:
            out[i, j] = med
    return out

median, adaptive = cv2.medianBlur(noisy, start), adaptive_median(noisy)
print(f"PSNR: noisy={cv2.PSNR(gray, noisy):.2f}, median={cv2.PSNR(gray, median):.2f}, adaptive={cv2.PSNR(gray, adaptive):.2f} dB")

# Otsu: choose T that maximises between-class variance
prob = np.bincount(gray.ravel(), minlength=256) / gray.size
omega, mu = np.cumsum(prob), np.cumsum(prob * np.arange(256))
var = (mu[-1] * omega - mu) ** 2 / np.maximum(omega * (1 - omega), 1e-12)
var[(omega <= 0) | (omega >= 1 - 1e-9)] = 0
T = int(np.argmax(var))
print("Otsu threshold =", T)

images = [noisy, median, adaptive, gray, np.where(gray > T, 255, 0)]
titles = ["Noisy", "Median", "Adaptive median", "Grayscale", "Otsu"]
plt.figure(figsize=(11, 1.9))
for i, (img, title) in enumerate(zip(images, titles)):
    plt.subplot(1, 5, i + 1); plt.imshow(img, cmap="gray", vmin=0, vmax=255); plt.title(title); plt.axis("off")
plt.tight_layout(); plt.show()

#%% 11
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
np.set_printoptions(precision=2, suppress=True)
rng = np.random.default_rng(42)
show = lambda name, a: print(f"{name}: {np.array2string(np.asarray(a), separator=', ').replace(chr(10), '')}")

x = rng.integers(-5, 10, (3, 3)).astype(float);           show("Input", x)
padded = np.pad(x, 1);                                     show("Padded (P=1)", padded)
kernel = np.array([[1, 0, -1]] * 3)
conv = np.einsum("ijkl,kl->ij", sliding_window_view(padded, (3, 3)), kernel); show("Convolution", conv)
relu = np.maximum(0, conv);                                show("ReLU", relu)
show("Sigmoid", 1 / (1 + np.exp(-conv)))
windows = sliding_window_view(relu, (2, 2))
show("Max pooling", windows.max((2, 3)))
show("Min pooling", windows.min((2, 3)))
show("Global average pooling", round(relu.mean(), 3))
flat = relu.ravel();                                       show("Flatten", flat)
dense = np.maximum(0, flat @ rng.normal(0, 0.3, (9, 4)) + 0.1); show("Dense (9->4)", dense)
norm = (dense - dense.mean()) / np.sqrt(dense.var() + 1e-5); show("Batch norm", norm)
mask = rng.random(4) >= 0.5;                               show("Dropout (0.5)", norm * mask / 0.5)
best, wait = float("inf"), 0
for epoch, loss in enumerate([0.90, 0.71, 0.58, 0.52, 0.55, 0.57, 0.60, 0.64], 1):
    best, wait = (loss, 0) if loss < best else (best, wait + 1)
    if wait == 3:
        print(f"Early stopping at epoch {epoch}, best loss {best}")
        break

#%% 12
import os, zipfile
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import cv2, numpy as np, matplotlib.pyplot as plt, tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
tf.keras.utils.set_random_seed(42)

# 3 classes x 200 images from Tiny ImageNet
classes = {"n01443537": "goldfish", "n04146614": "school bus", "n07753592": "banana"}
X, y = [], []
with zipfile.ZipFile("data/tiny-imagenet-200.zip") as z:
    for label, wnid in enumerate(classes):
        for i in range(200):
            raw = np.frombuffer(z.read(f"tiny-imagenet-200/train/{wnid}/images/{wnid}_{i}.JPEG"), np.uint8)
            X.append(cv2.cvtColor(cv2.imdecode(raw, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB))
            y.append(label)
X, y = np.array(X, np.float32), np.array(y)
Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)
Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=0.50, stratify=yrest, random_state=42)
print("Classes:", ", ".join(classes.values()), "| train/val/test =", len(Xtr), len(Xva), len(Xte))

def fit(model, train, val, epochs, patience=6):
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    stop = callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)
    return model.fit(train, ytr, validation_data=(val, yva), epochs=epochs, batch_size=32,
                     callbacks=[stop], verbose=0)

def evaluate(name, pred):
    p, r, f, _ = precision_recall_fscore_support(yte, pred, average="macro", zero_division=0)
    print(f"{name:12s} accuracy={accuracy_score(yte, pred):.3f} precision={p:.3f} recall={r:.3f} F1={f:.3f}")
    return accuracy_score(yte, pred)

# Task 2: custom CNN
cnn = models.Sequential([layers.Input((64, 64, 3)), layers.Rescaling(1 / 255), layers.RandomFlip("horizontal")])
for filters in (32, 64, 128):
    for layer in (layers.Conv2D(filters, 3, padding="same"), layers.BatchNormalization(momentum=0.8),
                  layers.ReLU(), layers.MaxPooling2D()):
        cnn.add(layer)
for layer in (layers.GlobalAveragePooling2D(), layers.Dense(64, "relu"), layers.Dropout(0.5),
              layers.Dense(3, "softmax")):
    cnn.add(layer)
history = fit(cnn, Xtr, Xva, 60, patience=15)
h = history.history
best = int(np.argmin(h["val_loss"]))
print(f"Custom CNN: {len(h['loss'])} epochs, best epoch {best + 1}, "
      f"train loss={h['loss'][best]:.3f}, val loss={h['val_loss'][best]:.3f}")
scores = {"Custom CNN": evaluate("Custom CNN", cnn.predict(Xte, verbose=0).argmax(1))}

# Task 3: transfer learning (frozen ImageNet base + new classifier)
nets = {"VGG16": (applications.VGG16, applications.vgg16.preprocess_input),
        "MobileNet": (applications.MobileNet, applications.mobilenet.preprocess_input),
        "ResNet50": (applications.ResNet50, applications.resnet50.preprocess_input)}
for name, (build, prep) in nets.items():
    base = build(weights="imagenet", include_top=False, input_shape=(128, 128, 3), pooling="avg")
    features = [base.predict(prep(tf.image.resize(a, (128, 128)).numpy()), verbose=0)
                for a in (Xtr, Xva, Xte)]
    head = models.Sequential([layers.Input((features[0].shape[1],)), layers.Dropout(0.3),
                              layers.Dense(3, "softmax")])
    fit(head, features[0], features[1], 60)
    scores[name] = evaluate(name, head.predict(features[2], verbose=0).argmax(1))

plt.figure(figsize=(11, 3))
plt.subplot(121); plt.plot(h["loss"], label="training"); plt.plot(h["val_loss"], label="validation")
plt.title("Custom CNN loss curves"); plt.xlabel("epoch"); plt.legend()
plt.subplot(122); plt.bar(list(scores), list(scores.values())); plt.title("Test accuracy"); plt.ylim(0, 1.05)
plt.tight_layout(); plt.show()
