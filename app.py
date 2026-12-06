import os, glob
import numpy as np, pandas as pd, streamlit as st
import tensorflow as tf, torch, torchvision
import torchvision.transforms.functional as TF
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO
from torchvision.models.detection import ssd300_vgg16, retinanet_resnet50_fpn

st.set_page_config(page_title="Face Mask Detection", layout="wide")
st.title("Face Mask Detection")

DET_CLASSES = ["with_mask", "without_mask", "mask_weared_incorrect"]  # data.yaml ka order
CLS_CLASSES = ["mask_weared_incorrect", "with_mask", "without_mask"]  # Keras (alphabetical) order
COLORS = [(0, 170, 0), (220, 0, 0), (255, 140, 0)]
DATA = "/content/yolo_data"

DET_MODELS = {"YOLOv8n": "best.pt", "SSD300": "ssd_mask.pth", "RetinaNet": "retinanet_mask.pth"}
CLS_MODELS = {"MobileNetV2": "mobilenet.keras", "CNN": "cnn.keras", "ResNet50": "resnet50.keras"}
det_avail = [k for k, v in DET_MODELS.items() if os.path.exists(v)]
cls_avail = [k for k, v in CLS_MODELS.items() if os.path.exists(v)]
if not det_avail:
    st.error("best.pt nahi mili. Pehle YOLO ki weights /content mein copy karein.")
    st.stop()


@st.cache_resource
def load_det(name):
    if name == "YOLOv8n":
        return YOLO("best.pt")
    if name == "SSD300":
        m = ssd300_vgg16(weights=None, weights_backbone=None, num_classes=4)
        m.load_state_dict(torch.load("ssd_mask.pth", map_location="cpu"))
    else:
        m = retinanet_resnet50_fpn(weights=None, weights_backbone=None, num_classes=4)
        m.load_state_dict(torch.load("retinanet_mask.pth", map_location="cpu"))
    return m.eval()


@st.cache_resource
def load_cls(name):
    return tf.keras.models.load_model(CLS_MODELS[name])


def dedupe(boxes, scores, cls, thr):
    keep = []
    for i in np.argsort(-scores):
        ok = True
        for j in keep:
            x1, y1 = max(boxes[i][0], boxes[j][0]), max(boxes[i][1], boxes[j][1])
            x2, y2 = min(boxes[i][2], boxes[j][2]), min(boxes[i][3], boxes[j][3])
            inter = max(0, x2 - x1) * max(0, y2 - y1)
            ai = (boxes[i][2] - boxes[i][0]) * (boxes[i][3] - boxes[i][1])
            aj = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])
            if inter / max(min(ai, aj), 1e-6) > thr:
                ok = False
                break
        if ok:
            keep.append(int(i))
    keep = np.array(keep, dtype=int)
    return boxes[keep], scores[keep], cls[keep]


def detect(img, name, conf, iou, overlap):
    model = load_det(name)
    if name == "YOLOv8n":
        arr = np.ascontiguousarray(np.array(img)[:, :, ::-1])  # YOLO ko BGR chahiye
        r = model.predict(arr, conf=conf, iou=iou, agnostic_nms=True, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy().reshape(-1, 4)
        scores = r.boxes.conf.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
    else:
        with torch.no_grad():
            o = model([TF.to_tensor(img)])[0]
        k = o["scores"] >= conf
        b, s, l = o["boxes"][k], o["scores"][k], o["labels"][k]
        keep = torchvision.ops.nms(b, s, iou) if len(b) else torch.zeros(0, dtype=torch.long)
        boxes = b[keep].numpy().reshape(-1, 4)
        scores = s[keep].numpy()
        cls = (l[keep] - 1).numpy().astype(int)
    return dedupe(boxes, scores, cls, overlap)


def draw(img, boxes, cls, scores=None):
    out = img.copy()
    d = ImageDraw.Draw(out)
    for n, (b, c) in enumerate(zip(boxes, cls)):
        col = COLORS[int(c)]
        d.rectangle([float(x) for x in b], outline=col, width=3)
        t = DET_CLASSES[int(c)] + (f" {scores[n]:.2f}" if scores is not None else "")
        d.text((float(b[0]), max(0.0, float(b[1]) - 12)), t, fill=col)
    return out


def read_gt(path, W, H):
    boxes, cls = [], []
    if os.path.exists(path):
        for line in open(path).read().splitlines():
            if line.strip():
                c, xc, yc, w, h = line.split()
                xc, yc, w, h = map(float, (xc, yc, w, h))
                boxes.append([(xc - w / 2) * W, (yc - h / 2) * H, (xc + w / 2) * W, (yc + h / 2) * H])
                cls.append(int(c))
    return np.array(boxes).reshape(-1, 4), np.array(cls, dtype=int)


@st.cache_data
def class_counts():
    rows = []
    for s in ["train", "val", "test"]:
        cnt = {c: 0 for c in DET_CLASSES}
        for f in glob.glob(f"{DATA}/labels/{s}/*.txt"):
            for line in open(f).read().splitlines():
                if line.strip():
                    cnt[DET_CLASSES[int(line.split()[0])]] += 1
        rows.append(pd.Series(cnt, name=s))
    return pd.DataFrame(rows)


# ---------- Sidebar ----------
st.sidebar.header("Settings")
det_name = st.sidebar.selectbox("Detection model", det_avail)
conf = st.sidebar.slider("Confidence", 0.05, 0.99, 0.25, 0.05)
iou = st.sidebar.slider("IoU (NMS)", 0.30, 0.90, 0.50, 0.05)
overlap = st.sidebar.slider("Duplicate box filter", 0.2, 0.9, 0.5, 0.05)
cls_name = st.sidebar.selectbox("Classification model", cls_avail) if cls_avail else None

# ---------- Upload ----------
file = st.file_uploader("Apni image upload karein (Preprocessing, Detection, Classification ke liye)",
                        type=["jpg", "jpeg", "png", "jfif"])
img, dets = None, None
if file:
    img = Image.open(file).convert("RGB")
    dets = detect(img, det_name, conf, iou, overlap)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Dataset & Annotations", "Preprocessing", "Detection", "Classification", "Model Comparison"])

# ---------- Tab 1: Dataset & Annotations ----------
with tab1:
    if not os.path.isdir(f"{DATA}/images"):
        st.info("yolo_data folder nahi mila. FINAL-2 cell chalayein.")
    else:
        st.subheader("Annotations (bounding boxes) ki tadaad")
        counts = class_counts()
        st.dataframe(counts)
        st.bar_chart(counts)
        split = st.selectbox("Split", ["train", "val", "test"], index=2)
        files = sorted(os.listdir(f"{DATA}/images/{split}"))
        idx = st.slider("Image number", 0, len(files) - 1, 0)
        f = files[idx]
        im = Image.open(f"{DATA}/images/{split}/{f}").convert("RGB")
        W, H = im.size
        gb, gc = read_gt(f"{DATA}/labels/{split}/{os.path.splitext(f)[0]}.txt", W, H)
        pb, ps, pc = detect(im, det_name, conf, iou, overlap)
        c1, c2, c3 = st.columns(3)
        c1.image(im, caption=f"Original: {f}")
        c2.image(draw(im, gb, gc), caption=f"Annotations (asli boxes): {len(gb)}")
        c3.image(draw(im, pb, pc, ps), caption=f"{det_name} prediction: {len(pb)}")

# ---------- Tab 2: Preprocessing ----------
with tab2:
    st.subheader("Preprocessing steps")
    src, src_name = img, "Upload ki hui image"
    if src is None and os.path.isdir(f"{DATA}/images/test"):
        fs = sorted(os.listdir(f"{DATA}/images/test"))
        if fs:
            src, src_name = Image.open(f"{DATA}/images/test/{fs[0]}").convert("RGB"), "Dataset ki sample image"
    if src is None:
        st.info("Image upload karein ya dataset folder tayyar karein.")
    else:
        resized = src.resize((224, 224))
        arr = np.array(resized, dtype="float32") / 255.0
        aug = ImageOps.mirror(resized).rotate(15)
        c1, c2, c3, c4 = st.columns(4)
        c1.image(src, caption=f"1. Original {src.size} ({src_name})")
        c2.image(resized, caption="2. Resize 224x224")
        c3.image(arr, caption=f"3. Normalize /255 (range {arr.min():.2f} se {arr.max():.2f})")
        c4.image(aug, caption="4. Augmentation (flip + 15 degree rotate)")
        st.write("- Pehle pixel values 0 se 255 hoti hain, normalize ke baad 0 se 1.")
        st.write("- Augmentation: horizontal flip aur random rotation (training ke waqt).")
        st.write("- Split: train 70%, validation 15%, test 15%.")
        if os.path.isdir(f"{DATA}/images"):
            st.write({s: len(os.listdir(f"{DATA}/images/{s}")) for s in ["train", "val", "test"]})

# ---------- Tab 3: Detection ----------
with tab3:
    if img is None:
        st.info("Upar se image upload karein.")
    else:
        b, s, c = dets
        st.image(draw(img, b, c, s), caption=f"{det_name} detection")
        st.write(f"Faces detected: {len(b)}")
        for sc, cl in zip(s, c):
            st.write(f"- {DET_CLASSES[int(cl)]} ({sc * 100:.1f}%)")

# ---------- Tab 4: Classification ----------
with tab4:
    if img is None:
        st.info("Upar se image upload karein.")
    elif cls_name is None:
        st.warning("Koi classification model file nahi mili (mobilenet.keras, cnn.keras, resnet50.keras).")
    else:
        model = load_cls(cls_name)
        W, H = img.size
        crops = [(img, "Poori image")] if len(dets[0]) == 0 else []
        for i, (x1, y1, x2, y2) in enumerate(dets[0].astype(int)):
            crops.append((img.crop((max(0, x1), max(0, y1), min(W, x2), min(H, y2))), f"Face {i + 1}"))
        cols = st.columns(min(len(crops), 4))
        for k, (cr, label) in enumerate(crops):
            x = np.array(cr.resize((224, 224)), dtype="float32")[None]
            p = model.predict(x, verbose=0)[0]
            with cols[k % len(cols)]:
                st.image(cr, caption=label, width=200)
                st.write(f"**{CLS_CLASSES[int(p.argmax())]}** ({p.max() * 100:.1f}%) - {cls_name}")

# ---------- Tab 5: Model Comparison ----------
with tab5:
    if os.path.exists("cls_results.csv"):
        d = pd.read_csv("cls_results.csv", index_col=0)
        if "Model" in d.columns:
            d = d.set_index("Model")
        st.subheader("Classification models")
        st.dataframe(d)
        st.bar_chart(d)
    else:
        st.info("cls_results.csv abhi nahi bani.")
    if os.path.exists("det_results.csv"):
        d = pd.read_csv("det_results.csv", index_col=0)
        st.subheader("Detection models")
        st.dataframe(d)
        st.bar_chart(d[[c for c in d.columns if c != "FPS"]])
        if "FPS" in d.columns:
            st.bar_chart(d[["FPS"]])
    else:
        st.info("det_results.csv abhi nahi bani.")
    st.subheader("YOLO training graphs")
    for nm in ["results.png", "confusion_matrix.png"]:
        ps = sorted(glob.glob(f"/content/runs/**/{nm}", recursive=True), key=lambda p: "mask_yolo" not in p)
        if ps:
            st.image(ps[0], caption=nm)
