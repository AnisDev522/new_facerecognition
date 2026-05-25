# Face Recognition — InsightFace + ArcFace

แม่นยำ รวดเร็ว ทำงานแบบ **offline** ไม่ใช้ Database ใด ๆ

ใช้ **InsightFace** (`buffalo_l` — detection + ArcFace recognition) ในการตรวจจับและรู้จำใบหน้า ทำงานได้ทั้งบน CPU และ GPU

---

## โครงสร้างโปรเจกต์

```
face_recognition_project/
├── main.py                  # เมนูหลัก
├── config.py                # config ทั้งหมด (threshold, paths, model)
├── face_engine.py           # core engine: detect, embed, recognize, draw
├── register_faces.py        # สร้าง embeddings จาก known_faces/
├── recognize_image.py       # recognize จากรูปภาพ
├── recognize_webcam.py      # recognize จาก webcam real-time
├── requirements.txt
├── known_faces/             # 👉 ใส่รูปคนที่รู้จักที่นี่
│   ├── Anis/
│   │   ├── 1.jpg
│   │   └── 2.jpg
│   └── John/
│       └── 1.jpg
├── test_images/             # รูปทดสอบ
│   └── test.jpg
├── embeddings/              # ไฟล์ embeddings (.pkl)
│   └── face_embeddings.pkl
└── outputs/                 # ผลลัพธ์รูปที่ผ่านการ recognize
```

---

## ติดตั้ง (Installation)

### 1. สร้าง Virtual Environment (แนะนำ)

```bash
cd face_recognition_project
python -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows
```

### 2. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) GPU Acceleration

ถ้ามี NVIDIA GPU และต้องการความเร็วสูงขึ้น:

```bash
pip uninstall onnxruntime
pip install onnxruntime-gpu
```

และตั้งค่า `GPU_SUPPORT = True` ใน `config.py` (default อยู่แล้ว)

> **Note:** ครั้งแรกที่รัน InsightFace จะ download model `buffalo_l` (~330 MB) โดยอัตโนมัติ

---

## วิธีใช้งาน

### 1️⃣ Register Faces — สร้าง Embeddings

ใส่รูปคนที่รู้จักใน `known_faces/<ชื่อคน>/` แล้วรัน:

```bash
python register_faces.py
```

หรือผ่านเมนูหลัก:
```bash
python main.py   → เลือก 1
```

**กฎการเตรียมรูป:**
- 1 โฟลเดอร์ = 1 คน, ชื่อโฟลเดอร์ = ชื่อที่ต้องการแสดง
- ใส่ได้หลายรูปต่อคน (แนะนำ 3-5 รูป หลากหลายมุม)
- รูปที่มีหลายหน้า → ระบบจะเลือกหน้าที่ใหญ่ที่สุด
- รองรับ `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

ผลลัพธ์: ไฟล์ `embeddings/face_embeddings.pkl`

### 2️⃣ Recognize จากรูปภาพ

```bash
python recognize_image.py test_images/test.jpg
```

หรือ:
```bash
python main.py   → เลือก 2  → ใส่ path รูป
```

ผลลัพธ์:
- หน้าต่าง OpenCV แสดงรูปพร้อม bounding box + ชื่อ + score
- บันทึกรูปผลลัพธ์ใน `outputs/`

### 3️⃣ Recognize จาก Webcam (Real-time)

```bash
python recognize_webcam.py
```

หรือ:
```bash
python main.py   → เลือก 3
```

- ประมวลผลทุก 5 frame (ปรับได้ใน `config.py` → `PROCESS_EVERY_N_FRAMES`)
- กด **q** เพื่อออก

---

## การปรับ Threshold ให้แม่นขึ้น

Threshold ตั้งไว้ที่ `0.45` ใน `config.py` — เป็นค่า cosine similarity (0..1)

| Threshold | ผลลัพธ์ |
|-----------|---------|
| **ต่ำ** (0.30) | หลวม — มีโอกาส false-positive สูง (จำคนผิด) |
| **กลาง** (0.45) | ค่าสมดุล (default) |
| **สูง** (0.60) | เข้มงวด — คนรู้จักอาจกลายเป็น UNKNOWN |

**วิธีปรับ:**
1. เปิด `config.py`
2. เปลี่ยน `THRESHOLD = 0.45` เป็นค่าที่ต้องการ
3. ทดสอบซ้ำด้วย `recognize_image.py` หรือ `recognize_webcam.py`

ถ้าคนรู้จักถูก detect เป็น "UNKNOWN" → **ลด threshold**  
ถ้าคนไม่รู้จักถูก detect เป็นชื่อ → **เพิ่ม threshold**

---

## Error Handling

| ปัญหา | วิธีแก้ |
|-------|--------|
| `Embeddings file not found` | รัน `python register_faces.py` ก่อน |
| `No faces detected in the image` | รูปอาจไม่มีหน้าชัด หรือคนละมุม ลองเปลี่ยนรูป |
| `Cannot open webcam` | ตรวจสอบว่ากล้องถูกใช้โดยแอปอื่นอยู่หรือไม่ |
| `onnxruntime` error | ลอง `pip install --upgrade onnxruntime` |
| InsightFace download ช้า | Download manual จาก [insightface models](https://github.com/deepinsight/insightface) |

---

## Tech Stack

- **InsightFace** — SOTA face detection + ArcFace recognition
- **buffalo_l** — Pre-trained model (detection + gender/age/recognition)
- **ONNX Runtime** — Fast inference
- **OpenCV** — Image I/O และ rendering
- **NumPy** — Vector operations, cosine similarity

---

## License

MIT — ใช้ได้อิสระ ทั้งส่วนตัวและเชิงพาณิชย์
