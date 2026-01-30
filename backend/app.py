from fastapi import FastAPI, UploadFile, File
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO
from fastapi.responses import RedirectResponse
from fastapi.responses import FileResponse
import pandas as pd

import os
import json
import uuid
import shutil
from datetime import datetime


UPLOAD_DIR = "data/uploads"
RESULT_DIR = "data/results"
HISTORY_PATH = "data/history.json"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(HISTORY_PATH), exist_ok=True)

if not os.path.exists(HISTORY_PATH):
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)

model = YOLO("yolov8n-seg.pt")

app = FastAPI()
app.mount("/results", StaticFiles(directory=RESULT_DIR), name="results")


def safe_ext(filename: str) -> str:
    base = os.path.basename(filename or "")
    _, ext = os.path.splitext(base)
    ext = ext.lower()
    if ext in [".jpg", ".jpeg", ".png", ".bmp", ".webp"]:
        return ext
    return ".jpg"


def process_image(input_path: str) -> tuple[int, str]:
    results = model(input_path, device=0, classes=[0], conf=0.35, iou=0.5)
    r = results[0]

    keep = []
    if r.boxes is not None and len(r.boxes) > 0:
        h, w = r.orig_shape
        min_area = 0.035 * w * h

        for i, box in enumerate(r.boxes.xyxy):
            x1, y1, x2, y2 = box.tolist()
            area = (x2 - x1) * (y2 - y1)
            if area >= min_area:
                keep.append(i)

    if keep:
        r.boxes = r.boxes[keep]
        if r.masks is not None:
            r.masks.data = r.masks.data[keep]
    else:
        r.boxes = None
        r.masks = None

    if r.masks is not None:
        count = int(r.masks.data.shape[0])
    elif r.boxes is not None:
        count = int(len(r.boxes))
    else:
        count = 0

    out_name = f"{uuid.uuid4().hex}.jpg"
    out_path = os.path.join(RESULT_DIR, out_name)
    r.save(filename=out_path)

    return count, out_name






def load_history() -> list[dict]:
    try:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def save_record(original_filename: str, count: int, result_name: str):
    rec = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "filename": os.path.basename(original_filename or "upload"),
        "count": int(count),
        "result_name": result_name,
    }
    data = load_history()
    data.append(rec)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


@app.get("/", response_class=HTMLResponse)
def index():
    return """
    <html>
      <body>
        <h2>Подсчет гостей за столом</h2>
        <form action="/process" method="post" enctype="multipart/form-data">
          <input type="file" name="file" accept="image/*" required />
          <button type="submit">Запустить</button>
        </form>
        <br>
        <a href="/history">История</a>
      </body>
    </html>
    """


@app.post("/process", response_class=HTMLResponse)
def process(file: UploadFile = File(...)):
    ext = safe_ext(file.filename)
    in_name = f"{uuid.uuid4().hex}{ext}"
    input_path = os.path.join(UPLOAD_DIR, in_name)

    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    count, result_name = process_image(input_path)
    save_record(file.filename, count, result_name)

    return f"""
    <html>
      <body>
        <h3>Количество гостей: {count}</h3>
        <img src="/results/{result_name}" style="max-width:900px;" />
        <br><br>
        <a href="/">Назад</a> | <a href="/history">История</a>
      </body>
    </html>
    """


@app.get("/history", response_class=HTMLResponse)
def history():
    data = load_history()
    if not data:
        return """
        <html>
          <body>
            <h2>История запросов</h2>
            <p>История пуста</p>
            <a href="/">Назад</a>
          </body>
        </html>
        """

    rows = ""
    for r in reversed(data[-100:]):
        ts = r.get("timestamp", "")
        fn = r.get("filename", "")
        cnt = r.get("count", "")
        res = r.get("result_name", "")
        link = f'<a href="/results/{res}" target="_blank">{res}</a>' if res else ""
        rows += f"<tr><td>{ts}</td><td>{fn}</td><td>{cnt}</td><td>{link}</td></tr>"

    return f"""
    <html>
      <body>
        <h2>История запросов</h2>
        <table border="1" cellpadding="6" cellspacing="0">
          <tr>
            <th>Время</th>
            <th>Файл</th>
            <th>Гости</th>
            <th>Результат</th>
          </tr>
          {rows}
        </table>
        <br>
        <form action="/history/clear" method="post" onsubmit="return confirm('Очистить историю?');">
          <button type="submit">Очистить историю</button>
        </form>
        <br>
        <a href="/">Назад</a>
        <br>
        <a href="/report/excel">Скачать Excel-отчет</a>
        <br><br>
      </body>
    </html>
    """

@app.post("/history/clear")
def clear_history():
    for folder in [RESULT_DIR, UPLOAD_DIR]:
        if os.path.isdir(folder):
            for name in os.listdir(folder):
                path = os.path.join(folder, name)
                if os.path.isfile(path):
                    try:
                        os.remove(path)
                    except Exception:
                        pass

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump([], f, ensure_ascii=False, indent=2)

    return RedirectResponse(url="/history", status_code=303)

@app.get("/report/excel")
def report_excel():
    data = load_history()
    if not data:
        with open(HISTORY_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

    df = pd.DataFrame(data)
    if df.empty:
        df = pd.DataFrame(columns=["timestamp", "filename", "count", "result_name"])

    report_path = "data/report.xlsx"
    with pd.ExcelWriter(report_path, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="history")

        stats = {
            "requests_total": [len(df)],
            "avg_count": [float(df["count"].mean()) if "count" in df and len(df) else 0.0],
            "max_count": [int(df["count"].max()) if "count" in df and len(df) else 0],
            "min_count": [int(df["count"].min()) if "count" in df and len(df) else 0],
        }
        pd.DataFrame(stats).to_excel(writer, index=False, sheet_name="stats")

    return FileResponse(report_path, filename="report.xlsx")
