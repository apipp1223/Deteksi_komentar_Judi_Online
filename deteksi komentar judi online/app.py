import gradio as gr
import re
import pandas as pd
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from googleapiclient.discovery import build
from tqdm import tqdm
import tempfile
import sys
import os

print(sys.executable)

# --- Load Model Judol ---
model_dir = 'model_judol'
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model = AutoModelForSequenceClassification.from_pretrained(model_dir)

# --- YouTube API Key ---
API_KEY = os.environ.get("YOUTUBE_API_KEY")
youtube = build('youtube', 'v3', developerKey=API_KEY)

# --- Ekstrak Video ID dari URL ---
def extract_video_id(url):
    pattern = r'(?:v=|youtu\.be/)([a-zA-Z0-9_-]{11})'
    match = re.search(pattern, url)
    return match.group(1) if match else None

# --- Ambil Komentar dari YouTube API ---
def get_comments(video_id, max_comments=1000):
    comments = []
    nextPageToken = None
    while len(comments) < max_comments:
        request = youtube.commentThreads().list(
            part="snippet",
            videoId=video_id,
            maxResults=1000,
            pageToken=nextPageToken
        )
        response = request.execute()
        for item in response['items']:
            comment = item['snippet']['topLevelComment']['snippet']['textDisplay']
            comments.append(comment)
            if len(comments) >= max_comments:
                break
        nextPageToken = response.get('nextPageToken')
        if not nextPageToken:
            break
    return comments

# --- Deteksi Komentar Judol ---
def detect_judol(comments):
    results = []
    for comment in tqdm(comments, desc="Menganalisa Komentar"):
        inputs = tokenizer(comment, return_tensors="pt", truncation=True, padding=True)
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)
        label = torch.argmax(probs).item()
        confidence = probs[0][label].item()
        results.append({
            "comment": comment,
            "label": "Judi Online" if label == 1 else "Normal",  # Ubah label di sini
            "confidence": round(confidence, 3)
        })
    return results

def process_link(youtube_url):
    video_id = extract_video_id(youtube_url)
    if not video_id:
        return "Link YouTube tidak valid.", None, None, None

    comments = get_comments(video_id, max_comments=1000)
    if not comments:
        return "Tidak ada komentar yang berhasil diambil.", None, None, None

    hasil = detect_judol(comments)
    df = pd.DataFrame(hasil)

    total = len(df)
    judi_count = len(df[df['label'] == 'Judi Online'])
    normal_count = len(df[df['label'] == 'Normal'])

    if total == 0:
        persentase_judi = 0
        persentase_normal = 0
    else:
        persentase_judi = round(judi_count / total * 100, 2)
        persentase_normal = round(normal_count / total * 100, 2)

    presentase_text = f"""
Jumlah komentar diambil: {total}
Persentase Judi Online: {persentase_judi}%
Persentase Normal: {persentase_normal}%
"""

    hasil_text = "Berikut hasil deteksi semua komentar:"
    df['confidence'] = df['confidence'].apply(lambda x: f"{x:.6f}")
    all_df = df[['label', 'confidence', 'comment']].rename(
        columns={"label": "Label", "confidence": "Confidence", "comment": "Komentar"}
    )

    # --- Buat Pie Chart ---
    fig, ax = plt.subplots()
    ax.pie(
        [judi_count, normal_count],
        labels=["Judi Online", "Normal"],
        autopct='%1.1f%%',
        startangle=90,
        colors=["#e753fe", "#7a1f91"]
    )
    ax.axis('equal')

    return hasil_text, all_df, presentase_text, fig




# --- CSS tetap pakai dari final_deteksi_youtube.py ---
custom_css = """
body {
    background-color: #f5e6ff !important;
}
.gradio-container {
    background-color: #f5e6ff !important;
}
h1, h2, h3, .title {
    color: #450050 !important;
    text-shadow: 0 0 8px rgba(122, 31, 145, 0.6), 0 0 12px rgba(231, 83, 254, 0.5);
    font-weight: bold;
}

/* Description Text */
p, .description, .prose p {
    color: #450050 !important;
    font-size: 16px !important;
    font-weight: 600 !important;
    text-shadow: 0 0 6px rgba(255, 255, 255, 0.7),
                 0 0 12px rgba(231, 83, 254, 0.6); 
    animation: glowPulse 2.5s infinite alternate;
}
@keyframes glowPulse {
    0% {
        text-shadow: 0 0 4px rgba(255,255,255,0.6),
                     0 0 8px rgba(231, 83, 254, 0.4);
    }
    100% {
        text-shadow: 0 0 8px rgba(255,255,255,0.9),
                     0 0 16px rgba(231, 83, 254, 0.8);
    }
}

/* Label */
label, .label {
    color: #450050 !important;
    font-weight: bold;
}

/* Tombol */
button.primary {
    background-color: #e753fe !important;
    color: white !important;
    border-radius: 10px;
    font-weight: bold;
    box-shadow: 0 4px 12px rgba(231, 83, 254, 0.5);
    transition: 0.3s;
}
button.primary:hover {
    background-color: #7a1f91 !important;
    box-shadow: 0 6px 16px rgba(122, 31, 145, 0.6);
}
button.secondary {
    background-color: #7a1f91 !important;
    color: white !important;
    border-radius: 10px;
    box-shadow: 0 4px 12px rgba(122, 31, 145, 0.5);
    transition: 0.3s;
}
button.secondary:hover {
    background-color: #450050 !important;
    box-shadow: 0 6px 16px rgba(69, 0, 80, 0.6);
}

/* Input & Textarea */
input, textarea, .wrap.svelte-1ipelgc, .wrap.svelte-1f354aw {
    background-color: #ffffff !important;
    color: #450050 !important;
    border: 2px solid #ff9dff !important;
    border-radius: 8px !important;
    box-shadow: 0 0 12px rgba(231, 83, 254, 0.4);
    transition: 0.3s;
}
input:focus, textarea:focus {
    box-shadow: 0 0 18px rgba(231, 83, 254, 0.8);
    border-color: #e753fe !important;
}

/* DataFrame */
.dataframe thead {
    background-color: #7a1f91 !important;
    color: white !important;
}
.dataframe tbody {
    background-color: #ffffff !important;
    color: #450050 !important;
}
"""

# --- Interface Gradio ---
iface = gr.Interface(
    fn=process_link,
    inputs=gr.Textbox(label="Masukkan Link YouTube"),
    outputs=[
        gr.Textbox(label="Hasil Deteksi"),
        gr.Dataframe(label="Hasil Semua Komentar", headers=["Label", "Confidence", "Komentar"]),
        gr.Textbox(label="Persentase Judi Online & Normal"),
        gr.Plot(label="Diagram Persentase Judi Online vs Normal"),
    ],
    title="Deteksi Komentar Judol dari YouTube",
    description="Masukkan link video YouTube, klik Deteksi, dan sistem akan menampilkan komentar yang mengandung unsur Judol (judi online) beserta persentasenya.",
    css=custom_css,
    submit_btn="Deteksi",
    clear_btn="Clear"
)

iface.launch()