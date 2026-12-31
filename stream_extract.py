import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import pyloudnorm as pyln

warnings.filterwarnings("ignore")

URLS_CSV = Path("./urls.csv")
OUTPUT_CSV = Path("./audio_features.csv")
SAMPLE_RATE = 22050
MAX_DURATION_SEC = 90


def stream_audio_to_memory(url: str) -> np.ndarray:
    yt_cmd = [
        "yt-dlp",
        "-f", "bestaudio/best",
        "--no-playlist",
        "--extractor-args", "youtube:player_client=android,ios",
        "-o", "-",
        "--no-warnings",
        url,
    ]
    ffmpeg_cmd = [
        "ffmpeg", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-t", str(MAX_DURATION_SEC),
        "-loglevel", "error", "pipe:1",
    ]
    yt_proc = subprocess.Popen(yt_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=yt_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    yt_proc.stdout.close()

    raw_bytes, ff_err = ff_proc.communicate()
    yt_err = yt_proc.stderr.read().decode("utf-8", errors="ignore").strip()
    yt_proc.wait()

    if not raw_bytes:
        raise RuntimeError(
            f"스트림 로드 실패 | yt-dlp: {yt_err or '없음'} | ffmpeg: {ff_err.decode('utf-8', errors='ignore').strip()}"
        )
    return np.frombuffer(raw_bytes, dtype=np.float32).copy()


def extract_kpis(y: np.ndarray, sr: int) -> dict:
    duration_sec = len(y) / sr
    tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
    bpm = float(tempo[0]) if np.ndim(tempo) > 0 else float(tempo)
    spectral_centroid_hz = float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)[0]))
    lufs = float(pyln.Meter(sr).integrated_loudness(y))
    if np.isinf(lufs) or np.isnan(lufs):
        lufs = -70.0
    rms = librosa.feature.rms(y=y)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=1.0)
    dynamic_range_db = float(np.percentile(rms_db, 95) - np.percentile(rms_db, 5))

    y_3s = y[: int(min(len(y), sr * 3))]
    rms_3s = librosa.feature.rms(y=y_3s)[0]
    rms_3s_db = librosa.amplitude_to_db(np.maximum(rms_3s, 1e-10), ref=1.0)
    first_3s_delta_db = float(np.max(rms_3s_db) - np.min(rms_3s_db))
    track_mean_rms = float(np.mean(rms))
    first_3s_vs_track_ratio = round(float(np.mean(rms_3s)) / track_mean_rms, 3) if track_mean_rms > 0 else 0.0

    return {
        "duration_sec": round(duration_sec, 2),
        "bpm": round(bpm, 1),
        "spectral_centroid_hz": round(spectral_centroid_hz, 1),
        "lufs": round(lufs, 2),
        "dynamic_range_db": round(dynamic_range_db, 2),
        "first_3s_delta_db": round(first_3s_delta_db, 2),
        "first_3s_vs_track_ratio": first_3s_vs_track_ratio,
    }


def main():
    if not URLS_CSV.exists():
        return
    urls_df = pd.read_csv(URLS_CSV).dropna(subset=["url"])
    existing_df = pd.read_csv(OUTPUT_CSV) if OUTPUT_CSV.exists() else pd.DataFrame()
    processed_urls = set(existing_df.get("source_url", pd.Series(dtype=str)).dropna())

    new_rows = []
    for _, row in urls_df.iterrows():
        url = str(row["url"]).strip()
        if url in processed_urls:
            continue
        title = str(row.get("title", "")).strip() or url.split("/")[-1]
        category = str(row.get("category", "")).strip()
        try:
            y = stream_audio_to_memory(url)
            kpis = extract_kpis(y, SAMPLE_RATE)
            new_rows.append({
                "filename": title, "category": category, **kpis,
                "source_url": url, "analyzed_at": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
            })
        except Exception as e:
            print(f"[실패] {title}: {e}")

    if new_rows:
        updated_df = pd.concat([existing_df, pd.DataFrame(new_rows)], ignore_index=True)
        updated_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
