#!/bin/zsh
set -e

REPO_URL="https://github.com/tapetum-official/sonic-archive.git"
PROJECT_DIR="sonic-archive"

mkdir -p "$PROJECT_DIR/.github/workflows"
cd "$PROJECT_DIR"

cat << 'EOF' > urls.csv
url,title,category
https://www.youtube.com/watch?v=jfKfPfyJRdk,Lofi_Girl_Beat_Study,lofi
EOF

cat << 'EOF' > requirements.txt
librosa
pyloudnorm
pandas
numpy
yt-dlp
EOF

cat << 'EOF' > stream_extract.py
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
    yt_cmd = ["yt-dlp", "-f", "bestaudio/best", "-o", "-", "--quiet", "--no-warnings", url]
    ffmpeg_cmd = [
        "ffmpeg", "-i", "pipe:0", "-f", "f32le", "-acodec", "pcm_f32le",
        "-ac", "1", "-ar", str(SAMPLE_RATE), "-t", str(MAX_DURATION_SEC),
        "-loglevel", "error", "pipe:1",
    ]
    yt_proc = subprocess.Popen(yt_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    ff_proc = subprocess.Popen(ffmpeg_cmd, stdin=yt_proc.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    yt_proc.stdout.close()
    raw_bytes, ff_err = ff_proc.communicate()
    yt_proc.wait()
    if not raw_bytes:
        raise RuntimeError(f"스트림 로드 실패: {ff_err.decode('utf-8', errors='ignore')}")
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
EOF

cat << 'EOF' > .github/workflows/update_sonic_archive.yml
name: Update Sonic Archive CSV

on:
  schedule:
    - cron: "0 0 * * 1"
  workflow_dispatch:

permissions:
  contents: write

jobs:
  extract-audio-kpis:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.11"
      - run: sudo apt-get update && sudo apt-get install -y ffmpeg
      - run: pip install -r requirements.txt
      - run: python stream_extract.py
      - run: |
          git config user.name "github-actions[bot]"
          git config user.email "github-actions[bot]@users.noreply.github.com"
          git add audio_features.csv
          git diff --staged --quiet || git commit -m "chore: update audio_features.csv [auto]"
          git push
EOF

cat << 'EOF' > index.html
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SONIC ARCHIVE — Non-Verbal Audio Ledger</title>
<style>
  :root { --bg: #FAFAFA; --fg: #111111; --muted: #666666; --line: #E2E2E2; --accent: #FF3B00; }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { background: var(--bg); color: var(--fg); font-family: -apple-system, BlinkMacSystemFont, "Pretendard", sans-serif; line-height: 1.5; }
  .mono { font-family: "SF Mono", "JetBrains Mono", Menlo, monospace; font-size: 12px; }
  .serif { font-family: Georgia, "Times New Roman", serif; }
  header { display: flex; justify-content: space-between; align-items: baseline; padding: 24px 32px; border-bottom: 1px solid var(--fg); }
  header h1 { font-size: 20px; letter-spacing: -0.02em; font-weight: 600; }
  .status { display: inline-flex; align-items: center; gap: 8px; }
  .dot { width: 8px; height: 8px; background: var(--accent); border-radius: 50%; }
  .grid { display: grid; grid-template-columns: 240px 1fr 320px; min-height: calc(100vh - 73px); }
  aside, main, section { padding: 24px; border-right: 1px solid var(--line); }
  section { border-right: none; }
  .label { font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); margin-bottom: 12px; display: block; }
  .track-item { padding: 10px 0; border-bottom: 1px solid var(--line); cursor: pointer; display: flex; justify-content: space-between; gap: 8px; }
  .track-item:hover, .track-item.active { color: var(--accent); }
  .kpi-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-top: 24px; }
  .kpi { border-top: 1px solid var(--fg); padding-top: 12px; }
  .kpi-val { font-size: 28px; font-weight: 500; margin-top: 4px; }
  .card { border: 1px solid var(--line); padding: 16px; margin-bottom: 16px; background: #FFF; }
  @media (max-width: 960px) { .grid { grid-template-columns: 1fr; } aside, main { border-right: none; border-bottom: 1px solid var(--line); } }
</style>
</head>
<body>
<header>
  <h1 class="serif">SONIC ARCHIVE <span class="mono" style="color:var(--muted);font-weight:400;">/ NON-VERBAL KPI LEDGER</span></h1>
  <div class="status mono"><span class="dot"></span><span id="sync-status">SYNCING...</span></div>
</header>
<div class="grid">
  <aside>
    <span class="label mono">01 / INDEX</span>
    <div id="track-list"></div>
  </aside>
  <main>
    <span class="label mono">02 / ACOUSTIC METRICS</span>
    <h2 id="track-title" class="serif" style="font-size:32px;font-weight:400;">—</h2>
    <p id="track-meta" class="mono" style="color:var(--muted);margin-top:6px;"></p>
    <div class="kpi-grid" id="kpi-grid"></div>
  </main>
  <section>
    <span class="label mono">03 / EVIDENCE LEDGER</span>
    <div class="card">
      <span class="label mono">SCIENTIFIC LAYER</span>
      <p id="sci-note" style="font-size:13px;"></p>
    </div>
    <div class="card">
      <span class="label mono">EMPIRICAL / RETENTION DIAGNOSIS</span>
      <p id="emp-note" style="font-size:13px;"></p>
    </div>
  </section>
</div>
<script>
const DEMO = [{ filename: "Demo_Lofi_Study", category: "lofi", duration_sec: 90, bpm: 74.2, spectral_centroid_hz: 1120.5, lufs: -18.4, dynamic_range_db: 7.2, first_3s_delta_db: 4.1, first_3s_vs_track_ratio: 0.92, analyzed_at: "DEMO" }];
const SCI = {
  lofi: "저역대(Low-pass) 필터링과 예측 가능한 루프로 저강도 각성 상태를 유지합니다.",
  sleep: "60–80 BPM 구간은 안정 시 심박수와 동기화되어 부교감신경을 활성화합니다 (NIH, 2025).",
  noise: "평탄한 스펙트럼으로 외부 돌발 소음을 마스킹합니다 (MIT, 2026).",
  viral: "명확한 리듬 훅과 정서적 투명성이 즉각적인 신체·정서 동기화를 유도합니다.",
  reels: "초반 3초 내 에너지 낙폭과 중·고역대 선명도가 시청 지속률(Retention)을 방어합니다.",
  ad: "짧은 멜로디와 고유 음색(Timbre)이 브랜드 장기 기억 인코딩을 강화합니다."
};
function parseCSV(text) {
  const [head, ...rows] = text.trim().split(/\r?\n/);
  const keys = head.split(",").map(s => s.trim());
  return rows.filter(Boolean).map(r => {
    const vals = r.split(",");
    return Object.fromEntries(keys.map((k, i) => [k, (vals[i] || "").trim()]));
  });
}
function render(data) {
  const list = document.getElementById("track-list");
  list.innerHTML = "";
  data.forEach((d, idx) => {
    const el = document.createElement("div");
    el.className = "track-item mono" + (idx === 0 ? " active" : "");
    el.innerHTML = `<span>${d.filename}</span><span style="color:var(--muted)">${d.category || "auto"}</span>`;
    el.onclick = () => {
      document.querySelectorAll(".track-item").forEach(n => n.classList.remove("active"));
      el.classList.add("active");
      show(d);
    };
    list.appendChild(el);
  });
  if (data.length) show(data[0]);
}
function show(d) {
  const cat = (d.category || "lofi").toLowerCase();
  document.getElementById("track-title").textContent = d.filename;
  document.getElementById("track-meta").textContent = `CATEGORY: ${cat.toUpperCase()}  |  ANALYZED: ${d.analyzed_at || "-"}  |  DURATION: ${d.duration_sec}s`;
  const kpis = [
    ["BPM", d.bpm], ["CENTROID (Hz)", d.spectral_centroid_hz], ["LUFS", d.lufs],
    ["DYNAMIC RANGE (dB)", d.dynamic_range_db], ["3S DELTA (dB)", d.first_3s_delta_db], ["3S / TRACK RATIO", d.first_3s_vs_track_ratio]
  ];
  document.getElementById("kpi-grid").innerHTML = kpis.map(([k, v]) => `<div class="kpi"><span class="label mono">${k}</span><div class="kpi-val mono">${v}</div></div>`).join("");
  document.getElementById("sci-note").textContent = SCI[cat] || SCI.reels;
  const hook = Number(d.first_3s_vs_track_ratio) >= 1.0 ? "초반 3초부터 평균 이상의 에너지로 주의력을 즉각 탈취하는 구조입니다." : "초반 빌드업 후 에너지를 전개하는 안정형 구조입니다.";
  document.getElementById("emp-note").textContent = hook;
}
fetch(`./audio_features.csv?t=${Date.now()}`)
  .then(r => { if (!r.ok) throw new Error(); return r.text(); })
  .then(t => { document.getElementById("sync-status").textContent = "SYNCED: ./audio_features.csv"; render(parseCSV(t)); })
  .catch(() => { document.getElementById("sync-status").textContent = "FALLBACK: DEMO ARCHIVE"; render(DEMO); });
</script>
</body>
</html>
EOF

git init
git branch -M main
git add .
git commit -m "feat: initialize zero-storage sonic archive pipeline"
git remote remove origin 2>/dev/null || true
git remote add origin "$REPO_URL"
git push -u origin main

echo "✅ 완료!"
