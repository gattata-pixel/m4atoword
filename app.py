import tempfile
import time
from pathlib import Path
import av
import streamlit as st
from faster_whisper import WhisperModel
from opencc import OpenCC

# ==========================================
# 相容修補：避免新版 PyAV 不支援 metadata_errors 參數
# ==========================================
_orig_av_open = av.open


def _patched_av_open(*args, **kwargs):
    kwargs.pop("metadata_errors", None)
    return _orig_av_open(*args, **kwargs)


av.open = _patched_av_open


# ==========================================
# 預設詞庫與設定
# ==========================================
DEFAULT_GLOSSARY = {
    "畢氏定理": "畢氏定理",
    "必氏定理": "畢氏定理",
    "勾股定理": "勾股定理",
    "因式分解": "因式分解",
    "音式分解": "因式分解",
    "演算法": "演算法",
    "眼算法": "演算法",
    "係數": "係數",
    "系數": "係數",
}


def format_timestamp_txt(seconds: float) -> str:
    """轉成 MM:SS.cc 格式"""
    total_centis = max(0, round(seconds * 100))
    minutes, centis = divmod(total_centis, 6000)
    secs, hundredths = divmod(centis, 100)
    return f"{minutes:02d}:{secs:02d}.{hundredths:02d}"


def format_timestamp_srt(seconds: float) -> str:
    """轉成 HH:MM:SS,mmm 格式"""
    total_millis = max(0, round(seconds * 1000))
    hours, rem = divmod(total_millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def format_duration_hms(seconds: float) -> str:
    """將秒數格式化為 MM:SS 或 HH:MM:SS"""
    sec = max(0, int(round(seconds)))
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def get_audio_duration(audio_path: Path) -> float:
    """取得音訊總長度（秒）"""
    try:
        with av.open(str(audio_path), mode="r") as container:
            if container.duration is not None:
                return float(container.duration) / av.time_base
            for stream in container.streams.audio:
                if stream.duration is not None and stream.time_base is not None:
                    return float(stream.duration * stream.time_base)
    except Exception:
        pass
    return 0.0


def clean_and_normalize_text(text: str, cc: OpenCC, glossary: dict[str, str]) -> str:
    """簡繁轉換與專有名詞修正"""
    text = cc.convert(text.strip())
    for wrong in sorted(glossary.keys(), key=len, reverse=True):
        text = text.replace(wrong, glossary[wrong])
    return text


def group_segments(
    segments,
    total_duration: float,
    start_time: float,
    progress_bar,
    status_text,
    max_duration: float = 12.0,
    pause_threshold: float = 0.8,
) -> list[dict]:
    """依停頓、標點與上限分段，同時更新 Streamlit 進度條與預估剩餘時間"""
    grouped = []
    current = None

    for seg in segments:
        elapsed = max(0.001, time.perf_counter() - start_time)
        if total_duration > 0:
            ratio = min(1.0, max(0.0, seg.end / total_duration))
            pct = ratio * 100.0
            eta_str = format_duration_hms(elapsed * (1.0 - ratio) / ratio) if 0.0 < ratio < 1.0 else "00:00"
            progress_bar.progress(ratio)
            status_text.caption(
                f"辨識進度：{pct:.1f}%（音訊 {format_duration_hms(seg.end)} / {format_duration_hms(total_duration)}）"
                f"｜已用：{format_duration_hms(elapsed)}｜預估剩餘：{eta_str}"
            )
        else:
            status_text.caption(
                f"已辨識音訊：{format_duration_hms(seg.end)}｜已用：{format_duration_hms(elapsed)}"
            )

        text = seg.text.strip()
        if not text:
            continue

        if current is None:
            current = {"start": seg.start, "end": seg.end, "texts": [text]}
            continue

        gap = seg.start - current["end"]
        projected_duration = seg.end - current["start"]
        ends_with_punct = current["texts"][-1].endswith(("。", "！", "？", ".", "!", "?"))

        should_split = (
            (gap >= pause_threshold and projected_duration >= 2.5)
            or (ends_with_punct and projected_duration >= 4.0)
            or (projected_duration >= max_duration)
        )

        if should_split:
            grouped.append({
                "start": current["start"],
                "end": current["end"],
                "text": "".join(current["texts"]),
            })
            current = {"start": seg.start, "end": seg.end, "texts": [text]}
        else:
            current["end"] = seg.end
            current["texts"].append(text)

    if current is not None:
        grouped.append({
            "start": current["start"],
            "end": current["end"],
            "text": "".join(current["texts"]),
        })

    progress_bar.progress(1.0)
    status_text.caption(f"辨識完成！總耗時：{format_duration_hms(time.perf_counter() - start_time)}")
    return grouped


@st.cache_resource
def load_model(model_size: str, device: str, compute_type: str) -> WhisperModel:
    """快取模型避免每次操作都重新載入"""
    return WhisperModel(model_size, device=device, compute_type=compute_type)


@st.cache_resource
def load_opencc(config: str = "s2twp") -> OpenCC:
    return OpenCC(config)


def main() -> None:
    st.set_page_config(page_title="繁體中文語音轉逐字稿工具", page_icon="🎙️", layout="wide")
    st.title("🎙️ 繁體中文語音轉逐字稿工具")
    st.write("上傳音訊或影片檔，自動分段、標記時間戳，並輸出繁體中文逐字稿（`.txt`）與字幕檔（`.srt`）。")

    with st.sidebar:
        st.header("辨識設定")
        model_size = st.selectbox("模型大小", ["tiny", "base", "small", "medium"], index=2)
        device = st.selectbox("運算裝置", ["cpu", "cuda"], index=0)
        compute_type = st.selectbox("計算精度", ["int8", "float16", "float32"], index=0)
        pause_threshold = st.slider("停頓分段門檻（秒）", min_value=0.3, max_value=2.5, value=0.8, step=0.1)
        max_duration = st.slider("單段最長秒數", min_value=5.0, max_value=30.0, value=12.0, step=1.0)

        st.header("提示詞與詞庫")
        initial_prompt = st.text_area(
            "引導提示詞（initial_prompt）",
            value="以下是繁體中文逐字稿，請使用台灣常用詞彙與正確標點符號。",
            height=90,
        )
        glossary_text = st.text_area(
            "專有名詞替換（每行一組，格式：錯字=正確詞）",
            value="\n".join(f"{k}={v}" for k, v in DEFAULT_GLOSSARY.items()),
            height=150,
        )

    uploaded_file = st.file_uploader(
        "請選取音訊或影片檔案",
        type=["m4a", "mp3", "wav", "aac", "flac", "ogg", "mp4", "mkv"],
    )

    if uploaded_file is not None:
        st.audio(uploaded_file)

        if st.button("開始轉錄", type="primary"):
            glossary = {}
            for line in glossary_text.splitlines():
                if "=" in line:
                    wrong, right = line.split("=", 1)
                    if wrong.strip() and right.strip():
                        glossary[wrong.strip()] = right.strip()

            suffix = Path(uploaded_file.name).suffix or ".m4a"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = Path(tmp.name)

            try:
                total_duration = get_audio_duration(tmp_path)
                progress_bar = st.progress(0.0)
                status_text = st.empty()

                with st.spinner("正在載入模型並進行語音辨識..."):
                    model = load_model(model_size, device, compute_type)
                    cc = load_opencc("s2twp")
                    start_time = time.perf_counter()
                    segments, _ = model.transcribe(
                        str(tmp_path),
                        language="zh",
                        initial_prompt=initial_prompt,
                        vad_filter=True,
                        condition_on_previous_text=False,
                    )
                    blocks = group_segments(
                        segments,
                        total_duration=total_duration,
                        start_time=start_time,
                        progress_bar=progress_bar,
                        status_text=status_text,
                        max_duration=max_duration,
                        pause_threshold=pause_threshold,
                    )

                txt_lines = []
                srt_blocks = []
                for idx, block in enumerate(blocks, start=1):
                    clean_content = clean_and_normalize_text(block["text"], cc, glossary)
                    start_txt = format_timestamp_txt(block["start"])
                    end_txt = format_timestamp_txt(block["end"])
                    txt_lines.append(f"[{start_txt} -> {end_txt}] {clean_content}")

                    start_srt = format_timestamp_srt(block["start"])
                    end_srt = format_timestamp_srt(block["end"])
                    srt_blocks.append(f"{idx}\n{start_srt} --> {end_srt}\n{clean_content}\n")

                txt_content = "\n".join(txt_lines) + "\n"
                srt_content = "\n".join(srt_blocks)
                stem = Path(uploaded_file.name).stem

                st.success(f"轉錄完成！共分為 {len(blocks)} 個段落。")
                col1, col2 = st.columns(2)
                with col1:
                    st.download_button(
                        label="⬇️ 下載逐字稿（.txt）",
                        data=txt_content.encode("utf-8"),
                        file_name=f"{stem}_逐字稿.txt",
                        mime="text/plain",
                    )
                with col2:
                    st.download_button(
                        label="⬇️ 下載字幕檔（.srt）",
                        data=srt_content.encode("utf-8"),
                        file_name=f"{stem}.srt",
                        mime="application/x-subrip",
                    )

                st.subheader("逐字稿預覽")
                st.text_area("輸出內容", value=txt_content, height=320)

            finally:
                if tmp_path.exists():
                    tmp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()