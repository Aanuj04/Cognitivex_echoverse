# main.py
import os
import io
import streamlit as st
from dotenv import load_dotenv
from utils.helpers import estimate_tokens, safe_filename, ensure_env_vars
from utils.watsonx_llm import rewrite_text
from utils.watson_tts import synthesize_and_concat

# Load .env
load_dotenv()

st.set_page_config(page_title="EchoVerse", layout="wide", initial_sidebar_state="auto")
st.title("EchoVerse — AI Audiobook Creator")

# Sidebar config
st.sidebar.header("Config & Samples")
sample_text = st.sidebar.selectbox("Sample text", ["(none)", "Short story blurb", "Study notes example"])

if sample_text == "Short story blurb":
    sample_input = ("The night was quiet and the town seemed to hold its breath. Suddenly, "
                    "a flicker of light danced at the end of the lane and a figure appeared.")
elif sample_text == "Study notes example":
    sample_input = ("Photosynthesis is the process by which plants, algae and some bacteria convert "
                    "light energy into chemical energy stored in glucose. Key steps: light absorption, water splitting, carbon fixation.")
else:
    sample_input = ""

max_tokens_per_chunk = st.sidebar.number_input(
    "Max tokens per LLM chunk", min_value=200, max_value=4000,
    value=int(os.getenv("MAX_TOKENS_PER_CHUNK", 1200))
)

voice_choice = st.sidebar.selectbox("Voice", ["Allison", "Michael", "Lisa", "Kate"])
voice_map = {
    "Allison": "en-US_AllisonV3Voice",
    "Michael": "en-US_MichaelV3Voice",
    "Lisa": "en-US_LisaV3Voice",
    "Kate": "en-GB_KateV3Voice"
}

tone = st.sidebar.radio("Tone", ["Neutral", "Suspenseful", "Inspiring"])
background_music = st.sidebar.file_uploader("Optional background music (mp3)", type=["mp3"])
show_token_info = st.sidebar.checkbox("Show token estimate", value=True)
show_llm_debug = st.sidebar.checkbox("Show LLM raw response (debug)", value=False)

uploaded_file = st.file_uploader("Upload .txt file (or paste below)", type=["txt"])
text_input = st.text_area("Paste text here", value=sample_input, height=260)

# Ensure env vars
missing_env = ensure_env_vars(["IBM_API_KEY", "IBM_PROJECT_ID", "IBM_URL", "IBM_TTS_URL"])
if missing_env:
    st.sidebar.warning(f"Missing environment variables: {missing_env}. Add them to .env to enable LLM/TTS calls.")

# session state defaults
for k, default in {
    "history": [],
    "uploaded_text": None,
    "rewritten": None,
    "audio_bytes": None,
    "last_raw_llm": None
}.items():
    if k not in st.session_state:
        st.session_state[k] = default

# Token info
if show_token_info:
    sample_for_tokens = text_input or st.session_state.get("uploaded_text", "") or ""
    st.sidebar.markdown(f"Estimated tokens (rough): **{estimate_tokens(sample_for_tokens)}**")

# Generate
if st.button("Generate Audiobook"):
    # read original text once
    if uploaded_file:
        if st.session_state.uploaded_text is None:
            try:
                st.session_state.uploaded_text = uploaded_file.read().decode("utf-8")
            except Exception:
                st.error("Failed to read uploaded file (expecting UTF-8 .txt).")
                st.stop()
        original_text = st.session_state.uploaded_text
    else:
        original_text = text_input

    if not original_text or not original_text.strip():
        st.error("No text provided.")
        st.stop()

    # rewrite via LLM (returns (text, raw_resp))
    st.info("Rewriting text with Watsonx...")
    try:
        rewritten_text, raw_resp = rewrite_text(original_text, tone=tone, max_tokens_per_chunk=int(max_tokens_per_chunk))
    except Exception as e:
        st.error(f"LLM rewrite failed with exception: {e}")
        st.stop()

    # save raw resp for debug
    st.session_state.last_raw_llm = raw_resp

    # ensure not None
    rewritten_text = (rewritten_text or "").strip()
    if not rewritten_text:
        st.error("Rewritten text is empty after processing. The app will use the original text as fallback.")
        rewritten_text = original_text.strip()

    st.session_state.rewritten = rewritten_text

    # optional debug viewer
    if show_llm_debug:
        with st.expander("LLM raw response (debug)"):
            st.write(raw_resp)

    # Generate audio once
    st.info("Generating audio via Watson TTS...")
    voice_id = voice_map.get(voice_choice, "en-US_AllisonV3Voice")
    try:
        audio_bytes = synthesize_and_concat(st.session_state.rewritten, voice=voice_id)
    except Exception as e:
        st.error(f"TTS failed: {e}")
        st.stop()

    if not audio_bytes:
        st.error("TTS returned empty audio. Stopping.")
        st.stop()

    st.session_state.audio_bytes = audio_bytes

    # optional background music overlay
    if background_music is not None:
        try:
            from pydub import AudioSegment
            bg_bytes = background_music.read()
            base = AudioSegment.from_file(io.BytesIO(st.session_state.audio_bytes), format="mp3")
            music = AudioSegment.from_file(io.BytesIO(bg_bytes), format="mp3")
            if len(music) < len(base):
                music *= (len(base) // len(music)) + 1
            music = music[:len(base)]
            mixed = base.overlay(music - 15)
            out_io = io.BytesIO()
            mixed.export(out_io, format="mp3")
            st.session_state.audio_bytes = out_io.getvalue()
        except Exception as e:
            st.warning(f"Background overlay failed (requires pydub+ffmpeg): {e}")

    # save to history
    if st.session_state.rewritten and st.session_state.audio_bytes:
        st.session_state.history.append({
            "tone": tone,
            "voice": voice_choice,
            "text": st.session_state.rewritten,
            "audio": st.session_state.audio_bytes
        })

# Display results safely
if st.session_state.rewritten and st.session_state.audio_bytes:
    left, right = st.columns(2)
    with left:
        st.subheader("Original Text")
        preview = (st.session_state.get("uploaded_text") or text_input or "").strip()
        if preview:
            st.write(preview[:3000])
            if len(preview) > 3000:
                with st.expander("Show full original"):
                    st.write(preview)
    with right:
        st.subheader(f"Rewritten Text ({tone})")
        st.write(st.session_state.rewritten[:3000])
        if len(st.session_state.rewritten) > 3000:
            with st.expander("Show full rewritten"):
                st.write(st.session_state.rewritten)

    st.audio(st.session_state.audio_bytes, format="audio/mp3")
    filename = safe_filename("echoverse_output", ext="mp3")
    st.download_button("Download MP3", data=st.session_state.audio_bytes,
                       file_name=filename, mime="audio/mpeg")

# Past narrations
if st.session_state.history:
    with st.expander("Past Narrations (session)"):
        for idx, item in enumerate(reversed(st.session_state.history)):
            if not item.get("audio") or not item.get("text"):
                continue
            st.markdown(f"**#{idx+1}** — Tone: **{item['tone']}**, Voice: **{item['voice']}**")
            st.write(item["text"][:800])
            st.audio(item["audio"], format="audio/mp3")
            st.download_button(
                f"Download #{idx+1}",
                data=item["audio"],
                file_name=safe_filename(f"past_narration_{idx+1}.mp3"),
                mime="audio/mpeg"
            )
