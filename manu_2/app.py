
import io
import numpy as np
import scipy.io.wavfile as wavfile
import streamlit as st
import torch

from diffusers import AutoPipelineForText2Image
from transformers import pipeline

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Muntazir | AI Storyteller Studio",
    page_icon="📖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. PREMIUM CUSTOM CSS
# =========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background:
        radial-gradient(ellipse at 10% 0%, #20204b 0%, transparent 40%),
        radial-gradient(ellipse at 90% 20%, #25204b 0%, transparent 35%),
        #080b16;
    color: #f5f5ff;
}

/* Hide Streamlit branding */
#MainMenu, footer, header {
    visibility: hidden;
}

/* Main content */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1450px;
}

/* Hero */
.hero {
    background: linear-gradient(125deg, #171a36, #241c48, #142d45);
    border: 1px solid rgba(153, 133, 255, 0.3);
    border-radius: 25px;
    padding: 38px 35px;
    margin-bottom: 28px;
    box-shadow: 0 15px 50px rgba(0,0,0,0.3);
}

.hero-tag {
    color: #b9a7ff;
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
}

.hero h1 {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(32px, 5vw, 53px);
    font-weight: 800;
    margin: 15px 0 8px 0;
    background: linear-gradient(90deg, #ffffff, #b9a6ff, #69d9ff);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero p {
    color: #b9c0dc;
    font-size: 15px;
    line-height: 1.8;
}

/* Section headings */
.section-heading {
    font-family: 'Outfit', sans-serif;
    font-size: 23px;
    font-weight: 700;
    color: #e6e3ff;
    margin: 25px 0 15px 0;
}

/* Cards */
.feature-card {
    background: linear-gradient(145deg, #171d31, #111729);
    border: 1px solid #303957;
    border-radius: 18px;
    padding: 23px;
    min-height: 155px;
    transition: 0.3s ease;
}

.feature-card:hover {
    border-color: #927bff;
    transform: translateY(-3px);
}

.feature-icon {
    font-size: 29px;
    margin-bottom: 12px;
}

.feature-card h3 {
    color: #ffffff;
    font-family: 'Outfit', sans-serif;
    font-size: 19px;
}

.feature-card p {
    color: #9da9c5;
    font-size: 13px;
    line-height: 1.6;
}

/* Input fields */
.stTextArea textarea {
    background: #11182b !important;
    color: white !important;
    border: 1px solid #394361 !important;
    border-radius: 14px !important;
    padding: 15px !important;
}

.stTextArea textarea:focus {
    border-color: #987cff !important;
    box-shadow: 0 0 0 2px rgba(152,124,255,0.15) !important;
}

.stTextInput input {
    background: #11182b !important;
    color: white !important;
    border-radius: 12px !important;
}

/* Buttons */
.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(110deg, #7357ff, #328edc);
    color: white !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 48px;
    font-weight: 700 !important;
    transition: 0.3s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: linear-gradient(110deg, #957eff, #42b7ff);
    box-shadow: 0 5px 25px rgba(115,87,255,0.3);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10172a, #0b1020);
    border-right: 1px solid #293450;
}

section[data-testid="stSidebar"] * {
    color: #e7eaff;
}

/* Output panels */
.output-panel {
    background: linear-gradient(145deg, #171e32, #111729);
    border: 1px solid #35415f;
    border-radius: 17px;
    padding: 22px;
    margin: 12px 0;
}

.output-title {
    color: #b9a5ff;
    font-family: 'Outfit', sans-serif;
    font-size: 21px;
    font-weight: 700;
    margin-bottom: 15px;
}

/* Footer */
.footer {
    border-top: 1px solid #303957;
    text-align: center;
    margin-top: 55px;
    padding: 25px;
    color: #8793b2;
    font-size: 13px;
}

.footer span {
    color: #a991ff;
    font-weight: 800;
}

.stSelectbox div[data-baseweb="select"] > div {
    background: #11182b;
    border-color: #394361;
    border-radius: 11px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. HERO HEADER
# =========================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ NEXT GENERATION ARTIFICIAL INTELLIGENCE</div>
    <h1>AI Storyteller Studio</h1>
    <p>
        Turn your imagination into beautiful stories,
        stunning illustrations and realistic AI voice narration.
        <br>
        Designed & Developed by <b style="color:#c4b3ff">
        Muntazir Jumani</b>
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# 4. SESSION STATE
# =========================================================

defaults = {
    "story_text": None,
    "generated_image": None,
    "img_buffer": None,
    "audio_data": None
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# 5. LOAD AI MODELS
# =========================================================

@st.cache_resource
def load_story_model():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "text-generation",
        model="Qwen/Qwen2.5-0.5B-Instruct",
        device=device
    )


@st.cache_resource
def load_voice_model():
    device = 0 if torch.cuda.is_available() else -1

    return pipeline(
        "text-to-speech",
        model="facebook/mms-tts-eng",
        device=device
    )


@st.cache_resource
def load_image_model():
    if torch.cuda.is_available():
        model = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            torch_dtype=torch.float16,
            variant="fp16"
        )
        return model.to("cuda")

    return AutoPipelineForText2Image.from_pretrained(
        "stabilityai/sd-turbo"
    )


# =========================================================
# 6. AI FUNCTIONS
# =========================================================

def generate_story(chat_pipe, topic):

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional creative storyteller. "
                "Write an engaging, original story in simple English. "
                "Use a title and 3 to 5 paragraphs. "
                "Make the story imaginative and meaningful."
            )
        },
        {
            "role": "user",
            "content": f"Write a creative story about: {topic}"
        }
    ]

    output = chat_pipe(
        messages,
        max_new_tokens=250,
        do_sample=True,
        temperature=0.7
    )

    return output[0]["generated_text"][-1]["content"].strip()


def generate_illustration(img_pipe, topic, art_style):

    prompt = (
        f"{art_style}, {topic}, beautiful composition, "
        "cinematic lighting, detailed environment, "
        "professional digital artwork, vibrant colors"
    )

    image = img_pipe(
        prompt=prompt,
        num_inference_steps=2,
        guidance_scale=0.0
    ).images[0]

    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)

    return image, buffer


def generate_voice_wav(tts_pipe, text):

    speech = tts_pipe(text)

    audio_array = np.asarray(speech["audio"]).squeeze()
    sample_rate = speech["sampling_rate"]

    audio_int16 = (
        np.clip(audio_array, -1.0, 1.0) * 32767
    ).astype(np.int16)

    wav_buffer = io.BytesIO()

    wavfile.write(
        wav_buffer,
        sample_rate,
        audio_int16
    )

    wav_buffer.seek(0)

    return audio_array, sample_rate, wav_buffer


# =========================================================
# 7. SIDEBAR SETTINGS
# =========================================================

with st.sidebar:

    st.markdown("""
    <div style="text-align:center; padding:15px 0;">
        <div style="font-size:38px;">✦</div>
        <h2 style="font-family:Outfit;color:#b9a6ff;">
            AI STUDIO
        </h2>
        <p style="font-size:12px;color:#929fbd;">
            Your Creative Workspace
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ⚙️ Studio Settings")

    art_style = st.selectbox(
        "🎨 Illustration Style",
        [
            "Colorful storybook illustration",
            "Soft watercolor painting",
            "Cute 3D cartoon style",
            "Retro pixel art",
            "Cinematic digital painting",
            "Fantasy concept art",
            "Anime illustration",
            "Realistic photography"
        ]
    )

    st.markdown("### 🤖 AI Models")

    st.info("""
    **Story:** Qwen2.5-0.5B

    **Image:** Stable Diffusion Turbo

    **Voice:** Facebook MMS-TTS
    """)

    device_label = (
        "GPU (CUDA)" if torch.cuda.is_available()
        else "CPU"
    )

    st.markdown("### 💻 System Information")
    st.caption(f"Running on: {device_label}")

    st.divider()

    if st.button("🗑️ Clear All Outputs", use_container_width=True):

        for key in defaults:
            st.session_state[key] = None

        st.rerun()

    st.markdown("""
    <div style="text-align:center;margin-top:30px;">
        <p style="font-size:12px;color:#929fbd;">
        Developed by<br>
        <b style="color:#b9a6ff;">Muntazir Jumani</b>
        </p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 8. FEATURE CARDS
# =========================================================

st.markdown(
    '<div class="section-heading">✦ Explore AI Features</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📝</div>
        <h3>AI Story Generator</h3>
        <p>Transform simple ideas into creative and engaging stories using Qwen AI.</p>
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🎨</div>
        <h3>AI Image Creator</h3>
        <p>Generate beautiful digital illustrations from your imagination.</p>
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🔊</div>
        <h3>AI Voice Studio</h3>
        <p>Convert your stories and text into downloadable voice narration.</p>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 9. USER INPUT
# =========================================================

st.markdown(
    '<div class="section-heading">✍️ Create Something Amazing</div>',
    unsafe_allow_html=True
)

user_input = st.text_area(
    "Describe your imagination",
    placeholder=(
        "Example: A young astronaut discovers "
        "a magical planet filled with colorful creatures..."
    ),
    height=130,
    max_chars=2000
)

st.caption("💡 Tip: Write a clear topic or scene to get better AI results.")


# =========================================================
# 10. GENERATION BUTTONS
# =========================================================

st.markdown("### 🚀 Choose Your AI Tool")

col1, col2, col3 = st.columns(3)

with col1:
    story_clicked = st.button(
        "📝 Generate Story",
        use_container_width=True
    )

with col2:
    image_clicked = st.button(
        "🎨 Generate Image",
        use_container_width=True
    )

with col3:
    voice_clicked = st.button(
        "🔊 Generate Voice",
        use_container_width=True
    )


# =========================================================
# 11. PROCESS GENERATION
# =========================================================

if story_clicked:

    if not user_input.strip():
        st.warning("Please enter a story topic first.")

    else:
        try:
            with st.spinner("✨ Qwen AI is writing your story..."):

                model = load_story_model()

                st.session_state.story_text = generate_story(
                    model,
                    user_input.strip()
                )

            st.success("Your story has been generated!")

        except Exception as e:
            st.error(f"Story generation failed: {e}")


if image_clicked:

    if not user_input.strip():
        st.warning("Please enter an image description first.")

    else:
        try:
            with st.spinner("🎨 AI is creating your illustration..."):

                model = load_image_model()

                image, buffer = generate_illustration(
                    model,
                    user_input.strip(),
                    art_style
                )

                st.session_state.generated_image = image
                st.session_state.img_buffer = buffer

            st.success("Your illustration is ready!")

        except Exception as e:
            st.error(f"Image generation failed: {e}")


if voice_clicked:

    text_for_voice = (
        st.session_state.story_text or user_input.strip()
    )

    if not text_for_voice:
        st.warning("Please enter text or generate a story first.")

    else:
        try:
            with st.spinner("🔊 AI is generating voice narration..."):

                model = load_voice_model()

                st.session_state.audio_data = generate_voice_wav(
                    model,
                    text_for_voice
                )

            st.success("Your voice narration is ready!")

        except Exception as e:
            st.error(f"Voice generation failed: {e}")


# =========================================================
# 12. DISPLAY GENERATED RESULTS
# =========================================================

if any([
    st.session_state.story_text,
    st.session_state.generated_image,
    st.session_state.audio_data
]):

    st.divider()

    st.markdown(
        '<div class="section-heading">✨ Your AI Creations</div>',
        unsafe_allow_html=True
    )

    tab1, tab2, tab3 = st.tabs([
        "📝 Story",
        "🎨 Illustration",
        "🔊 Voice"
    ])

    with tab1:

        if st.session_state.story_text:

            st.markdown(
                '<div class="output-panel">'
                '<div class="output-title">📖 Your Generated Story</div>',
                unsafe_allow_html=True
            )

            st.markdown(st.session_state.story_text)

            st.markdown("</div>", unsafe_allow_html=True)

            st.download_button(
                "⬇️ Download Story (.txt)",
                data=st.session_state.story_text,
                file_name="muntazir_ai_story.txt",
                mime="text/plain",
                use_container_width=True
            )

        else:
            st.info("Your generated story will appear here.")

    with tab2:

        if st.session_state.generated_image:

            st.markdown(
                '<div class="output-title">🎨 AI Generated Artwork</div>',
                unsafe_allow_html=True
            )

            st.image(
                st.session_state.generated_image,
                caption=f"Art Style: {art_style}",
                use_container_width=True
            )

            st.download_button(
                "⬇️ Download Illustration (.png)",
                data=st.session_state.img_buffer,
                file_name="muntazir_ai_illustration.png",
                mime="image/png",
                use_container_width=True
            )

        else:
            st.info("Your generated illustration will appear here.")

    with tab3:

        if st.session_state.audio_data is not None:

            audio_array, sample_rate, wav_buffer = (
                st.session_state.audio_data
            )

            st.markdown(
                '<div class="output-title">🔊 AI Voice Narration</div>',
                unsafe_allow_html=True
            )

            st.audio(
                audio_array,
                sample_rate=sample_rate
            )

            st.download_button(
                "⬇️ Download Voice (.wav)",
                data=wav_buffer,
                file_name="muntazir_ai_voice.wav",
                mime="audio/wav",
                use_container_width=True
            )

        else:
            st.info("Your AI voice narration will appear here.")


# =========================================================
# 13. PROFESSIONAL FOOTER
# =========================================================

st.markdown("""
<div class="footer">
    <p>✦ AI STORYTELLER STUDIO ✦</p>
    <p>
        Designed & Developed with ❤️ by
        <span>MUNTAZIR JUMANI</span>
    </p>
    <p>Powered by Qwen AI • Stable Diffusion • MMS-TTS</p>
    <p>© 2026 Muntazir Jumani | All Rights Reserved</p>
</div>
""", unsafe_allow_html=True)
