
import os
import io
import html
import random
import warnings

os.environ["KERAS_BACKEND"] = "torch"

import streamlit as st
import numpy as np
import requests
import joblib

from PIL import (
    Image,
    ImageOps,
    ImageFile,
    UnidentifiedImageError
)

from pillow_heif import register_heif_opener
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# IMAGE CONFIGURATION
# ==========================================

register_heif_opener()

# Maximum dimensions before ML processing
MAX_IMAGE_SIZE = (1600, 1600)

# Protect against extremely large or malicious images
Image.MAX_IMAGE_PIXELS = 150_000_000

# Do not silently accept incomplete images
ImageFile.LOAD_TRUNCATED_IMAGES = False


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="MUSE | Find Your Sound",
    page_icon="🎧",
    layout="wide"
)


# ==========================================
# GEN Z DESIGN
# ==========================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(
        135deg,
        #170f2e,
        #30204e,
        #482d60
    );
    color: white;
}

h1, h2, h3, p, label {
    color: white !important;
}

.muse-title {
    font-size: 65px;
    font-weight: 900;
    color: #e9c8ff;
    text-align: center;
    letter-spacing: 5px;
}

.muse-subtitle {
    text-align: center;
    color: #e8d8f7;
    font-size: 18px;
}

.song-card {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.18);
    padding: 18px;
    border-radius: 18px;
    margin-bottom: 12px;
}

.song-card a {
    color: #e9c8ff;
    text-decoration: none;
    font-weight: bold;
}

.stButton button {
    background: #d9a8ff;
    color: #251333;
    border-radius: 25px;
    font-weight: bold;
    border: none;
}

</style>

<div class="muse-title">MUSE ✦</div>

<div class="muse-subtitle">
Your photos have a soundtrack. Let's find it.
</div>

<br>
""", unsafe_allow_html=True)


# ==========================================
# LOAD TRAINED MODELS
# ==========================================

@st.cache_resource
def load_assets():

    genre_model = joblib.load(
        "MUSE_Genre_Model.joblib"
    )

    mood_bundle = joblib.load(
        "MUSE_Mood_Model.joblib"
    )

    photo_model = load_model(
        "MUSE_Photo_Vibe_Model.keras",
        compile=False
    )

    return genre_model, mood_bundle, photo_model


try:

    genre_model, mood_bundle, photo_model = load_assets()

except Exception as error:

    st.error("MUSE could not load its trained models.")
    st.exception(error)
    st.stop()


# ==========================================
# MEMORY-EFFICIENT IMAGE READER
# ==========================================

def read_uploaded_image(uploaded_file):

    if uploaded_file is None:
        return None

    image_bytes = uploaded_file.getvalue()

    if not image_bytes:
        raise ValueError("The selected image is empty.")

    image_file = io.BytesIO(image_bytes)

    try:

        # Open without immediately decoding the full image
        image = Image.open(image_file)

        # Store original image information
        original_format = image.format
        original_size = image.size

        # Ask JPEG decoder to use a smaller resolution
        # BEFORE decoding the entire image.
        if original_format == "JPEG":

            image.draft(
                "RGB",
                MAX_IMAGE_SIZE
            )

        # Resize before explicitly calling load().
        # Pillow can use decoder-level draft resizing
        # for formats that support it.
        image.thumbnail(
            MAX_IMAGE_SIZE,
            Image.Resampling.LANCZOS,
            reducing_gap=2.0
        )

        # Decode the resized image
        image.load()

        # Correct Samsung camera orientation
        image = ImageOps.exif_transpose(image)

        # Convert to standard RGB
        image = image.convert("RGB")

        # Final safety resize
        image.thumbnail(
            MAX_IMAGE_SIZE,
            Image.Resampling.LANCZOS
        )

        if image.width == 0 or image.height == 0:
            raise ValueError("Invalid image dimensions.")

        return image

    except Exception as error:

        raise ValueError(
            "Unable to process this photo. "
            "Please try another JPG, JPEG, PNG, WEBP, "
            "HEIC or HEIF image."
        ) from error

    finally:

        image_file.close()


# ==========================================
# PHOTO VIBE PREDICTION
# ==========================================

def predict_photo(image):

    # Model requires 160 x 160 RGB input
    image = image.convert("RGB")

    image = image.resize(
        (160, 160),
        Image.Resampling.LANCZOS
    )

    image_array = np.asarray(
        image,
        dtype=np.float32
    )

    image_array = np.expand_dims(
        image_array,
        axis=0
    )

    image_array = preprocess_input(
        image_array
    )

    class_names = [
        "buildings",
        "forest",
        "glacier",
        "mountain",
        "sea",
        "street"
    ]

    predictions = photo_model.predict(
        image_array,
        verbose=0
    )[0]

    index = int(np.argmax(predictions))

    scene = class_names[index]

    vibe = (
        "Urban"
        if scene in ["buildings", "street"]
        else "Nature"
    )

    confidence = float(
        predictions[index]
    ) * 100

    return scene, vibe, confidence


# ==========================================
# SPOTIFY CONNECTION
# ==========================================

def get_spotify_credentials():

    try:

        client_id = st.secrets["SPOTIFY_CLIENT_ID"]

        client_secret = st.secrets["SPOTIFY_CLIENT_SECRET"]

    except Exception:

        client_id = os.getenv("SPOTIFY_CLIENT_ID")

        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    return client_id, client_secret


@st.cache_data(ttl=3500)
def get_spotify_token(client_id, client_secret):

    response = requests.post(
        "https://accounts.spotify.com/api/token",
        data={
            "grant_type": "client_credentials"
        },
        auth=(
            client_id,
            client_secret
        ),
        timeout=20
    )

    response.raise_for_status()

    return response.json()["access_token"]


def search_spotify(
    query,
    token,
    limit=10,
    offset=0
):

    response = requests.get(
        "https://api.spotify.com/v1/search",

        headers={
            "Authorization": f"Bearer {token}"
        },

        params={
            "q": query,
            "type": "track",
            "limit": min(limit, 10),
            "offset": offset,
            "market": "IN"
        },

        timeout=20
    )

    response.raise_for_status()

    data = response.json()["tracks"]

    results = []

    for track in data["items"]:

        results.append({

            "name": track["name"],

            "artist": ", ".join(
                artist["name"]
                for artist in track["artists"]
            ),

            "album": track["album"]["name"],

            "url": track["external_urls"]["spotify"]

        })

    return results, data["total"]


# ==========================================
# MAIN WEBSITE
# ==========================================

st.markdown("## What's the vibe? ✨")

st.write(
    "Upload a photo and let MUSE discover its musical personality."
)

uploaded_image = st.file_uploader(
    "Choose your photo 📸",

    type=None,

    accept_multiple_files=False,

    key="muse_photo_upload"
)

preference = st.text_input(
    "Tell MUSE what you're feeling",

    placeholder=(
        "Dreamy, nostalgic, romantic, "
        "indie, late-night..."
    )
)


# ==========================================
# DISPLAY UPLOADED PHOTO
# ==========================================

image = None

if uploaded_image is not None:

    try:

        with st.spinner("Preparing your photo..."):

            image = read_uploaded_image(
                uploaded_image
            )

        st.image(
            image,
            caption="Your uploaded moment ✨",
            width=450
        )

        st.caption(
            f"Processed image: "
            f"{image.width} × {image.height} pixels"
        )

    except Exception as error:

        st.error(
            "MUSE couldn't process this photo."
        )

        st.caption(str(error))


# ==========================================
# FIND SOUNDTRACK
# ==========================================

if st.button("Find my soundtrack ✨"):

    if image is None:

        st.warning(
            "Please select a readable photo first."
        )

    else:

        try:

            with st.spinner(
                "Reading your photo's vibe..."
            ):

                scene, vibe, confidence = predict_photo(
                    image
                )

            st.session_state["muse_scene"] = scene

            st.session_state["muse_vibe"] = vibe

            st.session_state["muse_confidence"] = confidence

            if preference.strip():

                query = preference.strip()

            elif vibe == "Urban":

                query = "indie pop alternative hip hop"

            else:

                query = "dream pop acoustic indie"

            st.session_state["spotify_query"] = query

            st.session_state["spotify_offset"] = 0

            st.session_state["muse_caption"] = random.choice([

                "Somewhere between a moment and a memory. ✨",

                "The vibe speaks louder than words. 🪩",

                "A little lost in my own soundtrack. 🎧",

                "Main character energy, always. 💜",

                "If this moment had a sound, this would be it. 🌙"

            ])

        except Exception as error:

            st.error(
                "Could not process your photo."
            )

            st.exception(error)


# ==========================================
# PHOTO PERSONALITY
# ==========================================

if "muse_scene" in st.session_state:

    st.markdown(
        "### Your photo's personality"
    )

    st.success(
        f"Detected scene: "
        f"{st.session_state['muse_scene'].title()}"
    )

    st.write(
        f"**Photo vibe:** "
        f"{st.session_state['muse_vibe']}"
    )

    st.write(
        f"**AI confidence:** "
        f"{st.session_state['muse_confidence']:.2f}%"
    )


# ==========================================
# LIVE SPOTIFY RESULTS
# ==========================================

if "spotify_query" in st.session_state:

    client_id, client_secret = get_spotify_credentials()

    if not client_id or not client_secret:

        st.warning(
            "Spotify credentials are missing."
        )

    else:

        try:

            token = get_spotify_token(
                client_id,
                client_secret
            )

            query = st.session_state[
                "spotify_query"
            ]

            offset = st.session_state[
                "spotify_offset"
            ]

            with st.spinner(
                "Searching Spotify live..."
            ):

                recommendations, total = search_spotify(
                    query,
                    token,
                    limit=10,
                    offset=offset
                )

            st.markdown(
                "### Your soundtrack 🎧"
            )

            if recommendations:

                st.caption(
                    f"Showing results {offset + 1}–"
                    f"{offset + len(recommendations)} "
                    f"from {total:,} matching tracks."
                )

                for song in recommendations:

                    safe_name = html.escape(
                        song["name"]
                    )

                    safe_artist = html.escape(
                        song["artist"]
                    )

                    safe_album = html.escape(
                        song["album"]
                    )

                    safe_url = html.escape(
                        song["url"],
                        quote=True
                    )

                    st.markdown(
                        f"""
                        <div class="song-card">

                            <b>{safe_name}</b><br>

                            {safe_artist}<br>

                            {safe_album}<br>

                            <a href="{safe_url}" target="_blank">
                                Listen on Spotify ↗
                            </a>

                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                if (
                    offset + 10 < total
                    and offset + 10 < 1000
                ):

                    if st.button(
                        "Explore more songs 🎵"
                    ):

                        st.session_state[
                            "spotify_offset"
                        ] += 10

                        st.rerun()

                else:

                    st.info(
                        "You've reached the available search results."
                    )

            else:

                st.info(
                    "No songs found. Try another preference."
                )

        except Exception as error:

            st.error(
                "Spotify connection failed."
            )

            st.exception(error)


# ==========================================
# INSTAGRAM CAPTIONS
# ==========================================

if "muse_caption" in st.session_state:

    st.markdown(
        "### Instagram caption ideas 📸"
    )

    st.info(
        st.session_state["muse_caption"]
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.markdown(
    """
    <p style="text-align:center;color:#d9bce9">
        MUSE ✦ Made for moments that deserve music.
    </p>
    """,
    unsafe_allow_html=True
)
