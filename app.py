
import os
os.environ["KERAS_BACKEND"] = "torch"

import streamlit as st
import numpy as np
import requests
import joblib
import random
import html

from PIL import Image
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input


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
    background: linear-gradient(135deg,#170f2e,#30204e,#482d60);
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

    genre_model = joblib.load("MUSE_Genre_Model.joblib")

    mood_bundle = joblib.load("MUSE_Mood_Model.joblib")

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
# PHOTO VIBE PREDICTION
# ==========================================

def predict_photo(image):

    image = image.convert("RGB")
    image = image.resize((160, 160))

    image_array = np.array(image, dtype=np.float32)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = preprocess_input(image_array)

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

    confidence = float(predictions[index]) * 100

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
        data={"grant_type": "client_credentials"},
        auth=(client_id, client_secret),
        timeout=20
    )

    response.raise_for_status()

    return response.json()["access_token"]


def search_spotify(query, token, limit=10, offset=0):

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
    "Drop your photo here 📸",
    type=["jpg", "jpeg", "png"]
)

preference = st.text_input(
    "Tell MUSE what you're feeling",
    placeholder="Dreamy, nostalgic, romantic, indie, late-night..."
)


# ==========================================
# PHOTO UPLOAD AND RECOMMENDATIONS
# ==========================================

if uploaded_image:

    image = Image.open(uploaded_image)

    st.image(
        image,
        caption="Your uploaded moment ✨",
        width=450
    )

    if st.button("Find my soundtrack ✨"):

        with st.spinner("Reading your photo's vibe..."):

            scene, vibe, confidence = predict_photo(image)

        st.markdown("### Your photo's personality")

        st.success(f"Detected scene: {scene.title()}")

        st.write(f"**Photo vibe:** {vibe}")

        st.write(f"**AI confidence:** {confidence:.2f}%")

        # Spotify credentials

        client_id, client_secret = get_spotify_credentials()

        if not client_id or not client_secret:

            st.warning(
                "Spotify credentials are missing. "
                "Add them under Streamlit Secrets."
            )

        else:

            try:

                token = get_spotify_token(
                    client_id,
                    client_secret
                )

                # Build live Spotify search query

                if preference.strip():

                    query = preference.strip()

                elif vibe == "Urban":

                    query = "indie pop alternative hip hop"

                else:

                    query = "dream pop acoustic indie"

                with st.spinner("Finding your soundtrack on Spotify..."):

                    recommendations, total = search_spotify(
                        query,
                        token,
                        limit=10
                    )

                st.markdown("### Your soundtrack 🎧")

                if recommendations:

                    st.caption(
                        f"Showing 10 or fewer live results "
                        f"from {total:,} matching Spotify tracks."
                    )

                    for song in recommendations:

                        safe_name = html.escape(song["name"])
                        safe_artist = html.escape(song["artist"])
                        safe_album = html.escape(song["album"])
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

                    # Explore more live results

                    if total > 10:

                        st.markdown("#### Discover more songs")

                        next_offset = st.number_input(
                            "Search result page",
                            min_value=1,
                            max_value=min(
                                100,
                                (total + 9) // 10
                            ),
                            value=1,
                            step=1,
                            key="spotify_page"
                        )

                        if st.button("Explore more songs 🎵"):

                            with st.spinner("Searching Spotify..."):

                                more_songs, _ = search_spotify(
                                    query,
                                    token,
                                    limit=10,
                                    offset=(next_offset - 1) * 10
                                )

                            if more_songs:

                                for song in more_songs:

                                    safe_name = html.escape(song["name"])
                                    safe_artist = html.escape(song["artist"])
                                    safe_album = html.escape(song["album"])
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

                            else:

                                st.info("No more results found.")

                else:

                    st.info(
                        "No songs found. Try another preference."
                    )

            except Exception as error:

                st.error("Spotify connection failed.")
                st.exception(error)

        # Instagram captions

        st.markdown("### Instagram caption ideas 📸")

        captions = [
            "Somewhere between a moment and a memory. ✨",
            "The vibe speaks louder than words. 🪩",
            "A little lost in my own soundtrack. 🎧",
            "Main character energy, always. 💜",
            "If this moment had a sound, this would be it. 🌙"
        ]

        st.info(random.choice(captions))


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
