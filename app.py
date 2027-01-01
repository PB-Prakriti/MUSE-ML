
import streamlit as st
import numpy as np
import pandas as pd
import requests
import joblib
import os
import random
from PIL import Image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

st.set_page_config(
    page_title="MUSE | Find Your Sound",
    page_icon="🎧",
    layout="wide"
)

# ---------- DESIGN ----------
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg,#170f2e,#30204e,#482d60);
    color: #ffffff;
}
h1,h2,h3,p,label {
    color: #ffffff !important;
}
.muse-title {
    font-size: 64px;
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
.stButton button {
    background: #d9a8ff;
    color: #251333;
    border-radius: 25px;
    font-weight: bold;
    border: none;
}
</style>

<div class="muse-title">MUSE ✦</div>
<div class="muse-subtitle">Your photos have a soundtrack. Let's find it.</div>
<br>
""", unsafe_allow_html=True)


# ---------- LOAD MODELS ----------
@st.cache_resource
def load_assets():
    genre = joblib.load("MUSE_Genre_Model (1).joblib")
    mood_bundle = joblib.load("MUSE_Mood_Model (1).joblib")
    photo = load_model("MUSE_Photo_Vibe_Model (2).keras")
    songs = pd.read_csv("MUSE_Song_Catalogue_Processed (1).csv")
    return genre, mood_bundle, photo, songs

try:
    genre_model, mood_bundle, photo_model, song_catalogue = load_assets()
except Exception as e:
    st.error(f"Could not load MUSE assets: {e}")
    st.stop()


# ---------- PHOTO PREDICTION ----------
def predict_photo(image):
    image = image.convert("RGB").resize((160, 160))
    array = np.array(image, dtype=np.float32)
    array = preprocess_input(np.expand_dims(array, axis=0))

    classes = [
        "buildings", "forest", "glacier",
        "mountain", "sea", "street"
    ]

    predictions = photo_model.predict(array, verbose=0)[0]
    index = int(np.argmax(predictions))
    scene = classes[index]
    vibe = "Urban" if scene in ["buildings", "street"] else "Nature"

    return scene, vibe, float(predictions[index]) * 100


# ---------- SPOTIFY ----------
def get_spotify_credentials():
    try:
        return (
            st.secrets["SPOTIFY_CLIENT_ID"],
            st.secrets["SPOTIFY_CLIENT_SECRET"]
        )
    except Exception:
        return (
            os.getenv("SPOTIFY_CLIENT_ID"),
            os.getenv("SPOTIFY_CLIENT_SECRET")
        )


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


def search_spotify(query, token, limit=10):
    response = requests.get(
        "https://api.spotify.com/v1/search",
        headers={"Authorization": f"Bearer {token}"},
        params={
            "q": query,
            "type": "track",
            "limit": limit,
            "market": "IN"
        },
        timeout=20
    )
    response.raise_for_status()

    tracks = response.json()["tracks"]["items"]

    return [
        {
            "name": track["name"],
            "artist": ", ".join(
                artist["name"] for artist in track["artists"]
            ),
            "album": track["album"]["name"],
            "url": track["external_urls"]["spotify"]
        }
        for track in tracks
    ]


# ---------- MAIN INTERFACE ----------
st.markdown("## What's the vibe? ✨")
st.write("Upload a photo and let MUSE find its musical personality.")

uploaded_image = st.file_uploader(
    "Drop your photo here",
    type=["jpg", "jpeg", "png"]
)

preference = st.text_input(
    "Tell MUSE what you're feeling",
    placeholder="Dreamy, nostalgic, romantic, indie, late-night..."
)

if uploaded_image:
    image = Image.open(uploaded_image)

    st.image(image, caption="Your uploaded moment", width=450)

    if st.button("Find my soundtrack ✨"):
        with st.spinner("Reading the vibe of your photo..."):
            scene, vibe, confidence = predict_photo(image)

        st.session_state.scene = scene
        st.session_state.vibe = vibe
        st.session_state.confidence = confidence

        st.markdown("### Your photo's vibe")
        st.success(f"Scene: {scene.title()}")
        st.write(f"**Photo vibe:** {vibe}")
        st.write(f"**Model confidence:** {confidence:.2f}%")

        client_id, client_secret = get_spotify_credentials()

        if not client_id or not client_secret:
            st.warning("Add your Spotify credentials to Streamlit Secrets.")
        else:
            try:
                token = get_spotify_token(client_id, client_secret)

                if preference.strip():
                    query = preference.strip()
                elif vibe == "Urban":
                    query = "indie pop alternative hip hop"
                else:
                    query = "dream pop acoustic indie"

                with st.spinner("Finding your soundtrack on Spotify..."):
                    recommendations = search_spotify(query, token)

                st.markdown("### Your soundtrack 🎧")

                if recommendations:
                    for song in recommendations:
                        st.markdown(
                            f"""
                            <div class="song-card">
                            <b>{song['name']}</b><br>
                            {song['artist']}<br>
                            <a href="{song['url']}" target="_blank">
                            Listen on Spotify ↗
                            </a>
                            </div>
                            """,
                            unsafe_allow_html=True
                        )
                else:
                    st.info("No tracks found. Try another music preference.")

            except Exception as error:
                st.error(f"Spotify connection error: {error}")

        st.markdown("### Instagram caption ideas 📸")

        captions = [
            "Somewhere between a moment and a memory. ✨",
            "The vibe speaks louder than words. 🪩",
            "A little lost in my own soundtrack. 🎧",
            "Main character energy, always. 💜",
            "If this moment had a sound, this would be it. 🌙"
        ]

        st.write(random.choice(captions))

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#d9bce9'>"
    "MUSE ✦ Made for moments that deserve music."
    "</p>",
    unsafe_allow_html=True
)
