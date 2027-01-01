
import os
import io
import base64
import random
import warnings

os.environ["KERAS_BACKEND"] = "torch"

import streamlit as st
import numpy as np
import requests
import joblib

from PIL import Image, ImageOps, ImageFile
from pillow_heif import register_heif_opener

from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input


# ==========================================
# MOBILE-FRIENDLY PHOTO PICKER (STREAMLIT COMPONENT V2)
# ==========================================

PHOTO_PICKER_HTML = """
<div class="muse-picker">
  <label for="muse-photo-input">Choose a photo from your gallery 📸</label>
  <input id="muse-photo-input" type="file" accept="image/*">
  <button id="muse-photo-clear" type="button" hidden aria-label="Remove selected photo">✕</button>
  <p id="muse-photo-status">No photo selected.</p>
</div>
"""

PHOTO_PICKER_CSS = """
.muse-picker {
  border: 1px dashed #c9a4e8;
  border-radius: 14px;
  padding: 14px;
  background: rgba(255,255,255,.06);
  color: #f4e8ff;
  font-family: sans-serif;
}
.muse-picker label { display:block; font-weight:650; margin-bottom:8px; }
.muse-picker input { display:block; width:100%; color:#f4e8ff; font-size:14px; }
.muse-picker p { color:#d8c2e8; font-size:13px; overflow-wrap:anywhere; }
.muse-picker { position:relative; }
#muse-photo-clear {
  float:right; border:1px solid #d9a8ff; border-radius:50%;
  width:30px; height:30px; background:#3a2452; color:#fff;
  font-size:17px; line-height:1; cursor:pointer;
}
#muse-photo-clear[hidden] { display:none; }
"""

PHOTO_PICKER_JS = """
export default function(component) {
  const { setStateValue, parentElement } = component;
  const input = parentElement.querySelector("#muse-photo-input");
  const status = parentElement.querySelector("#muse-photo-status");
  const clear = parentElement.querySelector("#muse-photo-clear");
  if (!input || input.dataset.bound === "1") return;
  input.dataset.bound = "1";

  const clearPhoto = () => {
    input.value = "";
    status.textContent = "No photo selected.";
    clear.hidden = true;
    setStateValue("photo", null);
    setStateValue("photo_error", null);
  };
  clear.addEventListener("click", clearPhoto);

  input.addEventListener("change", async () => {
    const file = input.files && input.files[0];
    if (!file) {
      status.textContent = "No photo selected.";
      return;
    }
    status.textContent = "Reading " + (file.name || "photo") + "…";
    try {
      let blob = file;
      let outputName = file.name || "muse-photo";
      // Resize common camera formats before transfer to keep mobile payloads small.
      if (window.createImageBitmap && /^image\\/(jpeg|png|webp)$/i.test(file.type)) {
        try {
          const bitmap = await createImageBitmap(file);
          const scale = Math.min(1, 1600 / Math.max(bitmap.width, bitmap.height));
          const canvas = document.createElement("canvas");
          canvas.width = Math.max(1, Math.round(bitmap.width * scale));
          canvas.height = Math.max(1, Math.round(bitmap.height * scale));
          canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
          bitmap.close && bitmap.close();
          blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.88));
          if (!blob) blob = file;
          else outputName = outputName.replace(/\\.[^.]+$/, "") + ".jpg";
        } catch (_) { blob = file; }
      }
      const dataUrl = await new Promise((resolve, reject) => {
        const reader = new FileReader();
        reader.onload = () => resolve(reader.result);
        reader.onerror = () => reject(new Error("Browser could not read the selected photo."));
        reader.readAsDataURL(blob);
      });
      const base64 = String(dataUrl).split(",", 2)[1];
      if (!base64) throw new Error("The selected photo returned no data.");
      status.textContent = "Selected: " + outputName + " (" + (blob.size / 1048576).toFixed(2) + " MB)";
      clear.hidden = false;
      setStateValue("photo_error", null);
      setStateValue("photo", {
        name: outputName,
        mime: blob.type || file.type || "application/octet-stream",
        data: base64
      });
    } catch (error) {
      status.textContent = error.message || "Could not read this photo.";
      setStateValue("photo_error", String(error));
    }
  });
}
"""

muse_photo_picker = st.components.v2.component(
    "muse_photo_picker_v2",
    html=PHOTO_PICKER_HTML,
    css=PHOTO_PICKER_CSS,
    js=PHOTO_PICKER_JS,
)


class BrowserUploadedImage:
    """UploadedFile-compatible wrapper for the native browser picker."""

    def __init__(self, payload):
        self.name = payload["name"]
        self.type = payload.get("mime", "application/octet-stream")
        self._data = base64.b64decode(payload["data"], validate=True)
        self.size = len(self._data)

    def getvalue(self):
        return self._data


# ==========================================
# IMAGE CONFIGURATION
# ==========================================

register_heif_opener()

MAX_IMAGE_SIZE = (1280, 1280)
# Streamlit Cloud and the hosting proxy still impose an overall request limit.
# This is a generous application-level limit for full-resolution camera photos.
MAX_UPLOAD_MB = 200

# Accept high-resolution camera images; resize them before model inference.
# The upload-size limit above remains the practical safeguard against oversized files.
MAX_IMAGE_PIXELS = None
Image.MAX_IMAGE_PIXELS = None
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

.stButton button {
    background: #d9a8ff;
    color: #251333;
    border-radius: 25px;
    font-weight: bold;
    border: none;
}

.stLinkButton a {
    background: #d9a8ff;
    color: #251333 !important;
    border-radius: 20px;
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
# UNIVERSAL PHOTO PROCESSING
# ==========================================

def read_uploaded_image(uploaded_file):

    if uploaded_file is None:
        return None

    image_bytes = uploaded_file.getvalue()

    if not image_bytes:
        raise ValueError("The selected photo is empty.")

    if len(image_bytes) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError(
            f"Photo exceeds the {MAX_UPLOAD_MB} MB upload limit."
        )

    image_file = io.BytesIO(image_bytes)

    try:

        with warnings.catch_warnings():

            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning
            )

            with Image.open(image_file) as source:

                image_format = (
                    source.format or ""
                ).upper()

                supported_formats = {
                    "JPEG",
                    "PNG",
                    "WEBP",
                    "HEIF",
                    "HEIC"
                }

                if image_format not in supported_formats:
                    raise ValueError(
                        f"Unsupported image format: {image_format}"
                    )

                width, height = source.size

                if width <= 0 or height <= 0:
                    raise ValueError(
                        "Invalid image dimensions."
                    )

                # Do not reject a supported photo just because its pixel count
                # is high. Downsample JPEGs during decoding where Pillow supports it.
                if image_format == "JPEG":
                    source.draft(
                        "RGB",
                        MAX_IMAGE_SIZE
                    )

                # Resize to the model-ready working size before inference.
                # JPEG draft() above avoids fully decoding many very large JPEGs.
                source.thumbnail(
                    MAX_IMAGE_SIZE,
                    Image.Resampling.LANCZOS,
                    reducing_gap=3.0
                )

                source.load()

                # Correct camera orientation.
                image = ImageOps.exif_transpose(source)

                # Standardise colour mode.
                image = image.convert("RGB")

                # Final dimension check.
                image.thumbnail(
                    MAX_IMAGE_SIZE,
                    Image.Resampling.LANCZOS
                )

                if image.width <= 0 or image.height <= 0:
                    raise ValueError(
                        "Invalid processed image."
                    )

                return image.copy()

    except Image.DecompressionBombError as error:

        raise ValueError(
            "This photo is too large to process safely."
        ) from error

    except Image.DecompressionBombWarning as error:

        raise ValueError(
            "This photo has an unsafe number of pixels."
        ) from error

    except (OSError, SyntaxError) as error:

        raise ValueError(
            "Unable to decode this photo. "
            "Try exporting it as JPG or PNG."
        ) from error

    finally:

        image_file.close()


# ==========================================
# PHOTO VIBE PREDICTION
# ==========================================

def predict_photo(image):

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
# SPOTIFY AUTHENTICATION
# ==========================================

def get_spotify_credentials():

    try:

        client_id = st.secrets["SPOTIFY_CLIENT_ID"]
        client_secret = st.secrets["SPOTIFY_CLIENT_SECRET"]

    except Exception:

        client_id = os.getenv("SPOTIFY_CLIENT_ID")
        client_secret = os.getenv("SPOTIFY_CLIENT_SECRET")

    if not client_id or not client_secret:

        raise ValueError(
            "Spotify credentials are missing. "
            "Check Streamlit Secrets."
        )

    return client_id.strip(), client_secret.strip()


@st.cache_data(ttl=3300)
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

    if response.status_code != 200:

        raise RuntimeError(
            f"Spotify authentication failed "
            f"({response.status_code}): "
            f"{response.text[:400]}"
        )

    access_token = response.json().get("access_token")

    if not access_token:

        raise RuntimeError(
            "Spotify did not return an access token."
        )

    return access_token


# ==========================================
# LIVE SPOTIFY SEARCH
# ==========================================

def search_spotify(
    query,
    token,
    limit=10,
    offset=0
):

    if not query or not query.strip():

        raise ValueError(
            "Please enter a song, artist, genre or mood."
        )

    params = {
        "q": query.strip(),
        "type": "track",
        "limit": min(limit, 10),
        "offset": offset,
        "market": "IN"
    }

    response = requests.get(
        "https://api.spotify.com/v1/search",

        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/json"
        },

        params=params,
        timeout=25
    )

    if response.status_code == 401:

        get_spotify_token.clear()

        client_id, client_secret = get_spotify_credentials()

        token = get_spotify_token(
            client_id,
            client_secret
        )

        response = requests.get(
            "https://api.spotify.com/v1/search",

            headers={
                "Authorization": f"Bearer {token}"
            },

            params=params,
            timeout=25
        )

    if response.status_code != 200:

        raise RuntimeError(
            f"Spotify search failed "
            f"({response.status_code}): "
            f"{response.text[:400]}"
        )

    tracks = response.json().get("tracks", {})

    results = []

    for track in tracks.get("items", []):

        spotify_url = track.get(
            "external_urls", {}
        ).get("spotify")

        if not spotify_url:
            continue

        results.append({

            "name": track.get("name", "Unknown"),

            "artist": ", ".join(
                artist["name"]
                for artist in track.get("artists", [])
            ),

            "album": track.get(
                "album", {}
            ).get("name", "Unknown"),

            "url": spotify_url

        })

    return results, tracks.get("total", 0)


# ==========================================
# SPOTIFY SONG CARD DISPLAY
# ==========================================

def display_song_cards(songs):

    for song in songs:

        with st.container(border=True):

            st.markdown(
                f"**{song['name']}**"
            )

            st.write(
                f"Artist: {song['artist']}"
            )

            st.caption(
                f"Album: {song['album']}"
            )

            st.link_button(
                "Listen on Spotify ↗",
                song["url"]
            )


# ==========================================
# PHOTO UPLOAD
# ==========================================

st.markdown("## What's the vibe? ✨")

st.write(
    "Upload a photo and let MUSE discover its musical personality."
)

photo_picker_result = muse_photo_picker(
    key="muse_photo_picker_v2",
)

uploaded_image = None
upload_payload = getattr(photo_picker_result, "photo", None)
if isinstance(upload_payload, dict) and upload_payload.get("data"):
    try:
        uploaded_image = BrowserUploadedImage(upload_payload)
    except Exception as error:
        st.error("MUSE couldn't receive that photo. Please choose it again.")
        st.caption(str(error))
elif getattr(photo_picker_result, "photo_error", None):
    st.error(photo_picker_result.photo_error)

image = None

if uploaded_image is not None:

    st.success("Photo selected successfully!")

    st.write(
        "**Filename:**",
        uploaded_image.name
    )

    st.write(
        "**File size:**",
        f"{uploaded_image.size / (1024 * 1024):.2f} MB"
    )

    st.write(
        "**File type:**",
        uploaded_image.type or "Unknown"
    )

    try:

        with st.spinner("Optimising your photo..."):

            image = read_uploaded_image(
                uploaded_image
            )

        st.image(
            image,
            caption="Your uploaded moment ✨",
            width=450
        )

        st.success("Photo ready for MUSE!")

        st.caption(
            f"Processed dimensions: "
            f"{image.width} × {image.height}"
        )

    except Exception as error:

        st.error(
            "MUSE couldn't process this photo."
        )

        st.error(str(error))

else:

    st.info("Choose a photo to get started.")


# ==========================================
# USER MUSIC PREFERENCE
# ==========================================

preference = st.text_input(
    "Tell MUSE what you're feeling",

    placeholder=(
        "Dreamy, nostalgic, romantic, "
        "indie, late-night..."
    )
)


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

            with st.spinner("Reading your photo's vibe..."):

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

            st.error("Could not process your photo.")
            st.error(str(error))


# ==========================================
# PHOTO PERSONALITY
# ==========================================

if "muse_scene" in st.session_state:

    st.markdown("### Your photo's personality")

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

    try:

        client_id, client_secret = get_spotify_credentials()

        token = get_spotify_token(
            client_id,
            client_secret
        )

        query = st.session_state["spotify_query"]

        offset = st.session_state["spotify_offset"]

        with st.spinner("Searching Spotify live..."):

            recommendations, total = search_spotify(
                query,
                token,
                limit=10,
                offset=offset
            )

        st.markdown("### Your soundtrack 🎧")

        st.caption(f"Search: {query}")

        if recommendations:

            st.caption(
                f"Showing results {offset + 1}–"
                f"{offset + len(recommendations)} "
                f"from {total:,} matching tracks."
            )

            display_song_cards(recommendations)

            if offset + 10 < total and offset + 10 < 1000:

                if st.button("Explore more songs 🎵"):

                    st.session_state["spotify_offset"] += 10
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

        st.error("Spotify integration error.")
        st.code(str(error))


# ==========================================
# INSTAGRAM CAPTIONS
# ==========================================

if "muse_caption" in st.session_state:

    st.markdown("### Instagram caption ideas 📸")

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
