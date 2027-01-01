import os, random, warnings
from pathlib import Path
os.environ["KERAS_BACKEND"] = "torch"
import gradio as gr
import numpy as np, requests, joblib
from PIL import Image, ImageOps, ImageFile
from pillow_heif import register_heif_opener
from keras.models import load_model
from keras.applications.mobilenet_v2 import preprocess_input

register_heif_opener()
Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = False
ROOT = Path(__file__).resolve().parent
MAX_SIZE = (1280, 1280)
SUPPORTED = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}

def load_assets():
    genre = joblib.load(ROOT / "MUSE_Genre_Model.joblib")
    mood = joblib.load(ROOT / "MUSE_Mood_Model.joblib")
    photo = load_model(ROOT / "MUSE_Photo_Vibe_Model.keras", compile=False)
    return genre, mood, photo

genre_model, mood_bundle, photo_model = load_assets()

def read_photo(path):
    if not path:
        raise ValueError("Please choose a photo first.")
    p = Path(path)
    if p.suffix.lower() not in SUPPORTED:
        raise ValueError("Supported formats: JPG, PNG, WEBP, HEIC and HEIF.")
    if p.stat().st_size > 200 * 1024 * 1024:
        raise ValueError("Photo exceeds the 200 MB limit.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(p) as source:
                if (source.format or "").upper() not in {"JPEG","PNG","WEBP","HEIF","HEIC"}:
                    raise ValueError("Unsupported image format.")
                source = ImageOps.exif_transpose(source)
                source.thumbnail(MAX_SIZE, Image.Resampling.LANCZOS, reducing_gap=3.0)
                source.load()
                return source.convert("RGB").copy()
    except (OSError, SyntaxError) as exc:
        raise ValueError("Unable to decode this photo. Try JPG or PNG.") from exc

def predict(image):
    image = image.convert("RGB").resize((160,160), Image.Resampling.LANCZOS)
    arr = preprocess_input(np.expand_dims(np.asarray(image,dtype=np.float32),0))
    classes = ["buildings","forest","glacier","mountain","sea","street"]
    scores = photo_model.predict(arr, verbose=0)[0]
    scene = classes[int(np.argmax(scores))]
    vibe = "Urban" if scene in {"buildings","street"} else "Nature"
    return scene, vibe, float(np.max(scores))*100

def get_token():
    cid, secret = os.getenv("SPOTIFY_CLIENT_ID"), os.getenv("SPOTIFY_CLIENT_SECRET")
    if not cid or not secret:
        raise ValueError("Spotify secrets missing. Add SPOTIFY_CLIENT_ID and SPOTIFY_CLIENT_SECRET in Space Settings → Secrets.")
    r = requests.post("https://accounts.spotify.com/api/token",
        data={"grant_type":"client_credentials"}, auth=(cid.strip(),secret.strip()), timeout=20)
    if r.status_code != 200: raise RuntimeError(f"Spotify authentication failed ({r.status_code}).")
    token = r.json().get("access_token")
    if not token: raise RuntimeError("Spotify did not return an access token.")
    return token

def soundtrack(path, preference):
    try:
        image = read_photo(path)
        scene, vibe, confidence = predict(image)
        query = (preference or "").strip() or ("indie pop alternative hip hop" if vibe=="Urban" else "dream pop acoustic indie")
        r = requests.get("https://api.spotify.com/v1/search",
            headers={"Authorization":f"Bearer {get_token()}", "Accept":"application/json"},
            params={"q":query,"type":"track","limit":10,"market":"IN"}, timeout=25)
        if r.status_code != 200: raise RuntimeError(f"Spotify search failed ({r.status_code}).")
        tracks = r.json().get("tracks",{}).get("items",[])
        lines=[]
        for t in tracks:
            url=t.get("external_urls",{}).get("spotify")
            if url:
                artist=", ".join(a.get("name","") for a in t.get("artists",[]))
                lines.append(f"**{t.get('name','Unknown')}** — {artist}  \n[Listen on Spotify ↗]({url})")
        songs="\n\n".join(f"{i}. {s}" for i,s in enumerate(lines,1)) or "No tracks found. Try another preference."
        result=f"### Your photo's personality ✨\n- **Scene:** {scene.title()}\n- **Vibe:** {vibe}\n- **AI confidence:** {confidence:.2f}%\n\n### Your soundtrack 🎧\nSearch: *{query}*\n\n{songs}"
        caption=random.choice(["Somewhere between a moment and a memory. ✨","The vibe speaks louder than words. 🪩","A little lost in my own soundtrack. 🎧","Main character energy, always. 💜","If this moment had a sound, this would be it. 🌙"])
        return image, result, caption
    except Exception as exc:
        return None, f"**MUSE couldn't complete the analysis.**\n\n{exc}", ""

CSS = ".gradio-container{background:linear-gradient(135deg,#170f2e,#30204e,#482d60)!important;color:white!important} #title{text-align:center;color:#e9c8ff} #title h1{font-size:3.4rem;font-weight:900;letter-spacing:.12em}"
with gr.Blocks(css=CSS,title="MUSE | Find Your Sound",theme=gr.themes.Soft(primary_hue="purple")) as demo:
    gr.Markdown("# MUSE ✦",elem_id="title")
    gr.Markdown("Your photos have a soundtrack. Let's find it.")
    gr.Markdown("## What's the vibe? ✨\nUpload a photo and let MUSE discover its musical personality.")
    with gr.Row():
        photo=gr.File(label="Choose a photo from your device 📸",file_types=[".jpg",".jpeg",".png",".webp",".heic",".heif"],file_count="single",type="filepath")
        with gr.Column():
            preference=gr.Textbox(label="Tell MUSE what you're feeling",placeholder="Dreamy, nostalgic, romantic, indie, late-night...")
            go=gr.Button("Find my soundtrack ✨",variant="primary")
    preview=gr.Image(label="Your uploaded moment",type="pil",interactive=False)
    result=gr.Markdown()
    caption=gr.Textbox(label="Instagram caption idea 📸",interactive=False)
    go.click(soundtrack,[photo,preference],[preview,result,caption])
    gr.Markdown("---\n<div style='text-align:center;color:#d9bce9'>MUSE ✦ Made for moments that deserve music.</div>")
if __name__=="__main__":
    demo.queue(max_size=20).launch(server_name="0.0.0.0",server_port=int(os.getenv("PORT","7860")))
