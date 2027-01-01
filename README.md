---
title: MUSE
emoji: 🎧
colorFrom: purple
colorTo: pink
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# MUSE ✦

Your photos have a soundtrack. Upload a photo, let MUSE identify its scene and vibe, get Spotify recommendations and an Instagram caption.

## Space secrets

Add `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET` in **Settings → Secrets**. Do not commit these credentials to the repository.

MUSE uses Spotify's Client Credentials flow for track search. It does not play full tracks inside the app.

## Included trained models

- `MUSE_Genre_Model.joblib`
- `MUSE_Mood_Model.joblib`
- `MUSE_Photo_Vibe_Model.keras`

The genre and mood model files are loaded as project assets. Photo inference uses the existing MobileNetV2-based photo model with its six trained scene classes.

## Upload

The Gradio file component uses Gradio's upload handling instead of Streamlit's file-uploader flow. Supported input formats: JPG, PNG, WEBP, HEIC and HEIF. Photos are resized before model inference.
