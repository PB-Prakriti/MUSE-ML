# MUSE ✦ — Find the Sound of Your Vibe

<p align="center">
  <strong>Your photos have a soundtrack. Your search has no limits.</strong><br>
  An AI-powered music discovery project combining machine learning, photo-vibe analysis and live Spotify search.
</p>

<p align="center">
  <a href="https://muse-ml-brfquiozjpaeicpfx3ry6a.streamlit.app/">✦ EXPERIENCE MUSE LIVE</a> ·
  <a href="https://github.com/PB-Prakriti/MUSE-ML">GitHub Repository</a>
</p>

---

## ✨ About MUSE

MUSE explores the connection between **visual moments, moods and music**. Users can search Spotify live using a song, artist, genre or a free-text description of the sound they want. They can also upload a photo and let MUSE classify its scene, map it to a broad visual vibe and use that vibe to start a music search.

The project brings together three trained machine-learning models — for **music genre classification, music mood classification and photo scene classification** — alongside a live Spotify Web API integration.

## 🎧 Live Spotify Search — Discover Music in Real Time

Live Spotify discovery is a central part of MUSE. Rather than limiting users to a small, fixed list of songs, MUSE sends search queries to the **Spotify Web API** and displays matching tracks from Spotify's catalogue.

- **Search your way:** Search by track, artist, genre or a natural-language mood / vibe description.
- **Live catalogue results:** Results are retrieved from Spotify when a search is made.
- **Album artwork and track details:** Browse track names, artists and album information with available cover artwork.
- **Open in Spotify:** Each result provides a direct Spotify link.
- **Explore further:** Load more matching tracks using paginated search results.
- **Photo-led discovery:** Use the detected photo vibe as a starting query, with an optional personal music preference.

Examples of searches include *dreamy Bengali indie*, *2000s Bollywood*, *late-night R&B*, *nostalgic soft rock* and an artist or track name.

MUSE uses Spotify's **Client Credentials** flow. The client ID and secret are supplied through Streamlit Secrets or environment variables and must not be committed to GitHub. Requests use the India market (`market=IN`). The integration supports music search and Spotify linking; it does not stream full tracks inside MUSE.

## 🧠 Machine Learning — The Core Project Work

MUSE includes three distinct trained models. Each has its own dataset, preprocessing pipeline and prediction task.

### 1. 🎼 Music Genre Classification

**Goal:** Predict a music genre from numerical audio features.

- **Dataset:** Music Genre Dataset — 9,990 audio segments, with 58 numerical audio features and a genre label after preprocessing.
- **Preprocessing:** The filename field is removed from the processed feature table. The data is split by original track using `StratifiedGroupKFold` to reduce segment leakage between training and test sets.
- **Models compared:** Support Vector Machine (SVM), Random Forest, K-Nearest Neighbours (KNN), Decision Tree, Logistic Regression and an Artificial Neural Network / MLP.
- **Selected model:** SVM.
- **Recorded result:** **74.49% accuracy** and **74.26% F1 score** in the reported model comparison.

The saved pipeline is `MUSE_Genre_Model.joblib`.

### 2. 💗 Music Mood Classification

**Goal:** Classify a song's mood from its numerical audio features and valence / arousal information.

- **Dataset:** DEAM-derived song-level data — 1,802 songs and 520 acoustic feature columns, with valence and arousal annotations.
- **Mood labels:** Happy / Upbeat, Calm / Relaxed, Tense / Intense and Sad / Low-energy.
- **Models compared:** Random Forest, Extra Trees, SVM, KNN and Logistic Regression.
- **Model selection:** SVM was selected based on the reported weighted F1 score of **56.80%**. Extra Trees recorded **63.43% accuracy** in the model comparison.

The saved bundle is `MUSE_Mood_Model.joblib`; it contains the trained model, imputer and feature-column information.

### 3. 📸 Photo Scene Classification

**Goal:** Identify the scene shown in an uploaded photo.

- **Dataset:** Intel Image Classification — **14,034 images** across six classes.
- **Architecture:** MobileNetV2.
- **Input size:** 160 × 160 RGB images.
- **Preprocessing:** MobileNetV2 `preprocess_input`.
- **Training setup:** 11,228 training images and 2,806 validation images.
- **Recorded result:** **94.6% training accuracy** and **91.3% validation accuracy** after 8 epochs.

The six output classes are:

`buildings` · `forest` · `glacier` · `mountain` · `sea` · `street`

For the photo-to-music experience, the scene output is mapped to a broader vibe:

| Predicted scene | Mapped vibe |
|---|---|
| Buildings, street | Urban |
| Forest, glacier, mountain, sea | Nature |

The saved model is `MUSE_Photo_Vibe_Model.keras`.

### Model Assets

| File | Description |
|---|---|
| `MUSE_Genre_Model.joblib` | Trained genre-classification pipeline |
| `MUSE_Mood_Model.joblib` | Trained mood model bundle, including preprocessing information |
| `MUSE_Photo_Vibe_Model.keras` | Trained MobileNetV2 photo scene classifier |

> **Important distinction:** The genre and mood models are trained on audio features; they do not analyse image pixels. In the current deployed photo workflow, the photo model predicts the scene, the scene is mapped to Urban or Nature, and that vibe (plus any user preference) is used to form a Spotify search query. The three models are separate project components, not a single end-to-end photo-to-audio neural network.

## 📸 Photo-to-Music Experience

1. Upload a photo.
2. The MobileNetV2 model predicts one of the six scene classes.
3. MUSE maps the predicted scene to an Urban or Nature vibe.
4. Optionally describe the music direction you want.
5. MUSE uses the vibe and preference to search Spotify live.
6. Browse matching tracks and open a selection in Spotify.
7. Get an Instagram-style caption idea for the moment.

Users can also skip the photo workflow and go straight to live Spotify search.

## 📊 Datasets Included

The repository contains the CSV files used or generated during data preparation and experimentation.

| Dataset file | Contents |
|---|---|
| `Music_Genre_Dataset(original).csv` | Original music genre audio-feature data |
| `MUSE_Music_Genre_Dataset(processed).csv` | Processed genre features and labels |
| `MUSE_Music_Mood_Original.csv` | Original mood data and valence / arousal annotations |
| `MUSE_Music_Mood_Processed.csv` | Processed mood features and derived mood labels |
| `MUSE_Photo_Vibe_Original.csv` | Image paths and original scene labels |
| `MUSE_Photo_Vibe_Processed.csv` | Image paths, scene labels and mapped vibe labels |
| `MUSE_Song_Catalogue_Original.csv` | Song catalogue collected during Spotify API experiments |
| `MUSE_Song_Catalogue_Processed.csv` | Cleaned song catalogue |

### Dataset references

- **Photo dataset:** [Intel Image Classification — Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The original image files need to be downloaded separately to reproduce photo-model training; the CSVs contain image paths and labels.
- **Mood dataset:** [DEAM song-level features](https://github.com/asher0913/deam-song-level-features/releases/download/1/deam_song_level_features.csv).
- **Genre dataset:** The original audio-feature CSV is included in this repository. Its upstream source URL was not recorded in the project documentation.

Please follow the licensing and usage terms of the original datasets.

## 🛠️ Technologies Used

- **Python** — project language
- **Streamlit** — interactive web application
- **Spotify Web API** — live music search and track links
- **scikit-learn** — genre and mood model training and evaluation
- **Keras / MobileNetV2** — photo scene classification
- **Pandas and NumPy** — data preparation and numerical processing
- **Pillow** — image loading and preprocessing
- **Google Colab** — model development and training
- **Git and GitHub** — version control and project repository

## 🌐 Try MUSE

**[Open the deployed MUSE website](https://muse-ml-brfquiozjpaeicpfx3ry6a.streamlit.app/)**

The project is available through the live website — no local installation is required to try it.

## 📓 Project Notebook

The `MUSE.ipynb` notebook documents the project's dataset preparation, feature processing, model comparisons, training and evaluation, model saving, photo inference tests and Spotify API experiments.

## ⚠️ Scope and Limitations

- The photo model recognises the six scene classes represented in the Intel Image Classification dataset; it is not a general-purpose emotion detector.
- Urban / Nature is a rule-based mapping from the predicted scene, not a separately trained vibe classifier.
- The current photo-to-music workflow uses the predicted visual vibe to form a Spotify search query. It does not feed photo pixels into the genre or mood models.
- Genre and mood classifiers require compatible numerical audio-feature inputs.
- Spotify search results depend on Spotify's catalogue and API availability. MUSE links to Spotify and does not provide full in-app playback.
- The original Intel image dataset must be obtained separately to reproduce image-model training from scratch.

---

<p align="center">
  <strong>MUSE ✦ Your moments. Your music. Your mood.</strong><br>
  <sub>Built to explore the sound behind every vibe.</sub>
</p>
