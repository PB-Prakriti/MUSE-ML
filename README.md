# MUSE — AI-Powered Photo-to-Music Recommendation

<p align="center">
  <b>Turn a photo into a soundtrack that matches its vibe.</b><br>
  Upload an image, explore its visual scene, and discover music through Spotify.
</p>

<p align="center">
  <a href="https://muse-ml-brfquiozjpaeicpfx3ry6a.streamlit.app/">Live Demo</a> ·
  <a href="https://github.com/PB-Prakriti/MUSE-ML">GitHub Repository</a>
</p>

---

## Overview

**MUSE** is an AI-powered music discovery project that connects visual scenes with music discovery. Users upload a photo, MUSE predicts its scene category and maps it to a broader visual vibe. The app then uses the Spotify Web API to search for relevant tracks. Users can refine music searches with natural-language preferences and generate an Instagram-style caption.

The project combines machine learning, image classification, API integration, and an interactive Streamlit interface.

## Features

- **Photo vibe analysis:** Classifies uploaded images into six scene categories: buildings, forest, glacier, mountain, sea, and street.
- **Vibe mapping:** Maps buildings and street scenes to **Urban**, and forest, mountain, glacier, and sea scenes to **Nature**.
- **Live Spotify search:** Retrieves relevant tracks through the Spotify Web API.
- **Conversational refinement:** Users can describe preferred music, mood, genre, language, or atmosphere.
- **Instagram-style captions:** Generates captions to complement uploaded photos.
- **Interactive web interface:** Built with Streamlit.

## Machine Learning Components

| Component | Dataset / source | Purpose |
|---|---|---|
| Music genre classification | Music Genre Dataset | Trains a classifier using numerical audio features and genre labels. |
| Music mood classification | DEAM-derived song-level features | Predicts one of four mood groups using valence and arousal annotations. |
| Photo scene classification | Intel Image Classification | Classifies images into six visual scene categories. |
| Song catalogue | Spotify Web API search results | Stores a processed catalogue used during development and testing. Live app discovery uses Spotify search. |

### Photo scene model

The image classifier uses **MobileNetV2**, with 160 × 160 RGB input images and ImageNet-pretrained weights. Its six scene labels are:

`buildings`, `forest`, `glacier`, `mountain`, `sea`, `street`

The broader vibe mapping is:
- `buildings`, `street` → **Urban**
- `forest`, `mountain`, `glacier`, `sea` → **Nature**

The notebook uses MobileNetV2 preprocessing and trains the model for eight epochs.

### Music genre model

The genre workflow prepares numerical audio features, removes duplicate rows, handles missing numeric values, and uses `StratifiedGroupKFold` with original track groups to reduce the risk of segments from the same track appearing in both training and test sets. It compares SVM, Random Forest, KNN, Decision Tree, Logistic Regression, and an MLP/ANN model.

### Music mood model

Mood labels are derived from valence and arousal values:
- Happy / Upbeat
- Calm / Relaxed
- Tense / Intense
- Sad / Low-energy

The saved mood model is a bundle containing the trained estimator, imputer, and feature-column list.

> **Implementation note:** The genre and mood models are included as trained project assets. The deployed photo-upload workflow uses the photo model for image analysis and Spotify's live search endpoint for track discovery. The genre and mood models require audio-feature inputs; they do not classify image pixels.

## Datasets

The project includes the CSV datasets used or produced during development. The Intel image files themselves are downloaded separately; the photo CSV files record image paths and labels rather than embedding all image files.

| Dataset file | Description |
|---|---|
| `Music_Genre_Dataset(original).csv` | Original audio-feature dataset with filename and genre label. |
| `MUSE_Music_Genre_Dataset(processed).csv` | Processed genre dataset with cleaned feature columns and labels. |
| `MUSE_Music_Mood_Original.csv` | Original song-level mood features with valence/arousal annotations. |
| `MUSE_Music_Mood_Processed.csv` | Processed mood dataset with derived mood labels. |
| `MUSE_Photo_Vibe_Original.csv` | Image-path and original scene-label records. |
| `MUSE_Photo_Vibe_Processed.csv` | Image-path, original scene label, and mapped vibe label. |
| `MUSE_Song_Catalogue_Original.csv` | Raw song catalogue collected during Spotify API experiments. |
| `MUSE_Song_Catalogue_Processed.csv` | Cleaned song catalogue with duplicate tracks removed. |

### External dataset sources

- **Music Genre Dataset:** The original audio-feature CSV is included in this repository.
- **Music Mood Dataset:** [DEAM song-level features](https://github.com/asher0913/deam-song-level-features/releases/download/1/deam_song_level_features.csv).
- **Photo Scene Dataset:** [Intel Image Classification — Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification).

Follow each source dataset's licence and usage conditions. To reproduce photo-model training, download the original Intel image dataset from Kaggle; the CSV files contain image paths and labels, not the full image collection.

## Repository Contents

The existing application and trained model files are retained. The training notebook and dataset CSVs are included alongside them:

```text
MUSE-ML/
├── README.md
├── app.py
├── requirements.txt
├── MUSE_Genre_Model.joblib
├── MUSE_Mood_Model.joblib
├── MUSE_Photo_Vibe_Model.keras
├── MUSE_Song_Catalogue_Processed.csv
├── MUSE.ipynb
├── Music_Genre_Dataset(original).csv
├── MUSE_Music_Genre_Dataset(processed).csv
├── MUSE_Music_Mood_Original.csv
├── MUSE_Music_Mood_Processed.csv
├── MUSE_Photo_Vibe_Original.csv
├── MUSE_Photo_Vibe_Processed.csv
└── MUSE_Song_Catalogue_Original.csv
```

## Technology Stack

- **Language:** Python
- **Machine learning:** scikit-learn
- **Deep learning / image classification:** Keras, TensorFlow, MobileNetV2
- **Data processing:** Pandas, NumPy
- **Image processing:** Pillow
- **Music discovery:** Spotify Web API
- **Web application:** Streamlit
- **Development environment:** Google Colab
- **Version control:** Git and GitHub

## Run Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/PB-Prakriti/MUSE-ML.git
   cd MUSE-ML
   ```

2. Create and activate a virtual environment (recommended).

3. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. Add Spotify credentials to Streamlit secrets. Never commit credentials to GitHub:

   ```toml
   SPOTIFY_CLIENT_ID = "your_spotify_client_id"
   SPOTIFY_CLIENT_SECRET = "your_spotify_client_secret"
   ```

5. Start the app:

   ```bash
   streamlit run app.py
   ```

Use the Python version and dependency versions configured for the deployed Streamlit application.

## Spotify API Integration

MUSE uses Spotify's Client Credentials flow to obtain an access token and the Spotify Search endpoint to find tracks. Search requests use the Indian market (`market=IN`). Credentials are read from Streamlit Secrets or environment configuration and must never be hard-coded or committed.

Spotify links open the corresponding track in Spotify. This project does not provide Spotify Premium playback.

## Model and Data Workflow

The `MUSE.ipynb` notebook documents dataset preparation, model training, evaluation, saved model generation, Spotify API experiments, and integration experiments for the Streamlit application.

1. Load and inspect source datasets.
2. Clean and prepare genre, mood, and image-label data.
3. Train and compare machine-learning models for audio genre and mood tasks.
4. Train the MobileNetV2 photo scene classifier.
5. Save trained models and processed CSV files.
6. Connect Spotify search to the interactive application.
7. Deploy the Streamlit application.

## Limitations

- Photo scene labels are limited to the six categories in the Intel Image Classification dataset.
- Urban/Nature is a rule-based mapping from the six scene labels, not a separately trained mood detector.
- Spotify search relevance depends on Spotify's catalogue and search results.
- Spotify API access provides search and links; it does not enable full track playback.
- Genre and mood models require audio-feature inputs and cannot infer audio genre or mood directly from image pixels.
- Reproducing photo-model training requires downloading the original Intel image dataset separately.

## Future Improvements

- Expand scene and vibe categories.
- Improve ranking using richer track metadata and audio descriptors where available.
- Add more robust multilingual and regional music search.
- Evaluate recommendations with user feedback.
- Improve model explainability and document reproducible evaluation results.

## Author

**PB-Prakriti**

Developed as an AI/ML project combining image classification, music discovery, and web application development.

---

<p align="center"><b>MUSE — Find the sound of your vibe.</b></p>
