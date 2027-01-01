# MUSE ✦ — Find the Sound of Your Vibe

<p align="center">
  <strong>Your photos have a soundtrack. Your search has no limits.</strong><br>
  An AI-powered visual vibe experience with live Spotify music discovery.
</p>

<p align="center">
  <a href="https://muse-ml-brfquiozjpaeicpfx3ry6a.streamlit.app/">✦ Try MUSE Live</a> ·
  <a href="https://github.com/PB-Prakriti/MUSE-ML">GitHub Repository</a>
</p>

---

## ✨ What is MUSE?

MUSE is an AI-powered music discovery experience built around one simple idea: **every moment has a sound.** Explore music by searching Spotify in real time, or upload a photo and let MUSE read its visual vibe before suggesting a musical direction.

It brings together live music search, image classification, machine-learning experiments and a playful, Gen Z-inspired interface. Whether you're looking for Bengali indie, nostalgic Bollywood, dreamy pop, late-night R&B or a particular artist, MUSE makes discovering your next repeat song feel personal and effortless.

## 🎧 Live Spotify Discovery — The Heart of MUSE

Music discovery is a core feature of MUSE, not just an add-on. The application connects directly to the **Spotify Web API** and searches Spotify's catalogue live.

- **Search anything:** Find tracks using song titles, artists, genres, moods, languages or descriptive phrases.
- **Real-time results:** Search requests are sent to Spotify, so results are not restricted to a small, pre-written recommendation list.
- **Explore more:** Browse additional matching tracks through paginated search results.
- **See the music:** Results display track names, artists, album details and available album artwork.
- **Open directly in Spotify:** Each result includes a direct Spotify link, making it easy to continue listening there.
- **Personalise the search:** Describe the sound you're in the mood for — for example, *dreamy Bengali indie*, *2000s Bollywood heartbreak*, *soft girl autumn* or *music for a late-night drive*.

MUSE uses Spotify's **Client Credentials** authentication flow. API credentials are stored in Streamlit Secrets or environment variables and should never be committed to the repository. Search requests use the India market (`market=IN`). Spotify API access in this project is for discovery and linking; it does not provide full in-app playback or Spotify Premium functionality.

## 📸 Photo-to-Vibe Matching

Upload a photo and MUSE uses its trained image-classification model to identify the scene and map it to a broader visual vibe.

| Detected scene | MUSE vibe |
|---|---|
| Buildings, street | Urban |
| Forest, glacier, mountain, sea | Nature |

The photo workflow can use the detected vibe as a starting point for a Spotify search. You can also add your own music direction to make the search more personal.

## 💫 More Features

- **AI scene classification:** Recognises six scene categories from an uploaded image.
- **Vibe-based music discovery:** Uses the photo's Urban or Nature mapping to suggest a starting search direction.
- **Free-text music preferences:** Lets users describe the music they want instead of being limited to preset mood buttons.
- **Instagram-style captions:** Generates a short caption idea to pair with the uploaded moment.
- **Streamlit web experience:** A responsive, interactive interface with a playful visual identity.

## 🧠 Machine Learning Components

MUSE includes three trained model assets developed and evaluated during the project.

| Model | Data | Role |
|---|---|---|
| Music genre classifier | Music Genre Dataset | Classifies genre from numerical audio features. |
| Music mood classifier | DEAM-derived song-level features | Predicts one of four mood groups from audio features. |
| Photo scene classifier | Intel Image Classification | Classifies uploaded images into six scene categories. |

### Photo scene model

The photo classifier uses **MobileNetV2**, with 160 × 160 RGB image inputs and MobileNetV2 preprocessing. Its output classes are `buildings`, `forest`, `glacier`, `mountain`, `sea` and `street`.

### Music genre model

The genre workflow prepares numerical audio features and compares multiple classifiers, including SVM, Random Forest, KNN, Decision Tree, Logistic Regression and an MLP/ANN model. Track-grouped splitting is used to reduce the risk of segments from the same original track appearing in both training and test sets.

### Music mood model

The mood workflow derives four mood labels from valence and arousal annotations:

- Happy / Upbeat
- Calm / Relaxed
- Tense / Intense
- Sad / Low-energy

> **Implementation clarification:** The genre and mood models are trained on audio features. They are included as project assets and documented in the notebook, but they are not applied directly to uploaded image pixels. The current photo-upload experience uses the photo scene model and Spotify live search to discover tracks.

## 📂 Datasets

The repository includes the CSV datasets used or produced during development.

| File | Description |
|---|---|
| `Music_Genre_Dataset(original).csv` | Original audio-feature dataset with filename and genre label. |
| `MUSE_Music_Genre_Dataset(processed).csv` | Processed genre dataset with cleaned feature columns and labels. |
| `MUSE_Music_Mood_Original.csv` | Original song-level mood feature data and valence/arousal annotations. |
| `MUSE_Music_Mood_Processed.csv` | Processed mood dataset with derived mood labels. |
| `MUSE_Photo_Vibe_Original.csv` | Image-path records and original scene labels. |
| `MUSE_Photo_Vibe_Processed.csv` | Image paths, scene labels and mapped vibe labels. |
| `MUSE_Song_Catalogue_Original.csv` | Song catalogue collected during Spotify API experiments. |
| `MUSE_Song_Catalogue_Processed.csv` | Cleaned song catalogue with duplicate tracks removed. |

### Dataset references

- **Photo dataset:** [Intel Image Classification — Kaggle](https://www.kaggle.com/datasets/puneet6060/intel-image-classification). The image files must be downloaded separately to reproduce photo-model training; the CSV files contain image paths and labels.
- **Mood dataset:** [DEAM song-level features](https://github.com/asher0913/deam-song-level-features/releases/download/1/deam_song_level_features.csv).
- **Genre dataset:** The original audio-feature CSV is included in the repository. Add the original source URL here if it is available.

Please check and follow the licence and usage terms of each external dataset.

## 🛠️ Tech Stack

- **Language:** Python
- **Web application:** Streamlit
- **Live music discovery:** Spotify Web API, Requests
- **Machine learning:** scikit-learn
- **Deep learning / image classification:** Keras, MobileNetV2
- **Data processing:** Pandas, NumPy
- **Image handling:** Pillow
- **Development:** Google Colab
- **Version control:** Git and GitHub

## 🚀 Run MUSE Locally

1. Clone the repository:

   ```bash
   git clone https://github.com/PB-Prakriti/MUSE-ML.git
   cd MUSE-ML
   ```

2. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Add your Spotify API credentials to `.streamlit/secrets.toml`:

   ```toml
   SPOTIFY_CLIENT_ID = "your_spotify_client_id"
   SPOTIFY_CLIENT_SECRET = "your_spotify_client_secret"
   ```

   Keep this file private. Never commit API credentials to GitHub.

4. Start the application:

   ```bash
   streamlit run app.py
   ```

Use the Python and dependency versions configured for the deployed application.

## 🔍 Project Workflow

1. Users can search Spotify directly using a song, artist, genre or free-text mood description.
2. MUSE authenticates with Spotify and retrieves live track search results.
3. Users can alternatively upload a photo for scene classification.
4. The predicted scene is mapped to an Urban or Nature vibe.
5. MUSE uses that vibe, along with any user-provided preference, as a Spotify search query.
6. Users explore the returned tracks and open their favourites in Spotify.
7. MUSE can also generate an Instagram-style caption for the uploaded photo.

The `MUSE.ipynb` notebook documents dataset preparation, model training and evaluation, model saving, Spotify API experiments and development work.

## ⚠️ Notes and Limitations

- Photo classification is limited to the six classes in the Intel Image Classification dataset.
- Urban/Nature is a rule-based mapping from the predicted scene; it is not a separately trained emotion model.
- Spotify results and relevance depend on Spotify's catalogue and search service.
- Spotify links open in Spotify; the app does not stream full tracks itself.
- Genre and mood models require audio-feature inputs and do not infer audio properties from photographs.
- Reproducing photo-model training requires the original Intel image dataset, which is not embedded in the CSV files.

## 🌙 The MUSE Vibe

MUSE is for the song you didn't know you needed, the photo that feels like a movie scene, and the track that instantly becomes your new favourite. Search it, feel it, save it to your soundtrack.

<p align="center">
  <strong>MUSE ✦ Your moments. Your music. Your mood.</strong>
</p>
