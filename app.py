
# ==========================================
# MAIN WEBSITE
# ==========================================

st.markdown("## What's the vibe? ✨")

st.write(
    "Upload a photo and let MUSE discover its musical personality."
)

uploaded_image = st.file_uploader(
    "Choose a photo from your phone gallery 📸",
    type=None,
    accept_multiple_files=False,
    key="muse_photo_upload"
)

image = None

if uploaded_image is not None:

    st.success("Photo selected successfully!")

    st.write("**Filename:**", uploaded_image.name)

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

            image = read_uploaded_image(uploaded_image)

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

        st.error("MUSE couldn't process this photo.")

        st.code(str(error))

else:

    st.info("Choose a photo to get started.")

preference = st.text_input(
    "Tell MUSE what you're feeling",
    placeholder="Dreamy, nostalgic, romantic, indie, late-night..."
)


# ==========================================
# FIND SOUNDTRACK
# ==========================================

if st.button("Find my soundtrack ✨"):

    if image is None:

        st.warning("Please select a photo first.")

    else:

        try:

            with st.spinner("Reading your photo's vibe..."):

                scene, vibe, confidence = predict_photo(image)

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
            st.exception(error)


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
        f"**Photo vibe:** {st.session_state['muse_vibe']}"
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

    st.info(st.session_state["muse_caption"])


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
