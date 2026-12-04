# Human KNN: tea or coffee? (live demo)

Group 2, K-Nearest Neighbours, AIMS Senegal. Streamlit version.

- `streamlit_app.py`: the whole app (cleaning, scaling, KNN, baseline and the page).
- `class_survey_clean.csv`: the 19 students of the class survey.
- `.streamlit/config.toml`: orange, black and white theme.

## Run it locally
    pip install -r requirements.txt
    streamlit run streamlit_app.py

## Deploy on Streamlit Community Cloud (free)
1. Put these files at the root of a GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click "Create app", pick the repository, branch `main`, main file `streamlit_app.py`.
4. Click "Deploy". You get a public link to share with the class.
