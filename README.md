# WhatsApp-Based Classroom Communication Intelligence

## What this project does
Analyzes a WhatsApp classroom chat export using NLP and displays:
- active participants
- discussed topics
- frequently asked questions
- keywords
- sentiment
- peak activity
- assignment/project discussions
- repeated questions
- instructor summary

## Important privacy note
The included dataset is completely synthetic. Names are realistic-looking placeholder names and do not represent real people. Do not upload real student chat data to a public GitHub repository.

## Run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python train_model.py
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal.

## GitHub deployment
1. Create a GitHub repository.
2. Upload all project files.
3. Ensure `models/intent_model.joblib` and `models/sentiment_model.joblib` are included if you do not train during deployment.
4. Connect the repo to Streamlit Community Cloud.
5. Select `app.py` as the entrypoint and deploy.