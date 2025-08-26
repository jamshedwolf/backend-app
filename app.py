from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import re
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords, wordnet
from nltk import pos_tag
import nltk

# -------- Download required NLTK data safely --------
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('stopwords')

# Try downloading both POS tagger versions to avoid errors
try:
    nltk.download('averaged_perceptron_tagger')
except:
    pass
try:
    nltk.download('averaged_perceptron_tagger_eng')
except:
    pass

# -------- Load your model & vectorizer --------
model = joblib.load("mnb_model.pkl")        # trained Naive Bayes
vectorizer = joblib.load("vectorizer.pkl")  # trained CountVectorizer

# -------- Create Flask app --------
app = Flask(__name__)
CORS(app)  # allow frontend to call this API

# -------- Preprocessing Function --------
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Map POS tags from NLTK to WordNet
def get_wordnet_pos(treebank_tag):
    if treebank_tag.startswith('J'):
        return wordnet.ADJ
    elif treebank_tag.startswith('V'):
        return wordnet.VERB
    elif treebank_tag.startswith('N'):
        return wordnet.NOUN
    elif treebank_tag.startswith('R'):
        return wordnet.ADV
    else:
        return wordnet.NOUN  # default

def clean_text(text):
    # 1. Lowercase
    text = text.lower()
    
    # 2. Replace fancy quotes & apostrophes
    text = text.replace("’", "'").replace("“", '"').replace("”", '"')
    
    # 3. Remove URLs, emails, mentions, hashtags
    text = re.sub(r"http\S+|www\S+|https\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"@\w+|#\w+", "", text)
    
    # 4. Remove special characters, numbers, punctuation (keep spaces)
    text = re.sub(r"[^a-z\s']", "", text)
    
    # 5. Tokenize & remove stopwords
    words = text.split()
    words = [w for w in words if w not in stop_words]
    
    # 6. POS tagging and lemmatization
    if words:
        words_pos = pos_tag(words)
        words = [lemmatizer.lemmatize(word, get_wordnet_pos(pos)) for word, pos in words_pos]
    
    # 7. Join back to string
    return " ".join(words)

# -------- Prediction API --------
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        review = data.get("review", "")
        
        # Apply preprocessing
        review_clean = clean_text(review)
        
        # Convert review to BoW vector
        review_vec = vectorizer.transform([review_clean])
        
        # Predict sentiment
        pred = model.predict(review_vec)[0]  # 0 or 1
        prob = model.predict_proba(review_vec)[0].tolist()  # probabilities
        
        # Map to label
        label = "negative" if pred == 0 else "positive"
        
        return jsonify({"prediction": label, "probabilities": prob})
    
    except Exception as e:
        return jsonify({"error": str(e)})

# -------- Run Flask server --------
if __name__ == "__main__":
    app.run(debug=True)
 