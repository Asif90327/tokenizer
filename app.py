from flask import Flask, render_template, request
import nltk

# Initialize the Flask application
app = Flask(__name__)

# Download necessary NLTK datasets (only downloads if not already present)
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
    nltk.download('punkt_tab') # Might be needed in newer NLTK versions

try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger')
    nltk.download('averaged_perceptron_tagger_eng')

@app.route('/', methods=['GET', 'POST'])
def index():
    pos_tags = []
    sentence = ""
    
    # Check if the form was submitted (POST request)
    if request.method == 'POST':
        # Get the sentence from the input box
        sentence = request.form.get('sentence', '')
        
        if sentence:
            # Step 1: Tokenize the sentence into individual words
            tokens = nltk.word_tokenize(sentence)
            
            # Step 2: Apply Part-of-Speech (POS) tagging
            pos_tags = nltk.pos_tag(tokens)
            
    # Render the HTML page and pass the variables to it
    return render_template('index.html', sentence=sentence, pos_tags=pos_tags)

if __name__ == '__main__':
    # Run the Flask app in debug mode Server
    app.run(debug=True)
