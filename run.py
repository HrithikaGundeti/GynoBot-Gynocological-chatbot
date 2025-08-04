from flask import Flask, render_template, request, Response
import google.generativeai as genai
import os
from dotenv import load_dotenv
from google.generativeai.types import HarmCategory, HarmBlockThreshold

# Load environment variables
load_dotenv()

app = Flask(__name__)

# Configure API
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if not GOOGLE_API_KEY:
    raise ValueError("No API key found. Please set GOOGLE_API_KEY in .env")

genai.configure(api_key=GOOGLE_API_KEY)

def parse_response(text):
    """Improved parsing with better error handling"""
    if not text:
        return "<p>No response generated.</p>"
    
    html_output = ""
    in_list = False
    
    for line in text.split('\n'):
        stripped = line.strip()
        if not stripped:
            continue
            
        # Handle headers
        if stripped.startswith("**") and stripped.endswith("**"):
            if in_list:
                html_output += "</ul>"
                in_list = False
            html_output += f"<h3>{stripped[2:-2]}</h3>"
        # Handle lists
        elif stripped.startswith("* "):
            if not in_list:
                html_output += "<ul>"
                in_list = True
            html_output += f"<li>{stripped[2:]}</li>"
        else:
            if in_list:
                html_output += "</ul>"
                in_list = False
            html_output += f"<p>{stripped}</p>"
    
    if in_list:
        html_output += "</ul>"
        
    return html_output

def chat_with_bot(prompt):
    try:
        # Initialize with the experimental flash model
        model = genai.GenerativeModel('gemini-2.0-flash-thinking-exp-1219')
        
        safety_settings = {
            HarmCategory.HARM_CATEGORY_HARASSMENT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_HATE_SPEECH: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_SEXUALLY_EXPLICIT: HarmBlockThreshold.BLOCK_NONE,
            HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT: HarmBlockThreshold.BLOCK_NONE
        }
        
        # Generation config optimized for flash model
        generation_config = {
            "temperature": 0.7,
            "top_p": 0.9,
            "top_k": 40,
            "max_output_tokens": 2048
        }
        
        response = model.generate_content(
            prompt,
            generation_config=generation_config,
            safety_settings=safety_settings
        )
        
        if not response.text:
            return "<p>Error: Empty response from API</p>"
            
        return parse_response(response.text)
        
    except Exception as e:
        error_msg = f"<p>Error: {str(e)}</p>"
        if hasattr(e, 'response'):
            error_msg += f"<p>API Response: {e.response.text}</p>"
        return error_msg

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/chat', methods=['POST'])
def chat():
    try:
        data = request.get_json()
        if not data or 'prompt' not in data:
            return Response("<p>Error: Invalid request format</p>", status=400)
            
        response_html = chat_with_bot(data['prompt'])
        return Response(response_html, content_type='text/html')
        
    except Exception as e:
        return Response(f"<p>Server Error: {str(e)}</p>", status=500)

if __name__ == "__main__":
    app.run(debug=True)