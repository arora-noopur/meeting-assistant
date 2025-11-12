🎙️ AI-Powered Meeting Summarizer
=================================

This is a simple web application that transcribes an audio file (like a meeting recording) and then uses a Large Language Model (Llama 3) to generate a summary and list the key points.

The app uses a Gradio interface for easy file uploads.

Features
--------

*   **Simple Web UI:** Easy-to-use Gradio interface for uploading audio files.
    
*   **Local Transcription:** Uses openai/whisper-base.en via the transformers pipeline to run speech-to-text _locally_ on your machine.
    
*   **Powerful Summarization:** Uses the remote meta-llama/Llama-3-8B-Instruct model via the Hugging Face API (using ChatHuggingFace) to generate high-quality summaries.
    
*   **Lightweight:** Because the large language model is run remotely, this app does not require a powerful local GPU to run.
    

How It Works
------------

This application uses a two-stage process:

1.  **Local Transcription:** When you upload an audio file, it is processed locally by the **Whisper** model. This transcription happens on your own computer.
    
2.  **Remote Summarization:** The transcribed text is then sent to the **Hugging Face API** along with a system prompt. The remote **Llama 3** model generates the summary, which is then sent back and displayed in the web UI.
    

Setup & Installation
--------------------

### 1\. Get the Code

Clone this repository or download the ai\_summarizer\_app.py file.

### 2\. Create a Virtual Environment

It's highly recommended to run this in a Python virtual environment.

`   python3 -m venv .venv  source .venv/bin/activate   `

### 3\. Install Dependencies

Install the dependencies using the provided requirements.txt file:

`   pip install -r requirements.txt   `

### 4\. Set Your Hugging Face API Token

This app **requires** a Hugging Face API token to use the remote Llama 3 model.

1.  https://huggingface.co/settings/tokens
    
2.  https://huggingface.co/meta-llama/Llama-3-8B-Instruct
    
3.  export HUGGINGFACEHUB\_API\_TOKEN='hf\_YOUR\_TOKEN\_GOES\_HERE'
    

How to Run
----------

1.  Make sure your virtual environment is activated (source .venv/bin/activate).
    
2.  Make sure your API token is set (from the step above).
    
3.  python ai\_summarizer\_app.py
    
4.  The app will print Running on local URL: http://0.0.0.0:7860.
    
5.  Open your web browser and go to [**http://localhost:7860**](https://www.google.com/search?q=http://localhost:7860).
    

How to Use
----------

1.  Open [http://localhost:7860](https://www.google.com/search?q=http://localhost:7860) in your browser.
    
2.  Drag and drop your audio file (e.g., .mp3, .wav, .m4a) into the "Upload Your Meeting Audio" box.
    
3.  Wait for the transcription and summarization to complete. This may take a moment, especially for long files.
    
4.  The summary and key points will appear in the "Summary and Key Points" textbox.