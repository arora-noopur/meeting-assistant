import torch
import os
import gradio as gr
from transformers import pipeline
from langchain_core.prompts import ChatPromptTemplate
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

# --- Environment Variable Check ---
# Get the Hugging Face API token from the environment
hf_token = os.environ.get("HUGGINGFACEHUB_API_TOKEN")
if not hf_token:
    print("=" * 80)
    print("ERROR: Environment variable HUGGINGFACEHUB_API_TOKEN is not set.")
    print("Please set it before running the script:")
    print("export HUGGINGFACEHUB_API_TOKEN='hf_YOUR_TOKEN_HERE'")
    print("=" * 80)
    # We exit here because the LLM will fail to load without the token
    exit()
else:
    print("HUGGINGFACEHUB_API_TOKEN found.")

# --- Model Definitions ---

# 1. LLM Summarizer (Remote API)
# This uses the Hugging Face API, so it's fast and doesn't need a local GPU.
model_id = "meta-llama/Meta-Llama-3-8B-Instruct"

print(f"Setting up remote LLM from Hugging Face Hub: {model_id}")

# Create the HuggingFaceEndpoint
# We must specify task="conversational" to use the correct API
# for this Llama 3 Instruct model.
llm_engine = HuggingFaceEndpoint(
    repo_id=model_id,
    task="conversational",
    max_new_tokens=700,
    temperature=0.1,
    do_sample=False,
)

# Wrap the endpoint in ChatHuggingFace
# This class automatically formats the input as a chat
# and applies the correct Llama 3 template.
llm = ChatHuggingFace(llm=llm_engine)

print("Remote LLM (ChatHuggingFace) loaded.")

# 2. Speech-to-Text (Local)
# This model is small and runs very fast on your local CPU.
# We load it *once* when the script starts.
print("Loading local Speech-to-Text model (whisper-base.en)...")
speech_pipe = pipeline(
    "automatic-speech-recognition",
    model="openai/whisper-base.en",
    chunk_length_s=30,
    device_map="auto"  # Will use GPU if available, otherwise CPU
)
print("Speech-to-Text pipeline loaded.")

#######------------- Prompt Template-------------####

# This is the prompt for the Llama 3 model.
# We define the "system" (what the AI should be) and the "user" (the input).
# We removed all the special <|eot_id|> tokens because
# the ChatHuggingFace class adds them automatically.
system_prompt = "You are a helpful assistant. List the key points with details from the provided context."
user_prompt_template = "The context is: {context}"


#######------------- Speech2text Function-------------####

def transcript_audio(audio_file):
    if audio_file is None:
        return "Please upload an audio file first."

    print(f"New job: Transcribing audio file: {audio_file}")

    # 1. Transcribe the audio file to text
    try:
        transcript_txt = speech_pipe(audio_file, batch_size=8)["text"]
        print("Transcription complete.")
        print(f"Transcript: {transcript_txt}...")  # Log snippet
    except Exception as e:
        print(f"Error during transcription: {e}")
        return f"Error during transcription: {e}"

    # 2. Prepare the chat messages for the LLM
    # This is the modern way to build a prompt for Llama 3
    messages = [
        ("system", system_prompt),
        ("user", user_prompt_template.format(context=transcript_txt))
    ]

    # 3. Send transcript to LLM for summarization
    print("Sending transcript to remote LLM API...")
    try:
        # We call .invoke() on the ChatHuggingFace object
        result = llm.invoke(messages)

        # The result is an AIMessage object, we get the text with .content
        summary = result.content

        print("Summary received from LLM.")
        return summary
    except Exception as e:
        print(f"Error during LLM summarization: {e}")
        return f"Error during summarization: {e}"


#######------------- Gradio Interface-------------####

print("Launching Gradio interface...")

# Define the Gradio UI elements
audio_input = gr.Audio(sources=["upload"], type="filepath", label="Upload Your Meeting Audio")
output_text = gr.Textbox(label="Summary and Key Points", lines=10)

# Create the Gradio interface
iface = gr.Interface(
    fn=transcript_audio,
    inputs=audio_input,
    outputs=output_text,
    title="🎙️ AI-Powered Meeting Summarizer",
    description="Upload an audio file (like a meeting recording) to transcribe it and generate a summary of the key points using Llama 3.",
    allow_flagging="never"
)

# Launch the app
iface.launch(server_name="0.0.0.0", server_port=7860)