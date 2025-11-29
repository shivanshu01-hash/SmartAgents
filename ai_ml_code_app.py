# full_ml_code_generator.py
import os
import gradio as gr
import litellm
from smolagents import CodeAgent, DuckDuckGoSearchTool, LiteLLMModel
import google.generativeai as genai

# -------------------------------
# Step 1: Enable debugging (optional)
# -------------------------------
litellm._turn_on_debug()

# -------------------------------
# Step 2: Set Google Gemini API Key
# -------------------------------
os.environ["GOOGLE_API_KEY"] = "YOUR_GOOGLE_API_KEY"  # <-- Replace with your key
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))

# -------------------------------
# Step 3: Initialize Gemini Model for SmolAgents
# -------------------------------
model = LiteLLMModel(
    model_id="gemini/gemini-2.0-flash",
    api_key=os.getenv("GOOGLE_API_KEY")
)

# -------------------------------
# Step 4: Define the ML Code Generation Agent
# -------------------------------
ml_code_agent = CodeAgent(
    tools=[DuckDuckGoSearchTool()],  # Optional: AI search tool
    additional_authorized_imports=['pandas', 'numpy', 'sklearn', 'json'],
    model=model
)

# -------------------------------
# Step 5: Function to Generate ML Code Step-by-Step
# -------------------------------
def generate_ml_code(prompt):
    full_prompt = f"""
    Create a step-by-step plan to write Python code for {prompt}.
    Then write complete, runnable Python code with proper imports and comments.
    Use scikit-learn (sklearn) where appropriate.
    Include data loading, preprocessing, model training, evaluation, and prediction steps if applicable.
    """
    try:
        response = ml_code_agent.run(full_prompt)
        return response
    except Exception as e:
        return f"Error: {str(e)}"

# -------------------------------
# Step 6: Gradio UI using Blocks
# -------------------------------
with gr.Blocks(title="ML Code Generator (Gemini 2.0 Flash)") as demo:
    gr.Markdown("### Enter a Machine Learning task, and AI will generate Python code using scikit-learn.")
    
    with gr.Row():
        input_text = gr.Textbox(label="ML Task", placeholder="Example: Predict house prices", lines=1)
        output_text = gr.Textbox(label="Generated Python Code", lines=25)
    
    generate_btn = gr.Button("Generate Code")
    generate_btn.click(fn=generate_ml_code, inputs=input_text, outputs=output_text)

# -------------------------------
# Step 7: Launch the Gradio App
# -------------------------------
demo.launch()
