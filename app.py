
import os
import subprocess
import tempfile
from subprocess import TimeoutExpired
from flask import Flask, request, jsonify
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

app = Flask(__name__)

# --- Model Loading ---
# CodeBERT model for /analyze_code
model_name_codebert = "microsoft/codebert-base"
# This block will attempt to load the model on application startup.
# In a production environment, you might use a more robust loading strategy
# or pre-load models into memory.
model_codebert = None
tokenizer_codebert = None
try:
    model_codebert = AutoModelForSequenceClassification.from_pretrained(model_name_codebert)
    tokenizer_codebert = AutoTokenizer.from_pretrained(model_name_codebert)
    print(f"[App Startup] Loaded CodeBERT model: {model_name_codebert}")
except Exception as e:
    print(f"[App Startup] Error loading CodeBERT model: {e}")

# --- Flask Routes ---

@app.route('/')
def hello_world():
    return jsonify(message='Hello, world! Flask backend is running.')

@app.route('/analyze_code', methods=['POST'])
def analyze_code():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    code_snippet = data.get('code', '')
    language = data.get('language', 'python')

    if not code_snippet:
        return jsonify({"error": "'code' field is required"}), 400

    analysis_results = {
        "code": code_snippet,
        "language": language,
        "status": "Analysis functionality not yet fully implemented",
        "detected_issues": [],
        "suggestions": []
    }

    if model_codebert and tokenizer_codebert:
        try:
            inputs = tokenizer_codebert(code_snippet, return_tensors="pt", max_length=512, truncation=True)
            with torch.no_grad():
                outputs = model_codebert(**inputs)
            logits = outputs.logits

            analysis_results["model_status"] = "CodeBERT inference performed"
            analysis_results["input_ids_shape"] = list(inputs['input_ids'].shape)
            analysis_results["model_output_logits_shape"] = list(logits.shape)
            analysis_results["raw_logits"] = logits.squeeze().tolist()

        except Exception as e:
            analysis_results["model_status"] = f"Error during CodeBERT inference: {e}"
    else:
        analysis_results["model_status"] = "CodeBERT model not loaded successfully (check startup logs)"

    return jsonify(analysis_results)

@app.route('/ask_question', methods=['POST'])
def ask_question():
    return jsonify({
        'question_id': 'q_001',
        'question_text': 'Is this function intended for internal use or exposed to external APIs?',
        'options': ['Internal', 'External']
    })

@app.route('/answer_question', methods=['POST'])
def answer_question():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    question_id = data.get('question_id', '')
    user_answer = data.get('user_answer', '')

    if not question_id or not user_answer:
        return jsonify({"error": "'question_id' and 'user_answer' fields are required"}), 400

    return jsonify({
        'status': 'answer_received',
        'question_id': question_id,
        'user_answer': user_answer
    })

@app.route('/execute_code', methods=['POST'])
def execute_code():
    if not request.is_json:
        return jsonify({"error": "Request must be JSON"}), 400

    data = request.get_json()
    code_snippet = data.get('code', '')
    input_data = data.get('input', '')

    if not code_snippet:
        return jsonify({"error": "'code' field is required"}), 400

    execution_results = {
        "status": "error",
        "output": "",
        "error": "",
        "exit_code": -1
    }

    temp_file_path = None
    try:
        # Create a temporary Python file
        with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.py') as temp_file:
            temp_file.write(code_snippet)
            temp_file_path = temp_file.name

        process = subprocess.run(
            ['python', temp_file_path],
            input=input_data.encode('utf-8'), # Input needs to be bytes for subprocess
            capture_output=True,
            timeout=5  # 5-second timeout for execution
        )

        execution_results["output"] = process.stdout.decode('utf-8')
        execution_results["exit_code"] = process.returncode

        if process.returncode != 0:
            execution_results["status"] = "error"
            execution_results["error"] = process.stderr.decode('utf-8')
        else:
            execution_results["status"] = "success"

    except TimeoutExpired as e:
        execution_results["status"] = "timeout"
        execution_results["output"] = e.stdout.decode('utf-8').strip() if e.stdout else ""
        execution_results["error"] = f"Execution timed out after 5 seconds.
{e.stderr.decode('utf-8').strip() if e.stderr else ''}"
    except subprocess.CalledProcessError as e:
        execution_results["status"] = "error"
        execution_results["output"] = e.stdout.decode('utf-8').strip() if e.stdout else ""
        execution_results["error"] = f"Execution failed with error:
{e.stderr.decode('utf-8').strip() if e.stderr else ''}"
    except Exception as e:
        execution_results["status"] = "error"
        execution_results["error"] = f"An unexpected error occurred: {str(e)}"
    finally:
        if temp_file_path and os.path.exists(temp_file_path):
            os.remove(temp_file_path)

    return jsonify(execution_results)


# This is typically needed for PythonAnywhere's WSGI setup
# It should be at the very end of app.py
if __name__ == '__main__':
    app.run(debug=True)
