from flask import Flask, jsonify
import json
import os
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# Home route
@app.route("/")
def home():
    return "Backend running!"

# Data route
@app.route("/data")
def get_data():
    try:
        # Always get path relative to this file (SAFER than hardcoding)
        base_dir = os.path.dirname(os.path.abspath(__file__))
        file_path = os.path.join(base_dir, "output.json")

        print("\n--- DEBUG INFO ---")
        print("FILE PATH:", file_path)
        print("EXISTS:", os.path.exists(file_path))

        # If file doesn't exist, return error instead of crashing
        if not os.path.exists(file_path):
            return jsonify({"error": "output.json not found"}), 404

        with open(file_path, "r") as f:
            data = json.load(f)

        print("DATA SENT:", data)

        return jsonify(data)

    except Exception as e:
        print("ERROR:", str(e))
        return jsonify({"error": str(e)}), 500

# Run server
if __name__ == "__main__":
    print("Starting Flask server...")
    app.run(debug=True)