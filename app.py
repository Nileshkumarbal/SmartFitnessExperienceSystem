from flask import Flask, render_template, request, jsonify, redirect, url_for
import pickle
import numpy as np
import random
import warnings
warnings.filterwarnings("ignore", message="X does not have valid feature names")


app = Flask(__name__)

# -------------------------------
# Load model, scaler, and encoders
# -------------------------------
scaler = pickle.load(open("Models/scaler.pkl", 'rb'))
model = pickle.load(open("Models/model.pkl", 'rb'))
input_label_encoders = pickle.load(open("Models/input_label_encoders.pkl", 'rb'))
output_label_encoders = pickle.load(open("Models/output_label_encoders.pkl", 'rb'))

output_cols = ['Exercises', 'Equipment', 'Diet', 'Recommendation']


# -------------------------------
# Safe encoding helper
# -------------------------------
def safe_encode(encoder, value, col_name):
    if value not in encoder.classes_:
        raise ValueError(
            f"❌ Value '{value}' not found for '{col_name}'. "
            f"Allowed values: {list(encoder.classes_)}"
        )
    return encoder.transform([value])[0]


# -------------------------------
# Recommendation function
# -------------------------------
def Recommendations(sex, age, height, weight, hypertension, diabetes, bmi, level, fitness_goal, fitness_type):
    sex_encoded = safe_encode(input_label_encoders['Sex'], sex, 'Sex')
    hypertension_encoded = safe_encode(input_label_encoders['Hypertension'], hypertension, 'Hypertension')
    diabetes_encoded = safe_encode(input_label_encoders['Diabetes'], diabetes, 'Diabetes')
    level_encoded = safe_encode(input_label_encoders['Level'], level, 'Level')
    goal_encoded = safe_encode(input_label_encoders['Fitness Goal'], fitness_goal, 'Fitness Goal')
    type_encoded = safe_encode(input_label_encoders['Fitness Type'], fitness_type, 'Fitness Type')

    features = np.array([[sex_encoded, age, height, weight, hypertension_encoded,
                          diabetes_encoded, bmi, level_encoded, goal_encoded, type_encoded]])

    scaled_features = scaler.transform(features)
    encoded_preds = model.predict(scaled_features)[0]

    decoded_preds = {
        col: output_label_encoders[col].inverse_transform([encoded_preds[i]])[0]
        for i, col in enumerate(output_cols)
    }

    return decoded_preds


# -------------------------------
# Routes
# -------------------------------
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/recommend')
def recommend():
    return render_template('recommend.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Extract form data
        sex = request.form['Sex']
        age = float(request.form['Age'])
        height = float(request.form['Height'])
        weight = float(request.form['Weight'])
        bmi = float(request.form['BMI'])
        hypertension = request.form['Hypertension']
        diabetes = request.form['Diabetes']
        level = request.form['Fitness Level']
        fitness_goal = request.form['Fitness Goal']
        fitness_type = request.form['Fitness Type']

        # Get predictions
        recommendations = Recommendations(
            sex, age, height, weight,
            hypertension, diabetes, bmi,
            level, fitness_goal, fitness_type
        )

        # ✅ Return as JSON (for JavaScript fetch to handle)
        return jsonify({
            "success": True,
            "recommendations": recommendations
        })

    except Exception as e:
        print("ERROR:", e)
        return jsonify({
            "success": False,
            "error": str(e)
        }), 500

# -------------------------------
# Chatbot (optional)
# -------------------------------
responses = {
    "hello": [
        "Hello! 👋 How can I assist you today?",
        "Hi there! 🙋‍♂️ Welcome to FitBot. How can I help?",
        "Hey! 😊 Ready to improve your fitness?",
        "Hi! 🎯 Need help choosing your fitness plan?"
    ],
    "how are you": [
        "I'm just a bot 🤖, but I'm always here to help! 💪",
        "Feeling great! 😎 Ready to guide your next workout! 🚀"
    ],
    "bye": [
        "Goodbye! 👋 Stay fit and healthy! 🌟",
        "See you soon! 💪 Keep working toward your goals!"
    ],
    "motivation": [
        "🔥 Failures are just stepping stones! Keep working towards your goals. 🚶‍♂️🚀",
        "🎯 Success comes from perseverance and learning. You’ve got this! 🙌"
    ],
    "how to use": [
        "You have to input the required health data and the system will give you a personalized solution."
    ],
    "default": [
        "🤔 I'm not sure I understand. Could you please rephrase?",
        "❓ Can you provide more details? I'd love to help!"
    ]
}


def get_response(user_input):
    user_input = user_input.lower().strip()

    for key, replies in responses.items():
        if key == "default":
            continue

        # Better matching: full key OR any word in key
        if key in user_input or any(word in user_input for word in key.split()):
            return random.choice(replies)

    return random.choice(responses["default"])


@app.route('/chat')
def chat_page():
    return render_template('chat.html')


@app.route('/chatbot', methods=['POST'])
def chatbot_api():
    data = request.get_json()

    if not data or 'message' not in data:
        return jsonify({"response": "Please enter a message."})

    return jsonify({"response": get_response(data['message'])})


# -------------------------------
# Run app
# -------------------------------
if __name__ == '__main__':
    app.run(debug=True)
