from flask import Flask, render_template, request
import os
from predecir import predict_image

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/", methods=["GET", "POST"])
def home():
    if request.method == "POST":
        file = request.files["file"]
        if file:
            filepath = os.path.join(UPLOAD_FOLDER, file.filename)
            file.save(filepath)

            label, confidence = predict_image(filepath)

            return render_template(
                "resultado.html",
                image=filepath,
                label=label,
                confidence=round(confidence, 2)
            )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)