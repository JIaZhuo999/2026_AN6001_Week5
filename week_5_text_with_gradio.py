from pathlib import Path

import gradio as gr
import joblib


def main():
    app_dir = Path(__file__).resolve().parent
    cv = joblib.load(app_dir / "cv.pkl")
    model = joblib.load(app_dir / "model.pkl")

    def predict(headline):
        return model.predict(cv.transform([headline]))[0]

    demo = gr.Interface(fn=predict, inputs="text", outputs="text")
    demo.launch(server_name="127.0.0.1", share=False, inbrowser=True)


if __name__ == "__main__":
    main()
