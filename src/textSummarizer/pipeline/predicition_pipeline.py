from pathlib import Path

from transformers import AutoTokenizer
from transformers import pipeline

from src.textSummarizer.config.configuration import ConfigurationManager


class PredictionPipeline:
    def __init__(self):
        self.config = ConfigurationManager().get_model_evaluation_config()

    def predict(self, text):
        tokenizer_path = Path(self.config.tokenizer_path)
        model_path = Path(self.config.model_path)

        if not tokenizer_path.exists() or not model_path.exists():
            raise FileNotFoundError(
                "Trained model artifacts were not found. Run `python main.py` from the `textsummarizer` folder first so it can create `artifacts/model_trainer/tokenizer` and `artifacts/model_trainer/pegasus-samsum-model`."
            )

        tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_path))
        gen_kwargs = {"length_penalty": 0.8, "num_beams": 8, "max_length": 128}

        pipe = pipeline("summarization", model=str(model_path), tokenizer=tokenizer)

        output = pipe(text, **gen_kwargs)[0]["summary_text"]
        return output
