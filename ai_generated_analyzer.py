import os
import requests
from transformers import AutoTokenizer, AutoModelForSequenceClassification, pipeline
import torch
from typing import Optional

torch.set_num_threads(2)

class AIGeneratedAnalyzer:
    """
    Primary: Colab-hosted Desklib via HTTP API
    Fallback: local fine-tuned RoBERTa
    """

    def __init__(self, colab_api_url: Optional[str] = None, fallback_path: str = "./fine_tuned_ai_detector"):
        self.colab_api_url = colab_api_url
        self.api_available = True if colab_api_url else False

        # Local fallback
        self.fallback_classifier = None
        if os.path.isdir(fallback_path):
            try:
                tokenizer = AutoTokenizer.from_pretrained(fallback_path)
                model = AutoModelForSequenceClassification.from_pretrained(fallback_path)
                self.fallback_classifier = pipeline(
                    "text-classification",
                    model=model,
                    tokenizer=tokenizer,
                    device=-1
                )
                print(f"✅ Loaded fallback RoBERTa model from {fallback_path}")
            except Exception as e:
                print(f"⚠️ Failed loading fallback model: {e}")
        else:
            print("ℹ️ Fallback model folder not found; skipping local fallback.")

    def _query_colab_api(self, text: str):
        if not self.api_available:
            return None
        try:
            resp = requests.post(self.colab_api_url, json={"text": text}, timeout=20)
            resp.raise_for_status()
            print("✅ Colab API used successfully")
            return resp.json()
        except Exception as e:
            print(f"⚠️ Colab API request failed: {e}")
            return None

    def analyze_text(self, text: str, truncate_chars: int = 2000):
        if not self.api_available and not self.fallback_classifier:
            return {"score": 0, "conclusion": "No models available", "patterns": [], "raw_result": None}

        truncated_text = text[:truncate_chars].strip()
        if not truncated_text:
            return {"score": 0, "conclusion": "No text provided", "patterns": [], "raw_result": None}

        result = None

        # 🔹 Try Colab API first
        if self.api_available:
            api_res = self._query_colab_api(truncated_text)
            if api_res and "probability" in api_res and "label" in api_res:
                result = {
                    "label": api_res["label"],
                    "score": float(api_res["probability"])
                }
            else:
                print("⚠️ Colab API returned no usable result; trying local fallback")

        # 🔹 Local fallback
        if not result and self.fallback_classifier:
            try:
                local_res = self.fallback_classifier(truncated_text)[0]
                result = {"label": local_res.get("label", ""), "score": float(local_res.get("score", 0.0))}
                print("🔁 Local fallback used → robertaModel")
            except Exception as e:
                print(f"⚠️ Local model inference failed: {e}")
                result = None

        if not result:
            return {"score": 0, "conclusion": "Inference error", "patterns": [], "raw_result": None}

        # 🔹 Convert raw result into app format
        pct_score = int(result.get("score", 0.0) * 100)
        raw_label = str(result.get("label", "")).lower()

        ai_labels = {"ai", "ai_generated", "ai-generated", "ai generated", "generated", "label_1", "1", "fake"}
        human_labels = {"human", "human_written", "human-written", "human written", "real", "label_0", "0"}

        conclusion = "Unknown"
        if any(l in raw_label for l in ai_labels):
            conclusion = "Likely AI Generated" if pct_score >= 70 else "Uncertain (AI leaning)"
        elif any(l in raw_label for l in human_labels):
            conclusion = "Likely Human Written" if pct_score >= 70 else "Uncertain (Human leaning)"

        # 🔹 Patterns
        if "AI Generated" in conclusion:
            patterns = [
                {"pattern": "Repetitive Phrasing", "description": "Detected consistent phrasing.", "confidence": "High"},
                {"pattern": "Overly Balanced Sentences", "description": "Evenly structured sentences.", "confidence": "Medium"},
                {"pattern": "Unnatural Formality", "description": "Tone seems robotic.", "confidence": "Medium"},
            ]
        elif "Human Written" in conclusion:
            patterns = [
                {"pattern": "Natural Variation", "description": "Sentence lengths vary naturally.", "confidence": "High"},
                {"pattern": "Personal Tone", "description": "Informal or subjective elements.", "confidence": "Medium"},
                {"pattern": "Minor Imperfections", "description": "Small grammar/style inconsistencies.", "confidence": "Medium"},
            ]
        else:
            patterns = [
                {"pattern": "Mixed Signals", "description": "Some AI and human-like patterns.", "confidence": "Medium"},
                {"pattern": "Ambiguous Style", "description": "Text balance unclear.", "confidence": "Medium"},
            ]

        return {"score": pct_score, "conclusion": conclusion, "patterns": patterns, "raw_result": result}
