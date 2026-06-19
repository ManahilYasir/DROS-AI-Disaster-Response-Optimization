import joblib

NOISE_LABEL = 0

PRIORITY_MAP = {
    "Medical":    (0.90, "HIGH"),
    "Fire":       (0.90, "HIGH"),
    "Earthquake": (0.85, "HIGH"),
    "Rescue":     (0.75, "MEDIUM"),
    "Flood":      (0.70, "MEDIUM"),
}

class DisasterNLP:
    def __init__(self):
        self.model_path = 'disaster_model.pkl'
        self.model = None
        try:
            model = joblib.load(self.model_path)
            if hasattr(model, 'classes_') and NOISE_LABEL not in model.classes_:
                print(f"[NLP] Warning: model classes {model.classes_} do not include NOISE_LABEL={NOISE_LABEL}. Falling back to keyword-only mode.")
            else:
                self.model = model
                print("[NLP] Binary noise-filter model loaded successfully.")
        except Exception as e:
            print(f"[NLP] Model load failed: {e}. Falling back to keyword-only mode.")

        self.type_map = {
            "Fire":       ["fire", "ablaze", "burn", "flame", "smoke", "arson", "explosion"],
            "Medical":    ["hurt", "blood", "medical", "injured", "shooting", "shot", "pain", "doctor", "casualty", "ambulance"],
            "Rescue":     ["trapped", "collapse", "debris", "stuck", "help", "rescue", "missing"],
            "Flood":      ["water", "flood", "rain", "drown", "submerged", "river"],
            "Earthquake": ["quake", "shake", "tremor", "seismic", "earthquake"],
        }

    def analyze(self, text):
        text_l = text.lower()
        all_keywords = [k for v in self.type_map.values() for k in v]
        has_keywords = any(k in text_l for k in all_keywords)

        if self.model:
            prediction = self.model.predict([text_l])[0]
            if prediction == NOISE_LABEL and not has_keywords:
                return "Noise", 0.1, "LOW"
        elif not has_keywords:
            return "Noise", 0.1, "LOW"

        scores = {category: sum(1 for k in k_list if k in text_l) for category, k_list in self.type_map.items()}
        top_score = max(scores.values())
        if top_score == 0:
            return "Noise", 0.1, "LOW"

        priority_order = ["Medical", "Fire", "Rescue", "Earthquake", "Flood"]
        tied = [cat for cat, score in scores.items() if score == top_score]
        is_ambiguous = len(tied) > 1
        best_type = next((t for t in priority_order if t in tied), tied[0])

        priority, label = PRIORITY_MAP.get(best_type, (0.70, "MEDIUM"))
        if is_ambiguous:
            label = label + "*"
        return best_type, priority, label
