from dataclasses import asdict

from ..domain.models import AudioSegment, LinguisticResult, SpeakerAssignment, TranscriptionResult


class WeSpeakerAdapter:
    def __init__(self, speakers: int | None, options: dict) -> None:
        from diarizer import OnlineSpeakerTracker, SpeakerEmbedder

        self.embedder = SpeakerEmbedder(model_path=options["model_path"])
        self.tracker = OnlineSpeakerTracker(self.embedder, max_speakers=speakers,
                                            label_order="first-seen")

    def assign(self, segment: AudioSegment) -> SpeakerAssignment:
        import soundfile as sf

        audio, _ = sf.read(segment.audio_path, dtype="float32")
        row = self.tracker.assign(audio)
        return SpeakerAssignment(segment.segment_id, row.cluster_key, row.similarity,
                                 row.embed_ms, row.relabelled)


class TurnTakingAdapter:
    def __init__(self, model: str) -> None:
        from turn_taking.config import load_turn_config
        from turn_taking.detector import TurnTakingDetector

        self.model = model
        self.detector = TurnTakingDetector(load_turn_config())

    def analyze(self, transcription: TranscriptionResult, segment: AudioSegment,
                speaker: str | None, cached: dict | None = None):
        from turn_taking.detector import compute_turn_score, decide_turn_candidate
        from turn_taking.models import (
            AnalysisResult, ClassificationResult, TokenInfo, TurnDetectionResult, Utterance,
        )

        utterance = Utterance(segment.segment_id, speaker, speaker, segment.start_s,
                              segment.end_s, transcription.text, self.model,
                              bool(transcription.text.strip()))
        if cached is None:
            event = self.detector.detect(utterance)
        else:
            data = cached["analysis"]
            tokens = [TokenInfo(**token) for token in data["tokens"]]
            meaningful = [token for token in tokens if not token.is_punctuation_or_space]
            analysis = AnalysisResult(
                transcription.text, tokens, meaningful, meaningful[-1] if meaningful else None,
                data["has_question_mark"], data["has_terminal_punctuation"], 0.0,
            )
            classification = ClassificationResult(**cached["classification"])
            score = compute_turn_score(classification.features, self.detector.config)
            event = TurnDetectionResult(
                utterance, analysis, classification, score,
                decide_turn_candidate(score, classification, utterance.is_valid, self.detector.config),
            )
        if segment.reason == "max_duration":
            event.is_turn_candidate = False
        linguistic = LinguisticResult(segment.segment_id, event.classification.features,
                                     [asdict(token) for token in event.analysis.tokens],
                                     event.score, event.is_turn_candidate)
        return linguistic, event
