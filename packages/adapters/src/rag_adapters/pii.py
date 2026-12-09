"""Optional NER-based PII masking (install extra `rag-adapters[pii]` + a spaCy model)."""

from __future__ import annotations


class PresidioPiiMasker:
    def __init__(self) -> None:
        from presidio_analyzer import AnalyzerEngine
        from presidio_anonymizer import AnonymizerEngine

        self._analyzer = AnalyzerEngine()
        self._anonymizer = AnonymizerEngine()

    def mask(self, text: str) -> str:
        results = self._analyzer.analyze(text=text, language="en")
        return self._anonymizer.anonymize(text=text, analyzer_results=results).text  # type: ignore[arg-type]
