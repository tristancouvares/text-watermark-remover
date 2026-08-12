from watermark_remover.benchmark import BenchmarkCase, run_benchmark
from watermark_remover.config import RemoverConfig
from watermark_remover.detectors import DetectionResult


class StableDetector:
    name = "stable-test"

    def detect(self, text: str, *, prompt: str | None = None) -> DetectionResult:
        score = 5.0 if "original" in text.lower() else 1.0
        return DetectionResult(
            score=score,
            threshold=4.0,
            is_watermarked=score > 4.0,
            scheme=self.name,
        )


def test_benchmark_records_all_arms_seeds_and_metrics():
    report = run_benchmark(
        cases=[
            BenchmarkCase(
                case_id="one",
                text="Original sentence. Another original statement.",
                prompt="Write two short statements.",
            )
        ],
        detector=StableDetector(),
        base_config=RemoverConfig(
            dry_run=True,
            target_accepted_steps=1,
            max_proposals=3,
        ),
        strategies=["paper", "paraphrase", "backtranslation", "structural"],
        seeds=[0, 1],
    )
    assert report["record_count"] == 8
    assert set(report["summary"]) == {
        "paper",
        "paraphrase",
        "backtranslation",
        "structural",
    }
    for record in report["records"]:
        assert "before_score" in record
        assert "after_score" in record
        assert "quality" in record
        assert "latency_seconds" in record
        assert "estimated_cost_usd" in record
