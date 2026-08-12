import math

import pytest

from watermark_remover.detectors import (
    DetectionResult,
    ExpDetectorAdapter,
    KGWDetectorAdapter,
    UnigramDetectorAdapter,
)


class IntegerTokenizer:
    vocab_size = 16

    def encode(self, text: str, *, add_special_tokens: bool = False):
        return [int(value) for value in text.split()]


def test_unigram_reference_math_is_deterministic_and_finite():
    pytest.importorskip("numpy")
    detector = UnigramDetectorAdapter(
        tokenizer=IntegerTokenizer(),
        gamma=0.5,
        hash_key=0,
        threshold=0.0,
    )
    first = detector.detect("0 1 2 3 4 5 6 7")
    second = detector.detect("0 1 2 3 4 5 6 7")
    assert first == second
    assert math.isfinite(first.score)
    assert first.scheme == "unigram"
    assert first.is_watermarked == (first.score > 0.0)
    assert first.p_value is not None and 0 <= first.p_value <= 1
    assert first.score == pytest.approx(0.0)


def test_real_detector_rejects_token_outside_vocabulary():
    pytest.importorskip("numpy")
    detector = UnigramDetectorAdapter(tokenizer=IntegerTokenizer())
    with pytest.raises(ValueError, match="outside"):
        detector.detect("20")


def test_injected_backend_remains_supported():
    detector = KGWDetectorAdapter(
        score_fn=lambda text: DetectionResult(
            score=5.0,
            threshold=4.0,
            is_watermarked=True,
        )
    )
    result = detector.detect("anything")
    assert result.scheme == "kgw"
    assert result.is_watermarked


@pytest.mark.parametrize("detector_cls,kwargs", [
    (KGWDetectorAdapter, {"prefix_length": 1}),
    (ExpDetectorAdapter, {"prefix_length": 1}),
])
def test_torch_reference_detector_is_deterministic(detector_cls, kwargs):
    pytest.importorskip("torch")
    detector = detector_cls(tokenizer=IntegerTokenizer(), **kwargs)
    first = detector.detect("0 1 2 3 4 5 6 7")
    second = detector.detect("0 1 2 3 4 5 6 7")
    assert first == second
    assert math.isfinite(first.score)
    expected = {
        "kgw": -1.889822365046136,
        "exp": 0.5599859031692282,
    }
    assert first.score == pytest.approx(expected[detector.name])
