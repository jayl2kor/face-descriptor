from fdsdk import Detector, RESET
from fdsdk.fixtures import board


def test_crowd_switch_and_cut():
    small, _ = board(side=76)
    large, _ = board()
    with Detector("adaptive") as detector:
        first = detector.detect(small, 0)
        assert first.count == 10 and first.times.calls == 2
        second = detector.detect(small, 33333)
        assert second.times.model_width == 480 and second.times.calls == 1
        assert second.count == 10 and second.available == 10
        assert detector.memory < 4_000_000
        after = detector.detect(large, 1_000_000)
        assert after.flags & RESET and after.times.model_width == 320
        assert after.count == 10
