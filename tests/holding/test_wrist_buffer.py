from types import SimpleNamespace

from probabilistic_voxel_sg.holding.wrist_buffer import WristRGBDBuffer


def _message(stamp_ns):
    return SimpleNamespace(header=SimpleNamespace(
        stamp=SimpleNamespace(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)
    ))


def test_buffer_selects_nearest_in_time_not_latest_arrival():
    buffer = WristRGBDBuffer()
    buffer.add(_message(100), _message(100))
    buffer.add(_message(900), _message(900))

    assert buffer.nearest(180, max_age_ns=100).stamp_ns == 100
    assert buffer.nearest(500, max_age_ns=100) is None
