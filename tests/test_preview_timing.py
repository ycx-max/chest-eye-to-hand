import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from chest_handeye.preview import PreviewCache
from chest_handeye.workflow import Workflow
from chest_handeye.gripper import checked_request
from chest_handeye.robot import Robot


def test_preview_is_shared_and_same_source_frame_is_encoded_once():
    stamp = time.monotonic()
    calls = []
    def annotate(image):
        calls.append(True)
        return image
    cache = PreviewCache(lambda: (np.zeros((20, 20, 3), np.uint8), {}, stamp),
                         annotate, lambda stamp: 0., fps=15.)
    try:
        first, metadata = cache.get()
        responses = []
        threads = [threading.Thread(target=lambda: responses.extend(cache.get() for _ in range(10))) for _ in range(2)]
        for t in threads: t.start()
        for t in threads: t.join()
        assert len(responses) == 20 and len(calls) == 1
        assert all(jpeg == first and headers['X-Frame-Sequence'] == metadata['X-Frame-Sequence'] for jpeg, headers in responses)
    finally:
        cache.close()
    assert not cache.thread.is_alive()


def test_preview_rejects_stale_source_even_if_cache_was_just_encoded():
    cache = PreviewCache(lambda: (np.zeros((20, 20, 3), np.uint8), {}, 1.),
                         lambda image: image, lambda stamp: .6)
    try:
        with pytest.raises(ValueError, match='过期'):
            cache.get()
    finally:
        cache.close()


def test_preview_moves_to_newest_source_instead_of_queueing_old_frames():
    source = {'stamp': 1.}
    cache = PreviewCache(lambda: (np.zeros((20, 20, 3), np.uint8), {}, source['stamp']),
                         lambda image: image, lambda stamp: 0., fps=30.)
    try:
        cache.get()
        source['stamp'] = 100.
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            _, headers = cache.get()
            if float(headers['X-Frame-Stamp']) == 100.:
                break
            time.sleep(.01)
        assert float(headers['X-Frame-Stamp']) == 100.
        assert int(headers['X-Frame-Sequence']) == 2
    finally:
        cache.close()
