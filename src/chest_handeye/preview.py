"""One bounded preview producer shared by all HTTP clients; raw captures stay unchanged."""
import collections
import threading
import time

import cv2


class PreviewCache:
    def __init__(self, frame, annotate, source_age, fps=15., quality=80):
        self.frame, self.annotate, self.source_age = frame, annotate, source_age
        self.period, self.quality = 1. / fps, quality
        self.condition = threading.Condition()
        self.stopped = threading.Event()
        self.latest, self.error, self.sequence = None, '等待预览图像', 0
        self.produced = collections.deque(maxlen=60)
        self.thread = threading.Thread(target=self.run, name='camera_preview', daemon=True)
        self.thread.start()

    def run(self):
        previous_stamp = None
        while not self.stopped.is_set():
            started = time.monotonic()
            try:
                frame, _, stamp = self.frame()
                if stamp != previous_stamp:
                    marked = self.annotate(frame)
                    detected = time.monotonic()
                    ok, jpeg = cv2.imencode('.jpg', marked, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
                    if not ok:
                        raise ValueError('预览图像编码失败')
                    finished = time.monotonic()
                    with self.condition:
                        self.sequence += 1
                        self.produced.append(finished)
                        fps = ((len(self.produced) - 1) / (self.produced[-1] - self.produced[0])
                               if len(self.produced) > 1 else 0.)
                        self.latest = {'jpeg': jpeg.tobytes(), 'stamp': stamp, 'sequence': self.sequence,
                                       'created': finished, 'fps': fps,
                                       'detect_ms': (detected - started) * 1000,
                                       'encode_ms': (finished - detected) * 1000}
                        self.error = None
                        self.condition.notify_all()
                    previous_stamp = stamp
            except Exception as error:
                with self.condition:
                    self.error = str(error)
                    self.latest = None
                    self.condition.notify_all()
                previous_stamp = None
            self.stopped.wait(max(.001, self.period - (time.monotonic() - started)))

    def get(self, timeout=.5):
        deadline = time.monotonic() + timeout
        with self.condition:
            while self.latest is None and time.monotonic() < deadline and not self.stopped.is_set():
                self.condition.wait(max(0., deadline - time.monotonic()))
            item = self.latest
            error = self.error
        if item is None:
            raise ValueError(error or '等待预览图像')
        age = self.source_age(item['stamp'])
        if time.monotonic() - item['created'] > .5 or not -.05 <= age < .5:
            raise ValueError('胸部相机预览已过期')
        return item['jpeg'], {
            'X-Frame-Sequence': str(item['sequence']), 'X-Frame-Stamp': '%.9f' % item['stamp'],
            'X-Frame-Age-Ms': '%.2f' % (age * 1000), 'X-Preview-FPS': '%.2f' % item['fps'],
            'X-Preview-Detect-Ms': '%.2f' % item['detect_ms'],
            'X-Preview-Encode-Ms': '%.2f' % item['encode_ms']}

    def close(self):
        self.stopped.set()
        with self.condition:
            self.condition.notify_all()
        self.thread.join(timeout=2)
