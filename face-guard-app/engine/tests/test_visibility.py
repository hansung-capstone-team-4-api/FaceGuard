import cv2
import numpy as np

from faceguard_engine import imaging, visibility


def test_visible_noise_is_scaled_to_the_limit():
    rng = np.random.default_rng(0)
    y, x = np.mgrid[0:600, 0:800]
    img = np.clip(np.stack([90 + x / 8, 110 + y / 10, 120 + 0 * x], -1) + rng.normal(0, 6, (600, 800, 3)), 0, 255).astype(np.uint8)
    box = [300.0, 200.0, 200.0, 200.0]
    post = imaging.decode(imaging.post_jpeg_bytes(img, 1440, 85))
    assert visibility.p_detect(visibility.view(post, box), visibility.view(post, box)) < 0.51
    blotches = cv2.resize(rng.normal(0, 30, (12, 16)).astype(np.float32), (800, 600), interpolation=cv2.INTER_CUBIC)
    s, p = visibility.fit_scale(img, blotches, post, box, 1440, 85, 0.75)
    assert 0 < s < 1 and p <= 0.75
    assert visibility.fit_scale(img, np.zeros((600, 800), np.float32), post, box, 1440, 85, 0.75)[0] == 1.0
