"""Second face recognizer: ArcFace (InsightFace buffalo_l, w600k_r50, ResNet-50 trained on WebFace600K).
Weights: https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip (InsightFace states the
pretrained models are for non-commercial research use). Alignment: MTCNN five landmarks -> standard 112 x 112 ArcFace
template (similarity transform), as InsightFace's norm_crop."""
import os, zipfile, urllib.request
import numpy as np
from PIL import Image

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
DST = np.array([[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]], np.float32)


def fetch(dirpath):
    p = os.path.join(dirpath, "buffalo_l", "w600k_r50.onnx")
    if not os.path.exists(p):
        os.makedirs(dirpath, exist_ok=True); z = os.path.join(dirpath, "buffalo_l.zip")
        urllib.request.urlretrieve(URL, z)
        with zipfile.ZipFile(z) as f:
            f.extract("w600k_r50.onnx", os.path.join(dirpath, "buffalo_l"))
    return p


class ArcFace:
    def __init__(self, mtcnn, model_dir, dry=False):
        self.mtcnn, self.dry = mtcnn, dry
        if dry:
            self.P = np.random.default_rng(7).standard_normal((112 * 112 * 3 // 16, 64)).astype(np.float32); return
        import onnxruntime as ort
        prov = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        self.sess = ort.InferenceSession(fetch(model_dir), providers=prov)
        self.inp = self.sess.get_inputs()[0].name

    def align(self, a8, lm):
        from skimage.transform import SimilarityTransform
        t = SimilarityTransform(); t.estimate(np.asarray(lm, np.float32), DST)
        inv = np.linalg.inv(t.params)
        coeffs = tuple(inv[:2].ravel())
        return np.asarray(Image.fromarray(a8).transform((112, 112), Image.AFFINE, coeffs, resample=Image.BILINEAR))

    def embed(self, a8):
        """Unit vector (numpy) or None if no face is found."""
        if self.dry:
            x = np.asarray(Image.fromarray(a8).resize((112, 112)), np.float32).reshape(-1)[::16] / 255
            e = x @ self.P; return e / (np.linalg.norm(e) + 1e-9)
        b, _, lms = self.mtcnn.detect(Image.fromarray(a8), landmarks=True)
        if b is None:
            return None
        crop = self.align(a8, lms[0]).astype(np.float32)
        x = ((crop - 127.5) / 127.5).transpose(2, 0, 1)[None]
        e = self.sess.run(None, {self.inp: x})[0][0]
        return e / (np.linalg.norm(e) + 1e-9)
