"""
OWLv2 open-vocabulary object detection (Hugging Face transformers): turns a
text prompt into bounding boxes, which text-select passes to SAM.

torch and transformers are imported on first use.
"""

from pathlib import Path

from ...utils.logging_setup import get_logger
from ...utils.translations import _

logger = get_logger("tools.models.owlv2_detector")

MODEL_ID = "google/owlv2-base-patch16-ensemble"
MAX_BOXES = 10


class OWLv2Detector:
    """Loads OWLv2 into ``<models_dir>/owlv2`` on first use."""

    def __init__(self, models_dir):
        self.cache_dir = Path(models_dir) / "owlv2"
        self._processor = None
        self._model = None
        self._device = None

    def load(self):
        """
        ``(processor, model)``, downloading the weights on first use.

        Raises:
            RuntimeError: torch or transformers is missing, or the model doesn't load.
        """
        if self._model is not None:
            return self._processor, self._model
        try:
            import torch
            from transformers import Owlv2ForObjectDetection, Owlv2Processor
        except ImportError as e:
            raise RuntimeError(_("OWLv2 needs torch and transformers 4.35 or newer: {0}").format(e)) from e
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            self._processor = Owlv2Processor.from_pretrained(MODEL_ID, cache_dir=str(self.cache_dir))
            model = Owlv2ForObjectDetection.from_pretrained(MODEL_ID, cache_dir=str(self.cache_dir))
        except Exception as e:
            raise RuntimeError(_("Failed to load OWLv2 ({0}) into {1}: {2}").format(MODEL_ID, self.cache_dir, e)) from e
        self._model = model.to(self._device).eval()
        logger.info(f"Loaded OWLv2 on {self._device}")
        return self._processor, self._model

    def detect(self, image, prompt, threshold):
        """
        Boxes for ``prompt`` in PIL ``image``, best first: at most
        ``MAX_BOXES`` pairs of ``(score, (x0, y0, x1, y1))``, in pixels,
        clipped to the image, each scoring at least ``threshold``.
        """
        width, height = image.size
        detections = []
        for score, (x0, y0, x1, y1) in self._raw_detections(image, prompt, threshold):
            x0, x1 = max(0.0, x0), min(float(width), x1)
            y0, y1 = max(0.0, y0), min(float(height), y1)
            if x1 - x0 >= 1 and y1 - y0 >= 1:
                detections.append((float(score), (x0, y0, x1, y1)))
        detections.sort(key=lambda detection: detection[0], reverse=True)
        return detections[:MAX_BOXES]

    def _raw_detections(self, image, prompt, threshold):
        """``(score, [x0, y0, x1, y1])`` pairs from OWLv2, in the image's pixel coordinates."""
        import torch

        processor, model = self.load()
        inputs = processor(text=[[prompt]], images=image, return_tensors="pt").to(self._device)
        with torch.no_grad():
            outputs = model(**inputs)
        # OWLv2 pads the image to a square (at the bottom/right) before
        # detecting, so boxes are relative to that square. Scaling to the
        # padded size puts them in the original image's pixels.
        side = max(image.size)
        post_process = getattr(processor, "post_process_grounded_object_detection", None) or \
            processor.post_process_object_detection
        result = post_process(outputs=outputs, threshold=threshold, target_sizes=[(side, side)])[0]
        return [
            (score.item(), [float(value) for value in box.tolist()])
            for score, box in zip(result["scores"], result["boxes"])
        ]
