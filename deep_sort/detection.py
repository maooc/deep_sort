import numpy as np


class Detection:
    def __init__(self, tlwh, confidence, feature, class_id=0, class_name=None):
        self.tlwh = np.asarray(tlwh, dtype=np.float64)
        self.confidence = float(confidence)
        self.feature = np.asarray(feature, dtype=np.float32) if feature is not None else None
        self.class_id = int(class_id)
        self.class_name = class_name

    def to_tlbr(self):
        ret = self.tlwh.copy()
        ret[2:] += ret[:2]
        return ret

    def to_xyah(self):
        ret = self.tlwh.copy()
        ret[:2] += ret[2:] / 2
        ret[2] /= ret[3]
        return ret

    def to_xyxy(self):
        ret = self.to_tlbr()
        return ret
