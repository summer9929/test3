import numpy as np

class _StreamMetrics(object):
    def __init__(self):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def update(self, gt, pred):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def get_results(self):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def to_str(self, metrics):
        """ Overridden by subclasses """
        raise NotImplementedError()

    def reset(self):
        """ Overridden by subclasses """
        raise NotImplementedError()      

class StreamSegMetrics(_StreamMetrics):
    """
    Stream Metrics for Semantic Segmentation Task
    """
    def __init__(self, n_classes):
        self.n_classes = n_classes
        self.reset()

    def update(self, label_trues, label_preds):
        for lt, lp in zip(label_trues, label_preds):
            self.confusion_matrix += self._fast_hist( lt.flatten(), lp.flatten() )
    
    @staticmethod
    def to_str(results):
        string = "\n"
        for k, v in results.items():
            if k!="Class IoU":
                string += "%s: %f\n"%(k, v)
        
        #string+='Class IoU:\n'
        #for k, v in results['Class IoU'].items():
        #    string += "\tclass %d: %f\n"%(k, v)
        return string

    def _fast_hist(self, label_true, label_pred):
        mask = (label_true >= 0) & (label_true < self.n_classes)
        hist = np.bincount(
            self.n_classes * label_true[mask].astype(int) + label_pred[mask],
            minlength=self.n_classes ** 2,
        ).reshape(self.n_classes, self.n_classes)
        return hist

    def get_results(self):
        """Returns accuracy score evaluation result.
            - overall accuracy
            - mean accuracy
            - mean IU
            - fwavacc
        """
        hist = self.confusion_matrix
        true_pixels = hist.sum(axis=1)
        correct_pixels = hist.diagonal()
        total_pixels = true_pixels.sum()
        present = true_pixels > 0
        union = true_pixels + hist.sum(axis=0) - correct_pixels
        defined_iou = union > 0
        iou = np.full(self.n_classes, np.nan)
        iou[defined_iou] = correct_pixels[defined_iou] / union[defined_iou]
        results = {
            'Overall Acc': correct_pixels.sum() / total_pixels if total_pixels else np.nan,
            'Mean Acc': (correct_pixels[present] / true_pixels[present]).mean() if total_pixels else np.nan,
            'FreqW Acc': np.dot(true_pixels[present], iou[present]) / total_pixels if total_pixels else np.nan,
            'Mean IoU': iou[defined_iou].mean() if defined_iou.any() else np.nan,
            'Class IoU': dict(enumerate(iou)),
        }
        if self.n_classes == 2:
            false_traversable = int(hist[0, 1])
            non_traversable = int(true_pixels[0])
            results.update({
                'Non-traversable Error Rate': false_traversable / non_traversable if non_traversable else np.nan,
                'Non-traversable Errors': false_traversable,
                'Non-traversable Pixels': non_traversable,
                'Traversable Pixels': int(true_pixels[1]),
            })
        return results
        
    def reset(self):
        self.confusion_matrix = np.zeros((self.n_classes, self.n_classes), dtype=np.int64)

class AverageMeter(object):
    """Computes average values"""
    def __init__(self):
        self.book = dict()

    def reset_all(self):
        self.book.clear()
    
    def reset(self, id):
        item = self.book.get(id, None)
        if item is not None:
            item[0] = 0
            item[1] = 0

    def update(self, id, val):
        record = self.book.get(id, None)
        if record is None:
            self.book[id] = [val, 1]
        else:
            record[0]+=val
            record[1]+=1

    def get_results(self, id):
        record = self.book.get(id, None)
        assert record is not None
        return record[0] / record[1]
