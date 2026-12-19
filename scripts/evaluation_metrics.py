import numpy as np
from skimage import measure


def measure_mask_regions(mask):
    """Measure connected regions in a binary segmentation mask."""

    mask_array = np.asarray(mask)

    if mask_array.ndim != 2:
        raise ValueError("Expected a 2D segmentation mask.")

    binary_mask = mask_array > 0

    # 8-connectivity: diagonal pixels can belong to one region.
    labeled_mask = measure.label(binary_mask, connectivity=2)
    regions = measure.regionprops(labeled_mask)

    measurements = []

    for region_id, region in enumerate(regions, start=1):
        min_row, min_col, max_row, max_col = region.bbox

        measurements.append({
            "region_id": region_id,
            "area_px2": int(region.area),
            "equivalent_diameter_px": float(
                region.equivalent_diameter_area
            ),
            "major_axis_length_px": float(
                region.axis_major_length
            ),
            "minor_axis_length_px": float(
                region.axis_minor_length
            ),
            "bbox_width_px": max_col - min_col,
            "bbox_height_px": max_row - min_row,
            "bbox_xmin": min_col,
            "bbox_ymin": min_row,
            "bbox_xmax": max_col,
            "bbox_ymax": max_row,
        })

    return measurements


def measure_gemini_boxes(regions, image_width, image_height):
    """Measure Gemini bounding boxes in image pixel coordinates."""

    measurements = []

    for region_id, region in enumerate(regions, start=1):
        ymin, xmin, ymax, xmax = region["box_2d"]

        if not (
            0 <= xmin < xmax <= 1000
            and 0 <= ymin < ymax <= 1000
        ):
            raise ValueError(
                f"Invalid Gemini bounding box: {region['box_2d']}"
            )

        x1 = xmin / 1000 * image_width
        y1 = ymin / 1000 * image_height
        x2 = xmax / 1000 * image_width
        y2 = ymax / 1000 * image_height

        width = x2 - x1
        height = y2 - y1

        measurements.append({
            "region_id": region_id,
            "bbox_xmin": x1,
            "bbox_ymin": y1,
            "bbox_xmax": x2,
            "bbox_ymax": y2,
            "bbox_width_px": width,
            "bbox_height_px": height,
            "bbox_area_px2": width * height,
        })

    return measurements



def calculate_count_mae(predicted_counts, reference_counts):
    """Calculate mean absolute error between region counts."""

    predicted = np.asarray(predicted_counts)
    reference = np.asarray(reference_counts)

    if predicted.shape != reference.shape:
        raise ValueError(
            "Predicted and reference counts must have the same shape."
        )

    if predicted.ndim != 1 or predicted.size == 0:
        raise ValueError("Expected non-empty 1D count arrays.")

    return float(np.mean(np.abs(predicted - reference)))



def calculate_bbox_iou(box_a, box_b):
    """Calculate IoU between two bounding boxes.

    Boxes use the format (xmin, ymin, xmax, ymax).
    """

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    if ax2 <= ax1 or ay2 <= ay1:
        raise ValueError("Invalid box_a coordinates.")

    if bx2 <= bx1 or by2 <= by1:
        raise ValueError("Invalid box_b coordinates.")

    intersection_width = max(
        0.0, min(ax2, bx2) - max(ax1, bx1)
    )
    intersection_height = max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )

    intersection = intersection_width * intersection_height

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    union = area_a + area_b - intersection

    return float(intersection / union)



def match_regions_by_iou(
    predicted_regions,
    reference_regions,
    iou_threshold=0.5
):
    """Greedy one-to-one matching using bounding-box IoU."""

    def to_box(region):
        return (
            region["bbox_xmin"],
            region["bbox_ymin"],
            region["bbox_xmax"],
            region["bbox_ymax"],
        )

    candidates = []

    for pred_idx, pred in enumerate(predicted_regions):
        for ref_idx, ref in enumerate(reference_regions):
            iou = calculate_bbox_iou(
                to_box(pred),
                to_box(ref)
            )

            if iou >= iou_threshold:
                candidates.append((iou, pred_idx, ref_idx))

    # Process highest-IoU pairs first.
    candidates.sort(reverse=True)

    matched_predictions = set()
    matched_references = set()
    matches = []

    for iou, pred_idx, ref_idx in candidates:
        if (
            pred_idx in matched_predictions
            or ref_idx in matched_references
        ):
            continue

        matched_predictions.add(pred_idx)
        matched_references.add(ref_idx)

        matches.append({
            "pred_region_id": pred_idx + 1,
            "ref_region_id": ref_idx + 1,
            "iou": float(iou),
        })

    # Detection outcomes relative to BiomedParse pseudo-reference:
    # TP (True Positive): Gemini box matched to a BiomedParse region.
    # FP (False Positive): Gemini box without a matching BiomedParse region.
    # FN (False Negative): BiomedParse region without a matching Gemini box.
    # These are not clinical ground-truth classifications.

    return {
        "matches": matches,
        "tp": len(matches),
        "fp": len(predicted_regions) - len(matches),
        "fn": len(reference_regions) - len(matches),
    }


def calculate_detection_metrics(tp, fp, fn):
    """Calculate detection metrics relative to a pseudo-reference."""

    if min(tp, fp, fn) < 0:
        raise ValueError("TP, FP and FN must be non-negative.")

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


